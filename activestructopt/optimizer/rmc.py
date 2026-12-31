from activestructopt.model.base import BaseModel
from activestructopt.dataset.base import BaseDataset
from activestructopt.objective.base import BaseObjective
from activestructopt.optimizer.base import (BaseOptimizer, rms_distance,
  select_distinct, to_structure, alloc_retries)
from activestructopt.optimizer.torch_mt import auto_energy_scale
from activestructopt.sampler.base import BaseSampler
from activestructopt.constraint.base import BaseConstraint
from activestructopt.energy.base import BaseEnergy
from activestructopt.common.registry import registry
from pymatgen.core.structure import IStructure
import numpy as np
import torch

def _is_oom(e):
  return isinstance(e, torch.cuda.OutOfMemoryError) or (
    "out of memory" in str(e) or "unknown error" in str(e))

class _SurrogateObjective:
  """The surrogate objective of a batch of structures, given as stacked
  positions (S, natoms, 3) and cells (S, 3, 3), without gradients: the
  objective of each model's predictions (after the nuisance fit, if its
  simulation has structure-wide nuisance parameters, see
  BaseSimulation.get_nuisance) plus the soft constraints and, for hybrid
  RMC, energy_scale times the energy (eV) of energy_model. Also the largest
  rmin / r of each structure over overlap_constraints (see
  LennardJonesRepulsion.max_overlap; 0 without any), for the hard minimum
  distance check. Evaluated in chunks, halved on running out of GPU
  memory, or when a chunk makes the CUDA caching allocator free its cache
  and retry an allocation (see optimizer.base.alloc_retries), which is not
  an error but is slow.

  The nuisance parameters are found by the nuisance's full search (e.g.
  the ΔE0 grid search of EXAFS), or, given the parameters of a previous
  state of each structure and a nuisance_window, refit from those by the
  nuisance's local_params (if it has one).

  graph_cache, if given, is a neighbor list cache of the model (see
  MTEnsemble.graph_cache), used for the structures given ids (e.g. the RMC
  chain of each), so their graphs are only rebuilt when they have moved
  far enough from the last build.

  If save_details, details holds, after each call, for each structure:
  - of each model, (M, S): the objective, without the terms below, and, after
    the nuisance fit and whatever the objective, the mean squared error of the
    mean prediction (mse) and the root mean square over the points of the
    predicted standard deviation (std, NaN without one)
  - (S,): the soft constraint violation (penalty), the scaled energy
    (energy_term, 0 without an energy_model) and the largest rmin / r
    (overlap).

  If save_spectra, spectra holds, after each call, a dict for each model of
  CPU tensors with a row for each structure: members_raw, the predictions of
  the members of the ensemble, (S, k, outdim), without the calibration of
  their spread and before the nuisance fit (the mean alone, with k = 1, for a
  model without members); and, if the nuisance has fitted_params, the
  parameters it returns."""
  def __init__(self, models, dataset, objective, constraints, template,
    device, batch_size, overlap_constraints = (), energy_model = None,
    energy_scale = 0.0, nuisance_window = None, graph_cache = None,
    save_details = False, save_spectra = False):
    self.save_spectra = save_spectra
    self.spectra = None
    self.save_details = save_details
    self.details = None
    self.models = models
    self.dataset = dataset
    self.objective = objective
    self.constraints = constraints
    self.template = template
    self.device = device
    self.batch_size = batch_size
    self.overlap_constraints = list(overlap_constraints)
    self.energy_model = energy_model
    self.energy_scale = energy_scale
    self.nuisance_window = nuisance_window
    self.graph_cache = graph_cache
    self.targets = [torch.tensor(target, device = device)
      for target in dataset.targets]
    self.nuisances = [getattr(dataset.simfuncs[m], 'get_nuisance',
      lambda device: None)(device) for m in range(len(models))]

  def __call__(self, pos, cell, params = None, ids = None):
    """Returns the objective of each model, (M, S), the soft constraint
    violation plus the scaled energy, (S,), and the largest rmin / r, (S,),
    with NaNs replaced by inf, and the fitted nuisance parameters of each
    model, (S, n_params), or None for a model without them. params is None
    or, for each model, None or the nuisance parameters (S, n_params) of a
    previous state of each structure to refit from (rows of NaN get the
    full search). ids, if given with a graph_cache, are the keys of the
    structures in the cache."""
    M, S = len(self.models), pos.shape[0]
    objs = torch.empty((M, S), device = self.device)
    violations = torch.empty(S, device = self.device)
    overlaps = torch.empty(S, device = self.device)
    fitted = [None if nu is None else torch.empty((S, nu.n_params),
      dtype = torch.float64, device = self.device) for nu in self.nuisances]
    details = {**{key: torch.full((M, S), float('nan'),
      device = self.device) for key in ('objective', 'mse', 'std')},
      **{key: torch.full((S,), float('nan'), device = self.device)
      for key in ('penalty', 'energy_term', 'overlap')}} if (
      self.save_details) else None
    spectra = [[] for _ in range(M)]
    start = 0
    while start < S:
      stop = min(start + self.batch_size, S)
      retries = alloc_retries(self.device)
      try:
        with torch.no_grad():
          graph_kwargs = {'graph_cache': self.graph_cache,
            'ids': list(ids[start:stop])} if (self.graph_cache is not None
            and ids is not None) else {}
          batch = self.models[0].batch_pos_cell(list(pos[start:stop]),
            list(cell[start:stop]), self.template, **graph_kwargs)
          predictions = [self.models[m].predict(batch, prepared = True,
            mask = self.dataset.simfuncs[m].mask, return_members =
            self.objective.needs_members or self.save_spectra)
            for m in range(M)]
          chunk_spectra = [self._raw_members(m, predictions[m])
            for m in range(M)] if self.save_spectra else []
          if not self.objective.needs_members:
            predictions = [p[:2] for p in predictions]
          for m, nu in enumerate(self.nuisances):
            if nu is not None:
              prev = None if (params is None or params[m] is None or
                not self.nuisance_window or not hasattr(nu, 'local_params')
                ) else params[m][start:stop]
              p = nu.initial_params(predictions[m], self.targets[m]) if (
                prev is None) else nu.local_params(predictions[m],
                self.targets[m], prev, self.nuisance_window)
              fitted[m][start:stop] = p
              if self.save_spectra and hasattr(nu, 'fitted_params'):
                chunk_spectra[m].update({key: v.to(torch.float32).cpu()
                  for key, v in nu.fitted_params(predictions[m],
                  self.targets[m], p).items()})
              predictions[m] = nu.apply(predictions[m], self.targets[m], p)
          if details is not None:
            for m, p in enumerate(predictions):
              details['mse'][m, start:stop] = torch.mean((p[0]
                - self.targets[m]) ** 2, dim = -1).to(objs.dtype)
              if p.shape[0] > 1:
                details['std'][m, start:stop] = torch.sqrt(torch.mean(
                  p[1] ** 2, dim = -1)).to(objs.dtype)
          chunk_objs, _ = self.objective.get(predictions, self.targets,
            device = self.device, N = stop - start, M = M)
          chunk_violations = torch.zeros(stop - start, device = self.device)
          for constraint in self.constraints:
            chunk_violations += constraint.soft_constraint(batch,
              data_style = 'mt')
          chunk_penalties = chunk_violations.clone()
          if self.energy_model is not None:
            chunk_violations += self.energy_scale * self.energy_model.get(
              batch).reshape(-1).to(chunk_violations.dtype)
          chunk_overlaps = torch.zeros(stop - start, device = self.device)
          for constraint in self.overlap_constraints:
            chunk_overlaps = torch.maximum(chunk_overlaps,
              constraint.max_overlap(batch, data_style = 'mt').to(
              chunk_overlaps.dtype))
        objs[:, start:stop] = chunk_objs
        violations[start:stop] = chunk_violations
        overlaps[start:stop] = chunk_overlaps
        if details is not None:
          details['objective'][:, start:stop] = chunk_objs
          details['penalty'][start:stop] = chunk_penalties
          details['energy_term'][start:stop] = (chunk_violations
            - chunk_penalties)
          details['overlap'][start:stop] = chunk_overlaps
        for m, saved in enumerate(chunk_spectra):
          spectra[m].append(saved)
        del batch, predictions, chunk_objs, chunk_violations, chunk_overlaps
        start = stop
        # The chunk succeeded, but only after the allocator freed its cache
        # and retried: smaller chunks from now on
        if alloc_retries(self.device) > retries and self.batch_size > 1:
          self.batch_size //= 2
          torch.cuda.empty_cache()
          print(f'RMC: the GPU allocator had to retry, so the batch size is '
            f'now {self.batch_size}', flush = True)
      except RuntimeError as e:
        if not _is_oom(e):
          raise e
        torch.cuda.empty_cache()
        assert self.batch_size > 1, "Out of memory with only one structure"
        self.batch_size //= 2
    self.details = details
    self.spectra = [{key: torch.cat([c[key] for c in chunks])
      for key in chunks[0]} for chunks in spectra] if (self.save_spectra and
      S > 0) else None
    return (torch.nan_to_num(objs, nan = float('inf')),
      torch.nan_to_num(violations, nan = float('inf')),
      torch.nan_to_num(overlaps, nan = float('inf')), fitted)

  def _raw_members(self, m, prediction):
    """The members_raw of the spectra (see the class) of model m, in a dict,
    from its prediction before the nuisance fit."""
    mean = prediction[:1]
    if prediction.shape[0] > 2:
      # predict scales the deviations of the members from their mean
      scale = float(getattr(self.models[m], 'scalar', 1.0))
      raw = mean + (prediction[2:] - mean) / scale if scale != 0 else (
        prediction[2:])
    else:
      raw = mean
    return {'members_raw': raw.transpose(0, 1).to(torch.float32).cpu()}

  def total(self, pos, cell, params = None, return_params = False,
    ids = None):
    """The objective summed over the models plus the soft constraint
    violation and scaled energy, (S,), the per model objective with those
    shared between the models, (M, S), as in TorchMT, and the largest
    rmin / r, (S,), and, if return_params, the fitted nuisance parameters
    (see __call__, also for params and ids)."""
    objs, violations, overlaps, fitted = self(pos, cell, params, ids)
    objs = objs + violations / len(self.models)
    out = (torch.sum(objs, dim = 0), objs, overlaps)
    return out + (fitted,) if return_params else out

@registry.register_optimizer("RMC")
class RMC(BaseOptimizer):
  supports_avoid = True
  def __init__(self) -> None:
    pass

  def run(self, models: list[BaseModel], dataset: BaseDataset,
    objective: BaseObjective, sampler: BaseSampler,
    constraints: list[BaseConstraint], N = 1, starts = 128,
    iters_per_start = 1000, random_starts = True, step_min = 0.0,
    step_max = 0.2, lattice_prob = 'auto', volume_prob = 0.5,
    volume_step = 0.03, shape_step = 0.02, jacobian = True,
    optimize_lattice = True, adapt_frac = 0.2, adapt_interval = 20,
    target_accept = 0.4, T = 'auto', uphill_accept = 0.3,
    anneal = 0.1, rmc_constraints = None, n_candidates = None,
    energy_model: BaseEnergy = None, relax = True, relax_fmax = 0.05,
    relax_steps = 500, relax_cell = None, min_distance = 0.25,
    batch_size = 128, save_obj_values = False, hard_min_distance = True,
    hybrid = False, energy_scale = 'auto', energy_scale_mult = 1.0,
    nuisance_window = 5.0, nuisance_regrid = 50, graph_skin = 2.0,
    avoid = (), **kwargs) -> list[IStructure]:
    """Reverse Monte Carlo on the surrogate objective, followed by an
    energy relaxation of the best structures found. Returns up to N
    structures, best first, and the saved objective values (or None).

    1. RMC: starts independent Metropolis chains (from sampler samples if
    random_starts, otherwise from the dataset structures, then samples) are
    run for iters_per_start steps each, batched over the chains, with no
    gradients. The cell moves follow isothermal-isobaric (NPT) Metropolis
    Monte Carlo (McDonald, Mol. Phys. 23, 41 (1972); Frenkel & Smit,
    Understanding Molecular Simulation, 2nd ed. (2002), Section 5.4), with
    variable cell shape as in Yashonath & Rao, Mol. Phys. 54, 245 (1985).
    The atoms are effectively in fractional coordinates: a cell move
    changes the cell h (rows are the lattice vectors) and moves every atom
    with it. Each step makes one move of each chain, chosen at random:

    - Atom move: one random atom is displaced by a random direction and a
      distance uniform in [step_min, step_max] (Å), at a fixed cell.
    - Volume move (with probability lattice_prob * volume_prob): a random
      walk in ln V, Δ ln V uniform in ±volume_step, scaling the cell
      isotropically. As in Frenkel & Smit's ln V random walk, the
      acceptance gains the Jacobian (V'/V)^(N+1) of the scaled coordinates
      and of the ln V measure (if jacobian), at zero pressure.
    - Shape move (with probability lattice_prob * (1 - volume_prob)): a
      volume preserving strain h -> h expm(ε), ε symmetric (no rotation)
      and traceless (det expm(ε) = exp(tr ε) = 1), with independent entries
      uniform in ±shape_step before the trace is removed. Since ε and -ε are
      equally likely and expm(-ε) undoes expm(ε), the proposal is
      symmetric, and the volume, so the Jacobian, does not change.

    lattice_prob = 'auto' makes one cell move per sweep of N atom moves on
    average (lattice_prob = 1 / N for N atoms), as is usual in NPT Monte
    Carlo (Frenkel & Smit, Section 5.4). Without optimize_lattice there are
    only atom moves.

    During the first adapt_frac of the steps (the burn-in), the step size of
    each move type (step_min and step_max together, volume_step,
    shape_step) is adapted every adapt_interval steps toward an acceptance
    of target_accept for that move type, since one cell move changes every
    interatomic distance and so the objective far more than one atom move.
    Adapting breaks detailed balance, so the step sizes are fixed
    afterwards (Frenkel & Smit, Chapter 3).

    A move that raises the objective by Δ is accepted with probability
    min(1, exp(-Δ / T) J), J the Jacobian above (1 for atom and shape
    moves). With T = 'auto', T is set at the first step so that the median
    uphill move is accepted with probability uphill_accept. T is annealed
    geometrically to anneal * T by the last step. Without the Jacobian,
    the chains are biased to smaller cells than the target distribution,
    though at the low T reached by annealing the objective dominates
    either way. The objective is the surrogate objective summed over the models
    (with each simulation's nuisance parameters, e.g. ΔE0 of EXAFS, refit
    to every proposal, see below) plus the soft constraints of
    rmc_constraints: the
    names of the constraint classes to use, by default all those that
    neither are hard_only nor evaluate an MLIP (e.g. LennardJonesRepulsion,
    but not MLIPForces), since the soft constraint is evaluated at every
    step.

    The nuisance parameters are found by the full search (the ΔE0 grid
    search of EXAFS) for the starts, and stored with each chain's current
    state. If nuisance_window (eV for ΔE0) is nonzero, a proposal's
    parameters are then refit from those of its chain's current state by a
    local search within nuisance_window (see EXAFSNuisance.local_params),
    and kept with the state if the move is accepted. The amplitude and
    background of EXAFS are solved exactly for each ΔE0, so only ΔE0 is
    carried along. Volume moves, which shift the best ΔE0 the most (ΔE0
    and the path lengths are strongly correlated), and every proposal at
    every nuisance_regrid-th step (if nonzero) get the full search instead,
    so a chain does not stay on a ΔE0 branch that is no longer the best.
    Since the objective of a state then depends a little on the chain's
    path, this is a heuristic on top of the Metropolis rule; with
    nuisance_window = 0 every proposal gets the full search.

    If graph_skin (Å) is nonzero and the model keeps neighbor lists (see
    MTEnsemble.graph_cache), each chain's radius graph is found from a
    neighbor list built with a skin of graph_skin, and only rebuilt when the
    cell changes or an atom moves more than graph_skin / 4 from the last
    build. The graphs are the same as those built from scratch.

    If hard_min_distance, a move that brings any pair of atoms closer than
    its minimum distance (the buffered rmin of LennardJonesRepulsion, as in
    its hard_constraint; not min_distance, which is between structures) is
    rejected outright, whatever the objective. A chain whose start already
    has such a pair may only move to states with a larger shortest
    distance relative to rmin, until it has none, and only states without
    such a pair are kept as its best.

    If hybrid, the objective also includes energy_scale times the energy
    (eV) of energy_model, so the chains sample the target fit and the
    energy together (hybrid RMC, see the Metropolis step). energy_scale and
    energy_scale_mult are as in TorchMT: 'auto' makes the scale
    energy_scale_mult times MAD(objective) / MAD(energy) over the dataset
    structures (see torch_mt.auto_energy_scale). The energy is then also
    part of the objective that ranks the candidates (steps 2 and 3).

    2. Candidates: the best structure of each chain, best first, keeping
    up to n_candidates (default min(starts, 4 N)) that are at least
    min_distance (Å, see optimizer.base.rms_distance) from each other, the
    dataset and the structures of avoid.

    3. Relaxation: if relax and energy_model is given, each candidate is
    relaxed with the energy model (see BaseEnergy.relax) to a force below
    relax_fmax (eV/Å) or for at most relax_steps steps, with its cell if
    relax_cell (default optimize_lattice). The relaxed candidates are
    scored again with the surrogate objective (all soft constraints but
    those that are hard_only are left to step 4).

    4. Selection: the (relaxed) candidates, by objective, keeping the
    first N that are at least min_distance from each other, the dataset and
    the structures of avoid, and that no constraint (including hard_only ones, e.g. MLIPBurnIn)
    rejects. The cheaper constraints are checked first.

    The saved objective values are those of the current state of each
    chain, (M, iters_per_start, starts), as in TorchMT."""
    device = models[0].device
    M = len(models)
    if relax_cell is None:
      relax_cell = optimize_lattice
    if n_candidates is None:
      n_candidates = min(starts, 4 * N)

    if rmc_constraints is None:
      rmc_constraints = [c for c in constraints if not c.hard_only and (
        not hasattr(c, 'mlip'))]
    else:
      rmc_constraints = [c for c in constraints
        if type(c).__name__ in rmc_constraints]
    print('RMC soft constraints: ' + (', '.join(type(c).__name__
      for c in rmc_constraints) or 'none'), flush = True)

    starting_structures = [sampler.sample(
      ) for _ in range(starts)] if random_starts else [dataset.structures[
      j].copy() if j < dataset.N else sampler.sample(
      ) for j in range(starts)]
    template = starting_structures[0]
    natoms = len(template)
    if not optimize_lattice:
      lattice_prob = 0.0
    elif lattice_prob == 'auto':
      lattice_prob = 1 / natoms
    # Probability of each move type, and its step size, adapted during the
    # burn-in. The atom step is step_max, with step_min scaled along with it
    move_probs = torch.tensor([1 - lattice_prob, lattice_prob * volume_prob,
      lattice_prob * (1 - volume_prob)], device = device)
    steps = [float(step_max), float(volume_step), float(shape_step)]
    step_bounds = [(0.005, 1.0), (1e-4, 0.5), (1e-4, 0.3)]
    step_ratio = step_min / step_max if step_max > 0 else 0.0
    n_adapt = int(adapt_frac * iters_per_start)
    window_proposed = torch.zeros(3, device = device)
    window_accepted = torch.zeros(3, device = device)
    total_proposed = torch.zeros(3, device = device)
    total_accepted = torch.zeros(3, device = device)
    # The unmodified starts taken from the dataset are not recorded, as they
    # have already been simulated
    from_dataset = torch.tensor([(not random_starts) and j < dataset.N
      for j in range(starts)], device = device)

    overlap_constraints = [c for c in constraints if hasattr(c,
      'max_overlap')] if hard_min_distance else []
    if hard_min_distance and not overlap_constraints:
      print('WARNING: hard_min_distance needs a constraint with a minimum '
        'distance (e.g. LennardJonesRepulsion); moves are not checked',
        flush = True)

    surrogate = _SurrogateObjective(models, dataset, objective,
      rmc_constraints, template, device, batch_size,
      overlap_constraints = overlap_constraints,
      nuisance_window = nuisance_window,
      graph_cache = models[0].graph_cache(graph_skin) if (graph_skin and
      hasattr(models[0], 'graph_cache')) else None)
    # The key of each chain in the graph cache
    chain_ids = list(range(starts))
    local_nuisance = bool(nuisance_window) and any(nu is not None and
      hasattr(nu, 'local_params') for nu in surrogate.nuisances)

    if hybrid:
      if energy_model is None:
        raise ValueError('Hybrid RMC needs an energy_model')
      if energy_scale == 'auto':
        ratio = auto_energy_scale(models, dataset, objective, energy_model,
          surrogate.nuisances, surrogate.targets, device)
        if ratio is None:
          raise ValueError('The auto energy scale of hybrid RMC could not be '
            'computed from the dataset; give a numeric energy_scale')
        scale = energy_scale_mult * ratio
      else:
        scale = energy_scale_mult * float(energy_scale)
      surrogate.energy_model = energy_model
      surrogate.energy_scale = scale
      print(f'Hybrid RMC energy scale: {scale:.4g}', flush = True)

    pos = torch.stack([torch.tensor(s.cart_coords, dtype = torch.float32,
      device = device) for s in starting_structures])
    cell = torch.stack([torch.tensor(s.lattice.matrix, dtype = torch.float32,
      device = device) for s in starting_structures])

    obj_values = torch.zeros((M, iters_per_start, starts),
      device = 'cpu') if save_obj_values else None

    # 1. RMC
    # The full nuisance search for the starts; their parameters are then
    # carried along each chain
    cur_obj, cur_objs, cur_overlap, cur_params = surrogate.total(pos, cell,
      return_params = True, ids = chain_ids)
    n_overlapping = int((cur_overlap > 1).sum())
    if overlap_constraints and n_overlapping > 0:
      print(f'RMC: {n_overlapping} of {starts} starts have atoms closer than '
        'the minimum distance', flush = True)
    best_obj = torch.where(from_dataset | (cur_overlap > 1),
      torch.full_like(cur_obj, float('inf')), cur_obj)
    total_overlap_rejected = 0
    best_pos, best_cell = pos.clone(), cell.clone()
    if save_obj_values:
      obj_values[:, 0, :] = cur_objs.cpu()

    T0 = None if T == 'auto' else float(T)
    move_names = ['atom', 'volume', 'shape']
    log_every = max(1, iters_per_start // 10)
    for i in range(1, iters_per_start):
      move = torch.multinomial(move_probs, starts, replacement = True)
      new_pos, new_cell, log_jac = self._propose(pos, cell, move,
        step_ratio * steps[0], steps[0], steps[1], steps[2], natoms)
      if not jacobian:
        log_jac = torch.zeros_like(log_jac)
      # Nuisance parameters refit from those of the current states, except
      # for volume moves and at the regrid steps (NaN: the full search)
      prev_params = None
      if local_nuisance:
        full = (move == 1)
        if nuisance_regrid and i % nuisance_regrid == 0:
          full = torch.ones_like(full)
        prev_params = [None if p is None else torch.where(full[:, None],
          torch.full_like(p, float('nan')), p) for p in cur_params]
      new_obj, new_objs, new_overlap, new_params = surrogate.total(new_pos,
        new_cell, prev_params, return_params = True, ids = chain_ids)
      Δ = new_obj - cur_obj
      # Hard minimum distance: no move may create a pair closer than its
      # rmin (rmin / r > 1), or worsen the closest pair of a start that has
      # one. This restricts the chain to the allowed configurations, as in
      # the hard-sphere cutoffs of RMC (McGreevy, J. Phys.: Condens. Matter
      # 13, R877 (2001)), which keeps detailed balance within them
      allowed = new_overlap <= torch.clamp(cur_overlap, min = 1.0)
      total_overlap_rejected += int((~allowed).sum())

      if T0 is None:
        uphill = Δ[allowed & torch.isfinite(Δ) & (Δ > 0)]
        T0 = float(torch.median(uphill)) / np.log(1 / uphill_accept) if (
          len(uphill) > 0) else 1e-8
        print(f'RMC auto temperature: T = {T0:.4g}', flush = True)
      Ti = T0 * anneal ** ((i - 1) / max(1, iters_per_start - 2))

      # Metropolis with the NPT Jacobian: min(1, exp(-Δ / T) J), as
      # log u < -Δ / T + ln J (Frenkel & Smit, Section 5.4).
      #
      # Hybrid RMC: the cost is the fit plus the energy, accepted with the
      # Metropolis rule on the sum, as in HRMC (Opletal et al., Mol. Simul.
      # 28, 927 (2002); Opletal et al., Comput. Phys. Commun. 178, 777
      # (2008)): χ²_total = χ²_error + E / (k_B T_E), and a move is accepted
      # with probability min(1, exp(-Δχ²_total)). Here the cost is
      # L + w E (w = energy_scale, folded into the objective by
      # _SurrogateObjective) at the annealed temperature T, so χ²_error
      # corresponds to L / T and k_B T_E to T / w: annealing T cools the fit
      # and energy terms together, keeping their ratio w fixed
      accept = allowed & torch.isfinite(new_obj) & (torch.log(torch.rand(
        starts, device = device)) < -Δ / Ti + log_jac)
      pos = torch.where(accept[:, None, None], new_pos, pos)
      cell = torch.where(accept[:, None, None], new_cell, cell)
      cur_obj = torch.where(accept, new_obj, cur_obj)
      cur_objs = torch.where(accept[None, :], new_objs, cur_objs)
      cur_overlap = torch.where(accept, new_overlap, cur_overlap)
      cur_params = [None if p is None else torch.where(accept[:, None], q, p)
        for p, q in zip(cur_params, new_params)]

      # Acceptance of each move type, in the adaptation window and overall
      proposed = torch.bincount(move, minlength = 3).float()
      accepted = torch.bincount(move[accept], minlength = 3).float()
      window_proposed += proposed
      window_accepted += accepted
      total_proposed += proposed
      total_accepted += accepted
      # Burn-in step size adaptation toward target_accept for each move
      # type; the step sizes are fixed after the burn-in to keep detailed
      # balance (Frenkel & Smit, Chapter 3)
      if i <= n_adapt and i % adapt_interval == 0:
        for t in range(3):
          if window_proposed[t] > 0:
            rate = float(window_accepted[t] / window_proposed[t])
            steps[t] = float(np.clip(steps[t] * np.exp(rate - target_accept),
              *step_bounds[t]))
        window_proposed.zero_()
        window_accepted.zero_()
        if i + adapt_interval > n_adapt:
          print('RMC step sizes fixed after burn-in: ' + ', '.join(
            f'{name} {s:.4g}' for name, s, p in zip(move_names, steps,
            move_probs.tolist()) if p > 0), flush = True)

      improved = accept & (cur_overlap <= 1) & (cur_obj < best_obj)
      best_obj = torch.where(improved, cur_obj, best_obj)
      best_pos = torch.where(improved[:, None, None], pos, best_pos)
      best_cell = torch.where(improved[:, None, None], cell, best_cell)

      if save_obj_values:
        obj_values[:, i, :] = cur_objs.cpu()
      if i % log_every == 0 or i == iters_per_start - 1:
        finite = best_obj[torch.isfinite(best_obj)]
        acceptance = ', '.join(f'{name} {float(a / p):.3f}' for name, a, p in
          zip(move_names, total_accepted, total_proposed) if p > 0)
        overlap_note = (f', minimum distance rejections '
          f'{total_overlap_rejected / (i * starts):.3f}'
          ) if overlap_constraints else ''
        print(f'RMC step {i}/{iters_per_start - 1}: T = {Ti:.4g}, '
          f'acceptance ({acceptance}){overlap_note}, best objective '
          + (f'{float(finite.min()):.4g}, median '
          f'{float(finite.median()):.4g}' if len(finite) else 'none'),
          flush = True)

    if surrogate.graph_cache is not None:
      print(f'RMC {surrogate.graph_cache.summary()}', flush = True)
      surrogate.graph_cache = None

    # 2. Candidates
    order =[j for j in torch.argsort(best_obj).tolist()
      if np.isfinite(float(best_obj[j]))]
    # Chain of each structure, by id(): set as each structure is made, so an
    # id reused after a rejected structure is freed is overwritten
    starts_of = {}
    def chain_structures():
      for j in order:
        s = to_structure(template, best_pos[j], best_cell[j])
        starts_of[id(s)] = j
        yield s
    # avoid: also kept at min_distance from, as the dataset
    references = list(dataset.structures) + list(avoid)
    candidates = select_distinct(chain_structures(), references,
      n_candidates, min_distance)
    print(f'RMC: {len(candidates)} candidates', flush = True)
    for s in candidates:
      j = starts_of[id(s)]
      d = rms_distance(starting_structures[j], s)
      print(f'  chain {j}: objective {float(best_obj[j]):.4g}, RMS '
        f'displacement from start {d:.3f} Å', flush = True)

    if len(candidates) == 0:
      print(f'WARNING: no RMC structures are at least {min_distance} Å '
        'from the dataset', flush = True)
      return [], obj_values

    # 3. Relaxation
    if relax and energy_model is None:
      print('WARNING: no energy model, so the RMC candidates are not '
        'relaxed', flush = True)
    if relax and energy_model is not None:
      relaxed = []
      for s in candidates:
        try:
          r_pos, r_cell, energy, converged = energy_model.relax(s,
            fmax = relax_fmax, steps = relax_steps, relax_cell = relax_cell)
        except Exception as e:
          print(f'  relaxation of chain {starts_of[id(s)]} failed: {e}',
            flush = True)
          continue
        if not (np.all(np.isfinite(r_pos)) and np.all(np.isfinite(r_cell))
          ) or abs(np.linalg.det(r_cell)) < 1e-6:
          print(f'  relaxation of chain {starts_of[id(s)]} gave a '
            'degenerate structure', flush = True)
          continue
        r = to_structure(template, torch.tensor(r_pos), torch.tensor(r_cell))
        starts_of[id(r)] = starts_of[id(s)]
        print(f'  chain {starts_of[id(s)]} relaxed '
          f'({"converged" if converged else "not converged"}): '
          f'{energy / len(r):.4f} eV/atom, RMS displacement '
          f'{rms_distance(s, r):.3f} Å, volume {s.volume:.1f} -> '
          f'{r.volume:.1f} Å^3', flush = True)
        relaxed.append(r)
      candidates = relaxed
      if len(candidates) == 0:
        return [], obj_values

      r_pos = torch.stack([torch.tensor(s.cart_coords, dtype = torch.float32,
        device = device) for s in candidates])
      r_cell = torch.stack([torch.tensor(s.lattice.matrix,
        dtype = torch.float32, device = device) for s in candidates])
      r_obj, _, _ = surrogate.total(r_pos, r_cell)
      for s, o in zip(candidates, r_obj.tolist()):
        j = starts_of[id(s)]
        print(f'  chain {j}: objective {float(best_obj[j]):.4g} -> '
          f'{o:.4g} after relaxation', flush = True)
      ranked = np.argsort(r_obj.cpu().numpy(), kind = 'stable')
      candidates = [candidates[k] for k in ranked
        if np.isfinite(float(r_obj[k]))]

    # 4. Selection
    checks = [c for c in constraints if not c.hard_only] + [
      c for c in constraints if c.hard_only]
    n_checked, n_rejected = [0], [0]
    def accept(structure):
      n_checked[0] += 1
      for constraint in checks:
        if constraint.hard_constraint(structure):
          n_rejected[0] += 1
          reason = getattr(constraint, 'last_reason', None)
          print(f'Candidate from chain {starts_of.get(id(structure))} '
            f'rejected by {type(constraint).__name__}'
            + (f': {reason}' if reason else ''), flush = True)
          return False
      return True
    selected = select_distinct(candidates, references, N,
      min_distance, accept)
    print(f'Constraints: {n_rejected[0]} of {n_checked[0]} checked '
      'candidates rejected', flush = True)
    if len(selected) < N:
      print(f'WARNING: only {len(selected)} of {N} requested structures '
        f'pass the constraints and are at least {min_distance} Å from each '
        'other and the dataset; consider more starts or n_candidates',
        flush = True)
    return selected, obj_values

  @staticmethod
  def _propose(pos, cell, move, step_min, step_max, volume_step, shape_step,
    natoms):
    """A proposal for every chain, by its move type (0 atom, 1 volume,
    2 shape; see RMC.run): the new positions (S, natoms, 3) and cells
    (S, 3, 3), and the log of the NPT Jacobian of each move, (S,).

    Cell moves map h -> h A for a 3x3 matrix A. The rows of the cell are the
    lattice vectors and x = f h, so x -> x A keeps the fractional
    coordinates f (scaled coordinates, as in NPT Monte Carlo)."""
    S = pos.shape[0]
    device = pos.device
    new_pos, new_cell = pos.clone(), cell.clone()
    log_jac = torch.zeros(S, device = device)

    # Atom moves, at fixed cell
    chains = torch.nonzero(move == 0).flatten()
    if len(chains) > 0:
      atoms = torch.randint(natoms, (len(chains),), device = device)
      direction = torch.randn((len(chains), 3), device = device)
      direction = direction / torch.norm(direction, dim = 1, keepdim = True)
      distance = step_min + (step_max - step_min) * torch.rand(
        (len(chains), 1), device = device)
      new_pos[chains, atoms] += direction * distance

    # Volume moves: a random walk in ln V, so A = (V'/V)^(1/3) I. The
    # Jacobian of the scaled coordinates is (V'/V)^N and that of the ln V
    # measure V'/V, so ln J = (N + 1) Δ ln V (Frenkel & Smit, Section 5.4)
    chains = torch.nonzero(move == 1).flatten()
    if len(chains) > 0:
      dlnV = volume_step * (2 * torch.rand(len(chains), device = device) - 1)
      scale = torch.exp(dlnV / 3)[:, None, None]
      new_cell[chains] = cell[chains] * scale
      new_pos[chains] = pos[chains] * scale
      log_jac[chains] = (natoms + 1) * dlnV

    # Shape moves: A = expm(ε), ε symmetric (a pure strain, no rotation) and
    # traceless (det A = exp(tr ε) = 1, so the volume and the Jacobian do
    # not change). ε and -ε are equally likely and expm(-ε) = expm(ε)^-1,
    # so the proposal is symmetric (variable shape NPT Monte Carlo, Yashonath
    # & Rao, Mol. Phys. 54, 245 (1985))
    chains = torch.nonzero(move == 2).flatten()
    if len(chains) > 0:
      ε = shape_step * (2 * torch.rand((len(chains), 3, 3),
        device = device) - 1)
      ε = (ε + ε.transpose(1, 2)) / 2
      ε = ε - torch.diagonal(ε, dim1 = 1, dim2 = 2).sum(-1)[:, None, None
        ] / 3 * torch.eye(3, device = device)
      A = torch.linalg.matrix_exp(ε)
      new_cell[chains] = cell[chains] @ A
      new_pos[chains] = pos[chains] @ A
    return new_pos, new_cell, log_jac
