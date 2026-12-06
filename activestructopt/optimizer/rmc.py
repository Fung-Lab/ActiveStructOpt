from activestructopt.model.base import BaseModel
from activestructopt.dataset.base import BaseDataset
from activestructopt.objective.base import BaseObjective
from activestructopt.optimizer.base import (BaseOptimizer, rms_distance,
  select_distinct, to_structure)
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
  BaseSimulation.get_nuisance) plus the soft constraints. Evaluated in
  chunks, halved on running out of GPU memory."""
  def __init__(self, models, dataset, objective, constraints, template,
    device, batch_size):
    self.models = models
    self.dataset = dataset
    self.objective = objective
    self.constraints = constraints
    self.template = template
    self.device = device
    self.batch_size = batch_size
    self.targets = [torch.tensor(target, device = device)
      for target in dataset.targets]
    self.nuisances = [getattr(dataset.simfuncs[m], 'get_nuisance',
      lambda device: None)(device) for m in range(len(models))]

  def __call__(self, pos, cell):
    """Returns the objective of each model, (M, S), and the soft constraint
    violation, (S,), with NaNs replaced by inf."""
    M, S = len(self.models), pos.shape[0]
    objs = torch.empty((M, S), device = self.device)
    violations = torch.empty(S, device = self.device)
    start = 0
    while start < S:
      stop = min(start + self.batch_size, S)
      try:
        with torch.no_grad():
          batch = self.models[0].batch_pos_cell(list(pos[start:stop]),
            list(cell[start:stop]), self.template)
          predictions = [self.models[m].predict(batch, prepared = True,
            mask = self.dataset.simfuncs[m].mask) for m in range(M)]
          for m, nu in enumerate(self.nuisances):
            if nu is not None:
              predictions[m] = nu.apply(predictions[m], self.targets[m],
                nu.initial_params(predictions[m], self.targets[m]))
          chunk_objs, _ = self.objective.get(predictions, self.targets,
            device = self.device, N = stop - start, M = M)
          chunk_violations = torch.zeros(stop - start, device = self.device)
          for constraint in self.constraints:
            chunk_violations += constraint.soft_constraint(batch,
              data_style = 'mt')
        objs[:, start:stop] = chunk_objs
        violations[start:stop] = chunk_violations
        del batch, predictions, chunk_objs, chunk_violations
        start = stop
      except RuntimeError as e:
        if not _is_oom(e):
          raise e
        torch.cuda.empty_cache()
        assert self.batch_size > 1, "Out of memory with only one structure"
        self.batch_size //= 2
    return (torch.nan_to_num(objs, nan = float('inf')),
      torch.nan_to_num(violations, nan = float('inf')))

  def total(self, pos, cell):
    """The objective summed over the models plus the soft constraint
    violation, (S,), and the per model objective with the violation shared
    between the models, (M, S), as in TorchMT."""
    objs, violations = self(pos, cell)
    objs = objs + violations / len(self.models)
    return torch.sum(objs, dim = 0), objs

@registry.register_optimizer("RMC")
class RMC(BaseOptimizer):
  def __init__(self) -> None:
    pass

  def run(self, models: list[BaseModel], dataset: BaseDataset,
    objective: BaseObjective, sampler: BaseSampler,
    constraints: list[BaseConstraint], N = 1, starts = 128,
    iters_per_start = 1000, random_starts = True, step_min = 0.0,
    step_max = 0.2, lattice_prob = 0.1, lattice_step = 0.02,
    optimize_lattice = True, T = 'auto', uphill_accept = 0.3,
    anneal = 0.1, rmc_constraints = None, n_candidates = None,
    energy_model: BaseEnergy = None, relax = True, relax_fmax = 0.05,
    relax_steps = 500, relax_cell = None, min_distance = 0.25,
    batch_size = 128, save_obj_values = False,
    **kwargs) -> list[IStructure]:
    """Reverse Monte Carlo on the surrogate objective, followed by an
    energy relaxation of the best structures found. Returns up to N
    structures, best first, and the saved objective values (or None).

    1. RMC: starts independent Metropolis chains (from sampler samples if
    random_starts, otherwise from the dataset structures, then samples) are
    run for iters_per_start steps each, batched over the chains, with no
    gradients. Each step moves one random atom of each chain by a random
    direction and a distance uniform in [step_min, step_max] (Å) or, with
    probability lattice_prob (0 if not optimize_lattice), strains its cell
    by I + ε, ε symmetric with entries uniform in ±lattice_step, keeping the
    fractional coordinates. A move that raises the objective by Δ is
    accepted with probability exp(-Δ / T). With T = 'auto', T is set at the
    first step so that the median uphill move is accepted with probability
    uphill_accept. T is annealed geometrically to anneal * T by the last
    step. The objective is the surrogate objective summed over the models
    (with each simulation's nuisance parameters, e.g. ΔE0 of EXAFS, refit
    to every proposal) plus the soft constraints of rmc_constraints: the
    names of the constraint classes to use, by default all those that
    neither are hard_only nor evaluate an MLIP (e.g. LennardJonesRepulsion,
    but not MLIPForces), since the soft constraint is evaluated at every
    step.

    2. Candidates: the best structure of each chain, best first, keeping
    up to n_candidates (default min(starts, 4 N)) that are at least
    min_distance (Å, see optimizer.base.rms_distance) from each other and
    the dataset.

    3. Relaxation: if relax and energy_model is given, each candidate is
    relaxed with the energy model (see BaseEnergy.relax) to a force below
    relax_fmax (eV/Å) or for at most relax_steps steps, with its cell if
    relax_cell (default optimize_lattice). The relaxed candidates are
    scored again with the surrogate objective (all soft constraints but
    those that are hard_only are left to step 4).

    4. Selection: the (relaxed) candidates, by objective, keeping the
    first N that are at least min_distance from each other and the dataset
    and that no constraint (including hard_only ones, e.g. MLIPBurnIn)
    rejects. The cheaper constraints are checked first.

    The saved objective values are those of the current state of each
    chain, (M, iters_per_start, starts), as in TorchMT."""
    device = models[0].device
    M = len(models)
    if not optimize_lattice:
      lattice_prob = 0.0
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
    # The unmodified starts taken from the dataset are not recorded, as they
    # have already been simulated
    from_dataset = torch.tensor([(not random_starts) and j < dataset.N
      for j in range(starts)], device = device)

    surrogate = _SurrogateObjective(models, dataset, objective,
      rmc_constraints, template, device, batch_size)

    pos = torch.stack([torch.tensor(s.cart_coords, dtype = torch.float32,
      device = device) for s in starting_structures])
    cell = torch.stack([torch.tensor(s.lattice.matrix, dtype = torch.float32,
      device = device) for s in starting_structures])

    obj_values = torch.zeros((M, iters_per_start, starts),
      device = 'cpu') if save_obj_values else None

    # 1. RMC
    cur_obj, cur_objs = surrogate.total(pos, cell)
    best_obj = torch.where(from_dataset, torch.full_like(cur_obj,
      float('inf')), cur_obj)
    best_pos, best_cell = pos.clone(), cell.clone()
    if save_obj_values:
      obj_values[:, 0, :] = cur_objs.cpu()

    T0 = None if T == 'auto' else float(T)
    n_accepted = 0
    log_every = max(1, iters_per_start // 10)
    for i in range(1, iters_per_start):
      new_pos, new_cell = self._propose(pos, cell, step_min, step_max,
        lattice_prob, lattice_step)
      new_obj, new_objs = surrogate.total(new_pos, new_cell)
      Δ = new_obj - cur_obj

      if T0 is None:
        uphill = Δ[torch.isfinite(Δ) & (Δ > 0)]
        T0 = float(torch.median(uphill)) / np.log(1 / uphill_accept) if (
          len(uphill) > 0) else 1e-8
        print(f'RMC auto temperature: T = {T0:.4g}', flush = True)
      Ti = T0 * anneal ** ((i - 1) / max(1, iters_per_start - 2))

      accept = torch.isfinite(new_obj) & ((Δ <= 0) | (torch.log(torch.rand(
        starts, device = device)) < -Δ / Ti))
      pos = torch.where(accept[:, None, None], new_pos, pos)
      cell = torch.where(accept[:, None, None], new_cell, cell)
      cur_obj = torch.where(accept, new_obj, cur_obj)
      cur_objs = torch.where(accept[None, :], new_objs, cur_objs)
      n_accepted += int(accept.sum())

      improved = accept & (cur_obj < best_obj)
      best_obj = torch.where(improved, cur_obj, best_obj)
      best_pos = torch.where(improved[:, None, None], pos, best_pos)
      best_cell = torch.where(improved[:, None, None], cell, best_cell)

      if save_obj_values:
        obj_values[:, i, :] = cur_objs.cpu()
      if i % log_every == 0 or i == iters_per_start - 1:
        finite = best_obj[torch.isfinite(best_obj)]
        print(f'RMC step {i}/{iters_per_start - 1}: T = {Ti:.4g}, '
          f'acceptance {n_accepted / (i * starts):.3f}, best objective '
          + (f'{float(finite.min()):.4g}, median '
          f'{float(finite.median()):.4g}' if len(finite) else 'none'),
          flush = True)

    # 2. Candidates
    order = [j for j in torch.argsort(best_obj).tolist()
      if np.isfinite(float(best_obj[j]))]
    # Chain of each structure, by id(): set as each structure is made, so an
    # id reused after a rejected structure is freed is overwritten
    starts_of = {}
    def chain_structures():
      for j in order:
        s = to_structure(template, best_pos[j], best_cell[j])
        starts_of[id(s)] = j
        yield s
    candidates = select_distinct(chain_structures(), dataset.structures,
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
      r_obj, _ = surrogate.total(r_pos, r_cell)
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
    selected = select_distinct(candidates, dataset.structures, N,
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
  def _propose(pos, cell, step_min, step_max, lattice_prob, lattice_step):
    """A proposal for every chain: one atom displaced, or (with probability
    lattice_prob) the cell strained at fixed fractional coordinates."""
    S, natoms, _ = pos.shape
    device = pos.device
    new_pos, new_cell = pos.clone(), cell.clone()
    lattice_move = torch.rand(S, device = device) < lattice_prob

    atom_chains = torch.nonzero(~lattice_move).flatten()
    if len(atom_chains) > 0:
      atoms = torch.randint(natoms, (len(atom_chains),), device = device)
      direction = torch.randn((len(atom_chains), 3), device = device)
      direction = direction / torch.norm(direction, dim = 1, keepdim = True)
      distance = step_min + (step_max - step_min) * torch.rand(
        (len(atom_chains), 1), device = device)
      new_pos[atom_chains, atoms] += direction * distance

    lattice_chains = torch.nonzero(lattice_move).flatten()
    if len(lattice_chains) > 0:
      ε = lattice_step * (2 * torch.rand((len(lattice_chains), 3, 3),
        device = device) - 1)
      strain = torch.eye(3, device = device) + (ε + ε.transpose(1, 2)) / 2
      # Rows of the cell are the lattice vectors and x = f h, so h -> h S
      # and x -> x S keep the fractional coordinates f
      new_cell[lattice_chains] = cell[lattice_chains] @ strain
      new_pos[lattice_chains] = pos[lattice_chains] @ strain
    return new_pos, new_cell
