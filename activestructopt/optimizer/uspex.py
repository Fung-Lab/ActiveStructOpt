from activestructopt.model.base import BaseModel
from activestructopt.dataset.base import BaseDataset
from activestructopt.objective.base import BaseObjective
from activestructopt.optimizer.base import BaseOptimizer
from activestructopt.optimizer.rmc import _SurrogateObjective
from activestructopt.optimizer.torch_mt import auto_energy_scale
from activestructopt.sampler.base import BaseSampler
from activestructopt.constraint.base import BaseConstraint
from activestructopt.energy.base import BaseEnergy
from activestructopt.common.registry import registry
from pymatgen.core.structure import IStructure, Structure
from pymatgen.core import Lattice
from contextlib import contextmanager
import numpy as np
import torch
import json
import time

# Evolutionary crystal structure search on the surrogate objective of
# relaxed structures, after USPEX:
#   Glass, Oganov & Hansen, "USPEX—Evolutionary crystal structure
#   prediction", Comput. Phys. Commun. 175, 713 (2006)
#   Oganov & Glass, "Crystal structure prediction using ab initio
#   evolutionary techniques: Principles and applications", J. Chem. Phys.
#   124, 244704 (2006)

def canonical_lattice(lattice: Lattice):
  """The lattice matrix (rows are the lattice vectors) in pymatgen's
  standard orientation (a along x, b in the xy plane), so the matrices of
  two structures can be averaged. The fractional coordinates do not
  change."""
  return Lattice.from_parameters(*lattice.abc, *lattice.angles).matrix

def make_structure(template: IStructure, frac, matrix):
  """A structure with the species (in order) and site properties of the
  template, the fractional coordinates frac (natoms, 3) and the lattice
  matrix."""
  return Structure(Lattice(matrix), template.species, np.mod(frac, 1.0),
    site_properties = template.site_properties or None)

def species_groups(template: IStructure):
  """The site indices of each species of the template, by species."""
  groups = {}
  for i, site in enumerate(template):
    groups.setdefault(site.species_string, []).append(i)
  return [np.array(idx) for idx in groups.values()]

def to_template_order(structure: IStructure, template: IStructure):
  """The structure with its sites reordered so its species are in the
  template's order (the structure itself if they already are)."""
  if list(structure.species) == list(template.species):
    return structure
  available = {}
  for i, site in enumerate(structure):
    available.setdefault(site.species_string, []).append(i)
  order = []
  for site in template:
    idx = available.get(site.species_string)
    if not idx:
      raise ValueError('A sampled structure does not have the composition '
        'of the template')
    order.append(idx.pop(0))
  return make_structure(template, structure.frac_coords[order],
    structure.lattice.matrix)

def rank_weights(objs, survival = 0.6, p = 1.0):
  """USPEX parent selection probabilities: with the n = len(objs) structures
  ranked by objective (rank 0 the best), the best floor(survival n) may be
  parents, with weights (floor(survival n) - rank)^p. Structures with an
  infinite objective (failed or duplicate) are never parents."""
  objs = np.asarray(objs, dtype = float)
  finite = np.isfinite(objs)
  n_surv = max(2, int(np.floor(len(objs) * survival)))
  ranks = np.empty(len(objs), dtype = int)
  ranks[np.argsort(np.where(finite, objs, np.inf), kind = 'stable')] = (
    np.arange(len(objs)))
  w = np.clip(n_surv - ranks, 0, None).astype(float) ** p
  w[~finite] = 0.0
  if w.sum() <= 0:
    w = finite.astype(float) if finite.any() else np.ones(len(objs))
  return w / w.sum()

def heredity(frac1, mat1, frac2, mat2, groups, shift1prob = 1.0,
  shift2prob = 0.05):
  """USPEX heredity (cut and splice): both parents are shifted at random
  (along the cut axis with probability shift1prob, along each other axis
  with probability shift2prob), a fractional plane along a random lattice
  axis cuts them, and the child takes the atoms of the first parent below
  the plane and those of the second above it, on a lattice that is a random
  weighted average of the parents'. Each species is then brought to its
  count: extra atoms are removed at random, and missing ones are taken at
  random from the parents' atoms of that species on the other sides of the
  plane. The child keeps the template order of the species. Returns its
  fractional coordinates and lattice matrix."""
  axis = np.random.randint(3)
  cut = np.random.rand()
  w = np.random.rand()

  def shifted(frac):
    probs = np.full(3, shift2prob)
    probs[axis] = shift1prob
    shift = np.where(np.random.rand(3) < probs, np.random.rand(3), 0.0)
    return np.mod(frac + shift, 1.0)

  f1, f2 = shifted(frac1), shifted(frac2)
  child = np.empty_like(frac1)
  for idx in groups:
    from1 = idx[f1[idx, axis] < cut]
    from2 = idx[f2[idx, axis] >= cut]
    chosen = [f1[i] for i in from1] + [f2[i] for i in from2]
    if len(chosen) > len(idx):
      keep = np.random.choice(len(chosen), len(idx), replace = False)
      chosen = [chosen[k] for k in keep]
    elif len(chosen) < len(idx):
      spare = [f1[i] for i in idx[f1[idx, axis] >= cut]] + [
        f2[i] for i in idx[f2[idx, axis] < cut]]
      add = np.random.choice(len(spare), len(idx) - len(chosen),
        replace = False)
      chosen += [spare[k] for k in add]
    child[idx] = np.array(chosen)[np.random.permutation(len(idx))]
  return child, w * mat1 + (1 - w) * mat2

def lattice_mutation(frac, mat, σl = 0.7):
  """USPEX lattice mutation: the cell is strained by I + ε, ε symmetric
  with diagonal entries N(0, σl) and off-diagonal entries N(0, σl / 2),
  keeping the fractional coordinates."""
  ε = np.random.normal(scale = σl / 2, size = (3, 3))
  ε = np.triu(ε, 1)
  ε = ε + ε.T + np.diag(np.random.normal(scale = σl, size = 3))
  return frac.copy(), mat @ (np.eye(3) + ε)

def permutation(frac, mat, groups, nperms = 3):
  """USPEX permutation: nperms swaps of the positions of two atoms of
  different species."""
  frac = frac.copy()
  for _ in range(nperms):
    a, b = np.random.choice(len(groups), 2, replace = False)
    i, j = np.random.choice(groups[a]), np.random.choice(groups[b])
    frac[[i, j]] = frac[[j, i]]
  return frac, mat.copy()

def rattle(frac, mat, σr = 0.3):
  """Coordinate mutation: every atom is displaced by a Gaussian of
  standard deviation σr (Å) in each Cartesian direction."""
  cart = frac @ mat + np.random.normal(scale = σr, size = frac.shape)
  return cart @ np.linalg.inv(mat), mat.copy()

def to_json_number(x):
  """x as a float rounded to 6 significant digits, None if not finite."""
  return float(f'{float(x):.6g}') if np.isfinite(float(x)) else None

def to_json_value(x):
  """x, a setting or a diagnostic, as a JSON type (as a string if it is not
  a number, a string, None or a list of these)."""
  if x is None or isinstance(x, (bool, str)):
    return x
  if isinstance(x, np.bool_):
    return bool(x)
  if isinstance(x, (int, np.integer)):
    return int(x)
  if isinstance(x, (float, np.floating)):
    return to_json_number(x)
  if isinstance(x, (list, tuple)):
    return [to_json_value(v) for v in x]
  return str(x)

def sane_cell(mat, min_angle = 30.0):
  """Whether the cell is right handed, finite and has no angle below
  min_angle (or above 180 - min_angle) degrees."""
  if not np.all(np.isfinite(mat)) or np.linalg.det(mat) <= 0:
    return False
  angles = np.array(Lattice(mat).angles)
  return bool(np.all(angles >= min_angle) and np.all(
    angles <= 180 - min_angle))

# The default (ltol, stol, angle_tol) of the StructureMatcher: lattice vectors
# within 2%, sites within 0.05 (V / natoms)^(1/3), and angles within 2 degrees.
# Tight, so only near copies match, not every structure of a basin: just loose
# enough for all the repeated suggestions of a run on TiO2 with 24 atoms, whose
# sites were within 0.045 (V / natoms)^(1/3), about 0.1 Å, of each other, and
# whose mismatches differed by up to 5.4%
MATCH_TOLS = (0.02, 0.05, 2.0)

def make_matcher(match_tols):
  """The StructureMatcher that tells the structures of a search apart.
  Primitive cells, so different supercells of one structure match (e.g.
  anatase in several 24-atom cells), and supercells attempted, so a structure
  that reduces to a smaller cell still matches a copy, distorted within the
  tolerances, that does not reduce. The tolerances, match_tols = (ltol, stol,
  angle_tol), are unchanged by either."""
  from pymatgen.analysis.structure_matcher import StructureMatcher
  return StructureMatcher(ltol = match_tols[0], stol = match_tols[1],
    angle_tol = match_tols[2], primitive_cell = True, scale = False,
    attempt_supercell = True)

def structures_match(matcher, sa, sb, volume_tol = 0.05):
  """Whether two structures are close in volume (within a fraction volume_tol)
  and matched by matcher."""
  if abs(sa.volume - sb.volume) > volume_tol * max(sa.volume, sb.volume):
    return False
  try:
    return bool(matcher.fit(sa, sb))
  except Exception:
    return False

@registry.register_optimizer("USPEX")
class USPEX(BaseOptimizer):
  supports_avoid = True

  def __init__(self) -> None:
    pass

  @classmethod
  def redundant(cls, structure, others, match_tols = MATCH_TOLS,
    **kwargs):
    """Whether structure matches one of others, by the volume and the
    StructureMatcher, as run compares its candidates to the dataset and to
    avoid (without the energy, which it also compares between its own)."""
    matcher = make_matcher(match_tols)
    return any(structures_match(matcher, structure, s) for s in others)

  def run(self, models: list[BaseModel], dataset: BaseDataset,
    objective: BaseObjective, sampler: BaseSampler,
    constraints: list[BaseConstraint], N = 1, pop = 64, gens = 20,
    init_pool = None, random_starts = True, optimize_lattice = True,
    energy_model: BaseEnergy = None, relax_fmax = 0.05, relax_steps = 200,
    final_relax_fmax = 0.05, final_relax_steps = 500, relax_cell = None,
    survival = 0.6,
    select_p = 1.0, n_elite = 4, p_heredity = 0.85, p_lattice = 0.1,
    p_permutation = 0.05, p_rattle = 0.0, shift1prob = 1.0,
    shift2prob = 0.05, σl = 0.7, nperms = 3, σr = 0.3, w_adapt = 0.5,
    N_adapt = 4, min_angle = 30.0, max_tries = 200, n_candidates = None,
    energy_scale = 'auto', energy_scale_mult = 0.0, uspex_constraints = None,
    match_tols = MATCH_TOLS, batch_size = 128, save_obj_values = False,
    time_limit = None, time_reserve = 1.0, distinct_from_dataset = False,
    save_log = False, save_structure_log = False, avoid = (),
    **kwargs) -> list[IStructure]:
    """Evolutionary search (USPEX) for structures that minimize the
    surrogate objective after relaxation. Returns up to N structures, best
    first, and the saved objective values (or None).

    Every structure is relaxed with energy_model (see
    BaseEnergy.relax_many, with the cell if relax_cell, default
    optimize_lattice) to relax_fmax (eV/Å), for at most relax_steps steps,
    before it is scored, so the search is over energy basins: the fitness
    of a structure is the surrogate objective of its relaxed structure
    (summed over the models, with the nuisance fit, see
    rmc._SurrogateObjective), plus the soft constraints of
    uspex_constraints (the names of the constraint classes, by default all
    that are neither hard_only nor evaluate an MLIP, e.g.
    LennardJonesRepulsion) and, if energy_scale_mult is nonzero,
    energy_scale times the energy (eV), with energy_scale 'auto' as in
    TorchMT (see torch_mt.auto_energy_scale). Relaxed structures with atoms
    closer than their minimum distance (see
    LennardJonesRepulsion.max_overlap) get an infinite fitness.

    1. Initial population: init_pool (default pop) structures from the
    sampler (if random_starts, otherwise the dataset structures first, then
    samples). If init_pool > pop, the pool is scored as sampled (cheap, no
    relaxation) and the best pop are kept, e.g. to pick the most promising
    of many relaxed AIRSS samples.

    2. Each generation: the new structures are relaxed and scored, and a
    structure that matches a better one of the population (pymatgen's
    StructureMatcher with (ltol, stol, angle_tol) = match_tols, by default
    MATCH_TOLS, after a check that the energies are within 0.01 eV/atom and
    the volumes within 5%) is a duplicate, which is never chosen as a parent.
    With the tight default, only near copies are duplicates, so less similar
    structures of the same basin can all be parents. The next generation keeps
    the n_elite best distinct structures as they are (elitism), and fills the
    rest with children of parents chosen with the USPEX rank weights (see
    rank_weights, survival and select_p), each made by one variation operator,
    chosen with probabilities proportional to p_heredity, p_lattice,
    p_permutation (not for one species) and p_rattle:

    - heredity: cut and splice of two parents (see heredity, shift1prob,
      shift2prob)
    - lattice mutation: a random strain of one parent's cell (σl, see
      lattice_mutation)
    - permutation: nperms swaps of atoms of different species
    - rattle: a Gaussian displacement of every atom, σr (Å); not part of
      the original USPEX operators, off by default

    Every child is scaled to the volume Vuc, which follows the volumes of
    the N_adapt best structures of each generation (Vuc <- w_adapt Vuc +
    (1 - w_adapt) mean volume), and is rejected (and made again, at most
    max_tries times, after which a parent is copied) if its cell is not
    sane (see sane_cell, min_angle) or it has atoms closer than their
    minimum distance (the hard constraints of the constraints with a
    max_overlap, e.g. LennardJonesRepulsion).

    3. Selection: every relaxed structure of every generation, by fitness,
    keeping up to n_candidates (default 4 N) that do not match each other
    (see match_tols above), so a suggestion is not a near copy of a better one
    whose simulation failed. They may match a dataset structure unless
    distinct_from_dataset: an objective that accounts for the uncertainty (e.g.
    ExpectedImprovement) is left to favor new structures by itself, but one
    that does not (e.g. MSE) may suggest the same structure again. Those not
    yet relaxed to final_relax_fmax (eV/Å) are relaxed further, for at most
    final_relax_steps steps, and scored again: those whose relaxation did
    not converge and, if final_relax_fmax is below relax_fmax (a looser
    relaxation during the search, to save time), all of them. As this can
    bring them closer, they are then compared again to each other and, if
    distinct_from_dataset, to the dataset. The first N of those left, by
    fitness, that no constraint (including hard_only ones, e.g. MLIPBurnIn)
    rejects are returned, the cheaper constraints checked first.

    avoid: structures (e.g. already suggested for another objective) that the
    suggestions must not match. They are left out of the candidates, and
    checked for again after the further relaxation. The search itself can
    still visit them.

    Time limit: if time_limit (seconds of wall time for the whole run) is
    given, a new generation is only started if it is expected to end, with
    time_reserve generations' worth of time left over for the selection,
    before the limit, the length of a generation being estimated as the
    longest so far. gens is then only the most generations. The further
    relaxation of the unconverged candidates at the selection is always
    done, even past the limit. This keeps the run within the time of the
    optimizer it is compared with or replaces, though the first generation,
    the further relaxation and the selection's constraint checks can take
    it over.

    The saved objective values are those of each generation's population,
    (M, gens, pop), as the per step values of TorchMT and RMC (the
    generations not run are NaN).

    Log: if save_log, self.log (otherwise None) holds, in JSON types:
    - individuals: a dict of lists with an entry for every structure relaxed
      during the search, whose position is its id: generation (0 is the
      initial population), operator ('sample' or 'dataset' for the initial
      population, 'copy' for a parent copied after max_tries), parents (their
      ids), duplicate_of (the id of the better one of its generation's
      population it matches, or None), and its values: fitness, what is
      minimized, the sum of objective (a list with a value for each model),
      penalty (of the soft constraints) and energy_term, or None if overlap
      (the largest rmin / r) is above 1; mse and std (lists, see
      _SurrogateObjective); energy (eV/atom); and converged, relax_steps and
      max_force (eV/Å, None if the energy model does not give them) of its
      relaxation. Values that are not finite, and those of failed
      relaxations, are None.
    - generations: a dict of lists with an entry for each generation: best and
      median (fitness), distinct, converged and size (of the population), Vuc
      (Å^3) and seconds (the first includes the setup).
    - operators: for each, the children accepted and the attempts rejected for
      an inverted cell (or one that is not finite), a cell that is not sane,
      and overlapping atoms.
    - candidates: a list of dicts, best first, of the candidates of the
      selection after their further relaxation: id, the same values,
      matched_by (the ids of the worse individuals that match it, among those
      ranked before the last candidate was found), dataset_match (the index
      of the first dataset structure it matches, or None), status:
      'selected', 'rejected by <constraint>', 'duplicate' (of the selected
      one with the id duplicate_of), 'avoided' (matches a structure of
      avoid), 'in dataset' (matches one of the dataset, with
      distinct_from_dataset), 'invalid' (infinite fitness) or 'not
      checked' (N were already selected); and checks, a list of a dict for
      each constraint checked: its name, whether it rejected, seconds, and
      its diagnostics (its attributes last_*, e.g. those of MLIPBurnIn).
    - dataset_excluded: with distinct_from_dataset, the [id, index of the
      dataset structure it matches] of those left out of the candidates.
    - avoided: the [id, position in avoid of the structure it matches] of
      those left out of the candidates.
    - selected: the ids of the returned structures, in order.
    - seconds: the wall time of each phase, and in total: setup, relax,
      score, duplicates and children for the search, and final_duplicates
      (finding the candidates), final_relax, final_score and constraints for
      the selection.
    - stop_reason: 'gens', 'time_limit' or 'no finite fitness'.
    - settings: the arguments of run, with the energy_scale used (the factor
      of the energy in the fitness) as energy_scale_used.
    ActiveLearning saves it in the progress file (see
    ActiveLearning.opt_step).

    Structure log: if save_structure_log, self.structure_log (otherwise None)
    holds the structures and predictions behind the log, as numpy arrays
    (float32), which ActiveLearning saves in a .npz file for each objective
    of each step. The first axis of the arrays is the id of the individual,
    or, for those whose name starts with candidate_, the position in the log's
    candidates (after their further relaxation). Rows of failed relaxations
    are NaN.
    - log: the log above, as a JSON string (whether or not save_log)
    - atomic_numbers, (natoms,), of the sites of every structure
    - frac_coords, (n, natoms, 3), and lattice, (n, 3, 3), relaxed
    - initial_frac_coords and initial_lattice, the same before the relaxation
      (also for those whose relaxation failed). Only for the individuals, as
      the further relaxation of a candidate starts from the individual.
    - for each model m, members_raw_m, (n, k, outdim), and the nuisance
      parameters, e.g. dE0_m, amplitude_m and bkg_coefs_m for EXAFS (see
      _SurrogateObjective)
    - for each model m, scale_m, the calibration of its spread (which
      members_raw_m is without), and target_m; and for EXAFS k_raw_m and
      k_fitted_m, the k of the points of the predictions and the target, and
      nuisance_settings_m, a JSON string.
    The spectra the objective compared to the target are not stored, as they
    follow from these (see simulation.exafs.fitted_members_from_log).
    The samples only scored to choose the initial population from a larger
    init_pool are in neither log."""
    settings = {key: to_json_value(value) for key, value in locals().items()
      if key not in ('self', 'models', 'dataset', 'objective', 'sampler',
      'constraints', 'energy_model', 'avoid', 'kwargs')}
    self.log = None
    self.structure_log = None
    logging = save_log or save_structure_log
    t_start = time.perf_counter()
    # Wall time of each phase. Those of the selection are timed apart from the
    # same ones of the search, by the prefix
    seconds = {}
    phase_prefix = ''

    @contextmanager
    def clock(phase):
      t0 = time.perf_counter()
      try:
        yield
      finally:
        key = phase_prefix + phase
        seconds[key] = seconds.get(key, 0.0) + time.perf_counter() - t0

    if energy_model is None:
      raise ValueError('USPEX relaxes every structure, so it needs an '
        'energy_model')
    device = models[0].device
    M = len(models)
    if relax_cell is None:
      relax_cell = optimize_lattice
    if n_candidates is None:
      n_candidates = 4 * N
    if init_pool is None:
      init_pool = pop
    pop = int(pop)
    n_elite = min(int(n_elite), pop - 1)
    settings.update({'relax_cell': bool(relax_cell), 'n_candidates':
      int(n_candidates), 'init_pool': int(init_pool), 'pop': pop,
      'n_elite': n_elite, 'constraints': [type(c).__name__
      for c in constraints], 'objective': type(objective).__name__})

    if uspex_constraints is None:
      soft_constraints = [c for c in constraints if not c.hard_only and (
        not hasattr(c, 'mlip'))]
    else:
      soft_constraints = [c for c in constraints
        if type(c).__name__ in uspex_constraints]
    overlap_constraints = [c for c in constraints if hasattr(c,
      'max_overlap')]
    print('USPEX soft constraints: ' + (', '.join(type(c).__name__
      for c in soft_constraints) or 'none'), flush = True)

    pool = [sampler.sample() for _ in range(init_pool)] if random_starts else [
      dataset.structures[j].copy() if j < dataset.N else sampler.sample()
      for j in range(init_pool)]
    origins = [('dataset' if not random_starts and j < dataset.N else
      'sample', []) for j in range(init_pool)]
    template = pool[0]
    natoms = len(template)
    groups = species_groups(template)
    # Every structure is kept with its sites in the template's species order
    # (the models and rms_distance rely on it)
    pool = [to_template_order(s, template) for s in pool]
    probs = np.array([p_heredity, p_lattice,
      p_permutation if len(groups) > 1 else 0.0, p_rattle], dtype = float)
    if probs.sum() <= 0:
      raise ValueError('USPEX needs a variation operator with a nonzero '
        'probability')
    probs = probs / probs.sum()
    op_names = ['heredity', 'lattice', 'permutation', 'rattle']

    surrogate = _SurrogateObjective(models, dataset, objective,
      soft_constraints, template, device, batch_size,
      overlap_constraints = overlap_constraints, save_details = logging,
      save_spectra = save_structure_log)
    # The energy only enters the fitness with a nonzero weight; otherwise it is
    # never evaluated for the fitness (the auto scale's dataset energies
    # included), and is used only by the relaxation
    scale = 0.0
    if energy_scale_mult and energy_scale != 0:
      if energy_scale == 'auto':
        ratio = auto_energy_scale(models, dataset, objective, energy_model,
          surrogate.nuisances, surrogate.targets, device)
        if ratio is None:
          raise ValueError('The auto energy scale could not be computed from '
            'the dataset; give a numeric energy_scale')
        scale = energy_scale_mult * ratio
      else:
        scale = energy_scale_mult * float(energy_scale)
    if scale != 0:
      surrogate.energy_model = energy_model
      surrogate.energy_scale = scale
      print(f'USPEX energy scale: {scale:.4g}', flush = True)
    else:
      print('USPEX: no energy in the fitness (the energy model only relaxes)',
        flush = True)
    settings['energy_scale_used'] = float(scale)

    def tensors(structures):
      pos = torch.stack([torch.tensor(s.cart_coords, dtype = torch.float32,
        device = device) for s in structures])
      cell = torch.stack([torch.tensor(s.lattice.matrix,
        dtype = torch.float32, device = device) for s in structures])
      return pos, cell

    def score(structures):
      """Fitness (S,) and per model objective (M, S) of the structures."""
      with clock('score'):
        pos, cell = tensors(structures)
        total, objs, overlaps = surrogate.total(pos, cell)
        total = torch.where(overlaps > 1, torch.full_like(total,
          float('inf')), total)
        return total.cpu().numpy().astype(float), objs.cpu()

    def relax(structures, steps, fmax):
      """The relaxed structures (None if failed), their energies per atom,
      whether they converged, and the steps and largest force of each
      relaxation (see BaseEnergy.last_relaxations; None if not known)."""
      with clock('relax'):
        out = energy_model.relax_many(structures, fmax = fmax,
          steps = steps, relax_cell = relax_cell)
      info = getattr(energy_model, 'last_relaxations', None)
      if info is None or len(info) != len(structures):
        info = [None] * len(structures)
      relaxed, energies, converged = [], [], []
      for r in out:
        if r is None or not (np.all(np.isfinite(r[0])) and np.all(
          np.isfinite(r[1]))) or abs(np.linalg.det(r[1])) < 1e-6:
          relaxed.append(None)
          energies.append(np.nan)
          converged.append(False)
          continue
        # Back to the template's site order and fractional coordinates
        frac = r[0] @ np.linalg.inv(r[1])
        relaxed.append(make_structure(template, frac, r[1]))
        energies.append(float(r[2]) / natoms)
        converged.append(bool(r[3]))
      return relaxed, energies, converged, info

    def evaluate(structures, steps, fmax = relax_fmax, keep_failed = False):
      """Individuals (dicts) of the structures relaxed to fmax for at most
      steps steps, scored, without those whose relaxation failed (or with
      None in their place, if keep_failed). 'fmax' records the force the
      relaxation went to."""
      relaxed, energies, converged, info = relax(structures, steps, fmax)
      ok = [k for k, r in enumerate(relaxed) if r is not None]
      fitness = np.full(len(structures), np.inf)
      objs = torch.full((M, len(structures)), float('inf'))
      details = {}
      if ok:
        f, o = score([relaxed[k] for k in ok])
        fitness[ok] = f
        objs[:, ok] = o
        for key, v in (surrogate.details or {}).items():
          details[key] = torch.full((*v.shape[:-1], len(structures)),
            float('nan'))
          details[key][..., ok] = v.cpu().to(details[key].dtype)
        spectra = surrogate.spectra
      out = [None if relaxed[k] is None else {'structure': relaxed[k],
        'fitness': float(fitness[k]), 'objs': objs[:, k],
        'energy': energies[k], 'converged': converged[k], 'fmax': fmax,
        'relax_steps': None if info[k] is None else info[k]['steps'],
        'max_force': None if info[k] is None else info[k]['max_force'],
        **{key: v[..., k] for key, v in details.items()}}
        for k in range(len(structures))]
      if save_structure_log:
        for row, k in enumerate(ok):
          out[k]['spectra'] = [{key: v[row].numpy() for key, v in s.items()}
            for s in spectra]
      return out if keep_failed else [d for d in out if d is not None]

    individuals_log = []
    # The individuals by id, None if failed (for the structure log)
    all_individuals = []
    # The structures they were relaxed from, by id
    initial_structures = []
    def log_values(d):
      return {**{key: to_json_number(d[key]) for key in ('fitness', 'penalty',
        'energy_term', 'overlap', 'energy')},
        **{key: [to_json_number(x) for x in d[key]] for key in ('objective',
        'mse', 'std')}, 'converged': d['converged'],
        'relax_steps': d['relax_steps'], 'max_force': None if (
        d['max_force'] is None) else to_json_number(d['max_force'])}

    def log_generation(individuals, structures, origins, generation):
      """Logs the new individuals (None if failed) of a generation, relaxed
      from structures, with the (operator, parent ids) of each in origins, and
      gives them their ids. Returns those that did not fail."""
      if logging:
        failed = {**dict.fromkeys(('fitness', 'penalty', 'energy_term',
          'overlap', 'energy', 'objective', 'mse', 'std')),
          'converged': False, 'relax_steps': None, 'max_force': None}
        if save_structure_log:
          initial_structures.extend(structures)
        for d, (operator, parent_ids) in zip(individuals, origins):
          if d is not None:
            d['id'] = len(individuals_log)
          individuals_log.append({'generation': generation,
            'operator': operator, 'parents': parent_ids,
            **(failed if d is None else log_values(d)), 'duplicate_of': None})
          if save_structure_log:
            all_individuals.append(d)
      return [d for d in individuals if d is not None]

    def structure_arrays(individuals, prefix = ''):
      """The arrays of the structure log with a row for each of individuals
      (None if failed)."""
      def stack(values):
        shape = next((np.shape(v) for v in values if v is not None), None)
        return None if shape is None else np.stack([np.full(shape, np.nan)
          if v is None else v for v in values]).astype(np.float32)
      arrays = {'frac_coords': stack([None if d is None else
        d['structure'].frac_coords for d in individuals]),
        'lattice': stack([None if d is None else
        d['structure'].lattice.matrix for d in individuals])}
      first = next((d for d in individuals if d is not None), None)
      if first is not None:
        for m in range(M):
          for key in first['spectra'][m]:
            arrays[f'{key}_{m}'] = stack([None if d is None else
              d['spectra'][m][key] for d in individuals])
      return {prefix + key: v for key, v in arrays.items() if v is not None}

    matcher = make_matcher(match_tols)

    def same(a, b, energy_tol = 0.01):
      """Whether individuals (or structures, with energy None) a and b are
      the same structure: close in energy per atom (within energy_tol, eV, if
      both are known) and volume, and matched by the StructureMatcher."""
      sa = a['structure'] if isinstance(a, dict) else a
      sb = b['structure'] if isinstance(b, dict) else b
      if isinstance(a, dict) and isinstance(b, dict) and np.isfinite(
        a['energy']) and np.isfinite(b['energy']) and abs(
        a['energy'] - b['energy']) > energy_tol:
        return False
      return structures_match(matcher, sa, sb)

    def mark_duplicates(individuals):
      """Sorts the individuals by fitness and flags each that matches a
      better one."""
      individuals.sort(key = lambda d: d['fitness'])
      kept = []
      for d in individuals:
        match = next((k for k in kept if same(d, k)), None) if np.isfinite(
          d['fitness']) else None
        d['duplicate'] = match is not None
        d['duplicate_of'] = None if match is None else match.get('id')
        if not d['duplicate'] and np.isfinite(d['fitness']):
          kept.append(d)
      return len(kept)

    def dataset_match(d):
      """The index of the first dataset structure that individual d matches,
      or None."""
      return next((j for j, s in enumerate(dataset.structures)
        if same(d['structure'], s)), None)

    def avoid_match(d):
      """The position of the first structure of avoid that individual d
      matches, or None."""
      return next((j for j, s in enumerate(avoid)
        if same(d['structure'], s)), None)

    rejectors = [c for c in overlap_constraints]
    def acceptable(frac, mat):
      """The structure, or None and why it is rejected."""
      if not sane_cell(mat, min_angle):
        return None, 'cell'
      s = make_structure(template, frac, mat)
      for c in rejectors:
        if c.hard_constraint(s):
          return None, 'overlap'
      return s, None

    # 1. Initial population
    seconds['setup'] = time.perf_counter() - t_start
    if init_pool > pop:
      f, _ = score(pool)
      order = np.argsort(f, kind = 'stable')
      pool = [pool[k] for k in order[:pop]]
      origins = [origins[k] for k in order[:pop]]
      print(f'USPEX: kept the best {pop} of {init_pool} samples (objective '
        f'{f[order[0]]:.4g} to {f[order[pop - 1]]:.4g}, as sampled)',
        flush = True)
    population = log_generation(evaluate(pool, relax_steps,
      keep_failed = True), pool, origins, 0)
    archive = list(population)
    obj_values = torch.full((M, gens, pop), float('nan')
      ) if save_obj_values else None

    Vuc = None
    op_counts = np.zeros(4, dtype = int)
    op_rejections = [{'inverted': 0, 'cell': 0, 'overlap': 0}
      for _ in op_names]
    generations_log = []
    stop_reason = 'gens'
    # Wall time of each generation (the first includes the setup and the
    # initial pool)
    gen_times = []
    t_gen = t_start
    for g in range(gens):
      now = time.perf_counter()
      gen_times.append(now - t_gen)
      t_gen = now
      with clock('duplicates'):
        n_distinct = mark_duplicates(population)
      if logging:
        for d in population:
          if individuals_log[d['id']]['generation'] == g:
            individuals_log[d['id']]['duplicate_of'] = d['duplicate_of']
      parents = [d for d in population if not d['duplicate']]
      fitness = np.array([d['fitness'] for d in parents])
      finite = fitness[np.isfinite(fitness)]
      best = sorted(parents[:N_adapt], key = lambda d: d['fitness'])
      mean_volume = np.mean([d['structure'].volume for d in best]) if (
        best) else template.volume
      Vuc = mean_volume if Vuc is None else (w_adapt * Vuc + (1 - w_adapt)
        * mean_volume)
      if save_obj_values:
        for k, d in enumerate(population[:pop]):
          obj_values[:, g, k] = d['objs']
      n_conv = sum(d['converged'] for d in population)
      print(f'USPEX generation {g + 1}/{gens}: best {finite.min():.4g}, '
        f'median {np.median(finite):.4g}, {n_distinct} distinct of '
        f'{len(population)}, {n_conv} relaxations converged, Vuc '
        f'{Vuc:.1f} Å^3, {(time.perf_counter() - t_start) / 60:.1f} min'
        if len(finite) else f'USPEX generation {g + 1}/{gens}: no finite '
        'fitness', flush = True)
      generations_log.append({'best': to_json_number(finite.min()) if (
        len(finite)) else None, 'median': to_json_number(np.median(finite)
        ) if len(finite) else None, 'distinct': n_distinct,
        'converged': int(n_conv), 'size': len(population),
        'Vuc': to_json_number(Vuc), 'seconds': to_json_number(
        gen_times[-1])})
      if len(finite) == 0:
        stop_reason = 'no finite fitness'
        break
      if g == gens - 1:
        break
      if time_limit is not None:
        elapsed = time.perf_counter() - t_start
        expected = max(gen_times)
        if elapsed + expected * (1 + time_reserve) > time_limit:
          print(f'USPEX: stopping after {g + 1} generations to stay within '
            f'the time limit of {time_limit / 60:.1f} min ({elapsed / 60:.1f} '
            f'min used, about {expected / 60:.1f} min per generation)',
            flush = True)
          stop_reason = 'time_limit'
          break

      # Next generation: the elite, then children
      t_children = time.perf_counter()
      elite = [d for d in parents if np.isfinite(d['fitness'])][:n_elite]
      weights = rank_weights(fitness, survival, select_p)
      canon = [(d['structure'].frac_coords, canonical_lattice(
        d['structure'].lattice)) for d in parents]
      children = []
      origins = []
      while len(elite) + len(children) < pop:
        child = None
        for _ in range(max_tries):
          op = np.random.choice(4, p = probs)
          if op == 0 and len(parents) > 1 and np.count_nonzero(weights) > 1:
            i, j = np.random.choice(len(parents), 2, replace = False,
              p = weights)
            frac, mat = heredity(canon[i][0], canon[i][1], canon[j][0],
              canon[j][1], groups, shift1prob, shift2prob)
          else:
            if op == 0:
              op = 1
            i = np.random.choice(len(parents), p = weights)
            if op == 1:
              frac, mat = lattice_mutation(*canon[i], σl = σl)
            elif op == 2:
              frac, mat = permutation(*canon[i], groups, nperms = nperms)
            else:
              frac, mat = rattle(*canon[i], σr = σr)
          det = np.linalg.det(mat)
          if not np.isfinite(det) or det <= 0:
            op_rejections[op]['inverted'] += 1
            continue
          mat = mat * (Vuc / det) ** (1 / 3)
          child, reason = acceptable(frac, mat)
          if child is None:
            op_rejections[op][reason] += 1
          else:
            op_counts[op] += 1
            origin = (op_names[op], [i, j] if op == 0 else [i])
            break
        if child is None:
          i = np.random.choice(len(parents), p = weights)
          child = parents[i]['structure'].copy()
          origin = ('copy', [i])
        children.append(child)
        if logging:
          origins.append((origin[0], [parents[k]['id'] for k in origin[1]]))
      seconds['children'] = seconds.get('children', 0.0) + (
        time.perf_counter() - t_children)
      new = log_generation(evaluate(children, relax_steps,
        keep_failed = True), children, origins, g + 1)
      archive += new
      population = elite + new

    print('USPEX operators used: ' + ', '.join(f'{name} {n}' for name, n in
      zip(op_names, op_counts) if probs[op_names.index(name)] > 0),
      flush = True)

    # 3. Selection
    ranked = sorted([d for d in archive if np.isfinite(d['fitness'])],
      key = lambda d: d['fitness'])
    candidates = []
    dataset_excluded = []
    avoided = []
    phase_prefix = 'final_'
    with clock('duplicates'):
      for d in ranked:
        if distinct_from_dataset:
          match = dataset_match(d)
          if match is not None:
            dataset_excluded.append([d.get('id'), match])
            continue
        match = avoid_match(d)
        if match is not None:
          avoided.append([d.get('id'), match])
          continue
        match = next((c for c in candidates if same(d, c)), None)
        if match is not None:
          match['matched_by'].append(d.get('id'))
          continue
        d['matched_by'] = []
        candidates.append(d)
        if len(candidates) == n_candidates:
          break
    print(f'USPEX: {len(candidates)} distinct candidates from {len(archive)} '
      'relaxed structures' + (f'; {len(avoided)} matched a structure already '
      'suggested' if len(avoid) > 0 else ''), flush = True)
    # Always done, even past the time limit, so the suggestions are relaxed
    # to final_relax_fmax
    unconverged = [k for k, d in enumerate(candidates) if not d['converged']
      or d['fmax'] > final_relax_fmax]
    if unconverged and final_relax_steps:
      print(f'USPEX: relaxing {len(unconverged)} candidates further, to '
        f'{final_relax_fmax} eV/Å', flush = True)
      again = evaluate([candidates[k]['structure'] for k in unconverged],
        final_relax_steps, fmax = final_relax_fmax, keep_failed = True)
      for k, d in zip(unconverged, again):
        if d is None:
          print(f'  candidate {k}: further relaxation failed; kept as it '
            'was', flush = True)
          continue
        print(f'  candidate {k}: fitness {candidates[k]["fitness"]:.4g} -> '
          f'{d["fitness"]:.4g} after further relaxation ('
          f'{"converged" if d["converged"] else "not converged"})',
          flush = True)
        if logging:
          d['id'] = candidates[k]['id']
        d['matched_by'] = candidates[k]['matched_by']
        candidates[k] = d
      candidates.sort(key = lambda d: d['fitness'])
    for k, d in enumerate(candidates):
      print(f'  candidate {k}: fitness {d["fitness"]:.4g}, '
        f'{d["energy"]:.4f} eV/atom', flush = True)

    checks = [c for c in constraints if not c.hard_only] + [
      c for c in constraints if c.hard_only]
    selected = []
    selected_ids = []
    n_rejected = 0
    phase_prefix = ''
    for d in candidates:
      d['checks'] = []
      if not np.isfinite(d['fitness']):
        d['status'] = 'invalid'
        continue
      if avoid_match(d) is not None:
        d['status'] = 'avoided'
        continue
      # Again, as the further relaxation can bring it to one
      if distinct_from_dataset and dataset_match(d) is not None:
        d['status'] = 'in dataset'
        continue
      match = next((k for k, s in enumerate(selected) if same(
        d['structure'], s)), None)
      if match is not None:
        d['status'] = 'duplicate'
        d['duplicate_of'] = selected_ids[match]
        continue
      rejected = False
      for c in checks:
        t_check = time.perf_counter()
        with clock('constraints'):
          violated = bool(c.hard_constraint(d['structure']))
        d['checks'].append({'constraint': type(c).__name__,
          'rejected': violated, 'seconds': to_json_number(
          time.perf_counter() - t_check), **{key[len('last_'):]:
          to_json_value(value) for key, value in vars(c).items()
          if key.startswith('last_')}})
        if violated:
          reason = getattr(c, 'last_reason', None)
          print(f'Candidate rejected by {type(c).__name__}'
            + (f': {reason}' if reason else ''), flush = True)
          rejected = True
          d['status'] = f'rejected by {type(c).__name__}'
          n_rejected += 1
          break
      if not rejected:
        selected.append(d['structure'])
        d['status'] = 'selected'
        selected_ids.append(d.get('id'))
        if len(selected) == N:
          break
    print(f'USPEX: {n_rejected} candidates rejected by the constraints; '
      f'{len(selected)} of {N} selected in '
      f'{(time.perf_counter() - t_start) / 60:.1f} min' + (f' (limit '
      f'{time_limit / 60:.1f} min)' if time_limit is not None else ''),
      flush = True)
    if len(selected) < N:
      print(f'WARNING: only {len(selected)} of {N} requested structures '
        'pass the constraints and are distinct from each other'
        + (' and the dataset' if distinct_from_dataset else '') +
        '; consider more generations or n_candidates', flush = True)
    if logging:
      seconds['total'] = time.perf_counter() - t_start
      log = {'optimizer': 'USPEX',
        'individuals': {key: [d[key] for d in individuals_log]
          for key in individuals_log[0]},
        'generations': {key: [d[key] for d in generations_log]
          for key in generations_log[0]},
        'operators': {name: {'accepted': int(n), 'rejected': rejected}
          for name, n, rejected in zip(op_names, op_counts, op_rejections)},
        'candidates': [{'id': d['id'], **log_values(d),
          'matched_by': d['matched_by'], 'dataset_match': dataset_match(d),
          'status': d.get('status', 'not checked'),
          'duplicate_of': d['duplicate_of'] if d.get('status'
            ) == 'duplicate' else None, 'checks': d.get('checks', [])}
          for d in candidates],
        'dataset_excluded': dataset_excluded,
        'avoided': avoided,
        'selected': selected_ids,
        'seconds': {key: to_json_number(t) for key, t in seconds.items()},
        'stop_reason': stop_reason,
        'settings': settings}
      if save_log:
        self.log = log
      if save_structure_log:
        self.structure_log = {'log': np.array(json.dumps(log)),
          'atomic_numbers': np.array(template.atomic_numbers),
          'initial_frac_coords': np.array([s.frac_coords
            for s in initial_structures], dtype = np.float32),
          'initial_lattice': np.array([s.lattice.matrix
            for s in initial_structures], dtype = np.float32),
          **structure_arrays(all_individuals),
          **structure_arrays(candidates, 'candidate_')}
        for m in range(M):
          self.structure_log[f'scale_{m}'] = np.array(float(getattr(
            models[m], 'scalar', 1.0)))
          self.structure_log[f'target_{m}'] = np.asarray(dataset.targets[m])
          if hasattr(surrogate.nuisances[m], 'settings'):
            self.structure_log[f'nuisance_settings_{m}'] = np.array(
              json.dumps(surrogate.nuisances[m].settings))
          for name, k in (('k_raw', getattr(dataset.simfuncs[m], 'raw_k',
            None)), ('k_fitted', getattr(surrogate.nuisances[m], 'k_out',
            None))):
            if k is not None:
              self.structure_log[f'{name}_{m}'] = (k.cpu().numpy()
                if torch.is_tensor(k) else np.asarray(k))
    return selected, obj_values
