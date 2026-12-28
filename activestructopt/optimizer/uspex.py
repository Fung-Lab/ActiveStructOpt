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
import numpy as np
import torch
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

def sane_cell(mat, min_angle = 30.0):
  """Whether the cell is right handed, finite and has no angle below
  min_angle (or above 180 - min_angle) degrees."""
  if not np.all(np.isfinite(mat)) or np.linalg.det(mat) <= 0:
    return False
  angles = np.array(Lattice(mat).angles)
  return bool(np.all(angles >= min_angle) and np.all(
    angles <= 180 - min_angle))

@registry.register_optimizer("USPEX")
class USPEX(BaseOptimizer):
  def __init__(self) -> None:
    pass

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
    match_tols = (0.2, 0.3, 5.0), batch_size = 128, save_obj_values = False,
    time_limit = None, time_reserve = 1.0, distinct_from_dataset = False,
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
    StructureMatcher with (ltol, stol, angle_tol) = match_tols, after a
    check of the energy and volume) is a duplicate, which is never chosen
    as a parent. The next generation keeps the n_elite best distinct
    structures as they are (elitism), and fills the rest with children of
    parents chosen with the USPEX rank weights (see rank_weights, survival
    and select_p), each made by one variation operator, chosen with
    probabilities proportional to p_heredity, p_lattice, p_permutation
    (not for one species) and p_rattle:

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
    keeping up to n_candidates (default 4 N) that do not match each other,
    so a suggestion is a real alternative if the simulation of a better one
    fails. They may match a dataset structure unless distinct_from_dataset:
    an objective that accounts for the uncertainty (e.g.
    ExpectedImprovement) is left to favor new structures by itself, but one
    that does not (e.g. MSE) may suggest the same structure again. Those not
    yet relaxed to final_relax_fmax (eV/Å) are relaxed further, for at most
    final_relax_steps steps, and scored again: those whose relaxation did
    not converge and, if final_relax_fmax is below relax_fmax (a looser
    relaxation during the search, which is enough to tell the basins
    apart), all of them. The first N
    of them, by fitness, that no constraint (including hard_only ones, e.g.
    MLIPBurnIn) rejects are returned, the cheaper constraints checked
    first.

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
    generations not run are NaN)."""
    t_start = time.perf_counter()
    if energy_model is None:
      raise ValueError('USPEX relaxes every structure, so it needs an '
        'energy_model')
    from pymatgen.analysis.structure_matcher import StructureMatcher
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
      overlap_constraints = overlap_constraints)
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

    def tensors(structures):
      pos = torch.stack([torch.tensor(s.cart_coords, dtype = torch.float32,
        device = device) for s in structures])
      cell = torch.stack([torch.tensor(s.lattice.matrix,
        dtype = torch.float32, device = device) for s in structures])
      return pos, cell

    def score(structures):
      """Fitness (S,) and per model objective (M, S) of the structures."""
      pos, cell = tensors(structures)
      total, objs, overlaps = surrogate.total(pos, cell)
      total = torch.where(overlaps > 1, torch.full_like(total,
        float('inf')), total)
      return total.cpu().numpy().astype(float), objs.cpu()

    def relax(structures, steps, fmax):
      """The relaxed structures (None if failed), their energies per atom
      and whether they converged."""
      out = energy_model.relax_many(structures, fmax = fmax,
        steps = steps, relax_cell = relax_cell)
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
      return relaxed, energies, converged

    def evaluate(structures, steps, fmax = relax_fmax, keep_failed = False):
      """Individuals (dicts) of the structures relaxed to fmax for at most
      steps steps, scored, without those whose relaxation failed (or with
      None in their place, if keep_failed). 'fmax' records the force the
      relaxation went to."""
      relaxed, energies, converged = relax(structures, steps, fmax)
      ok = [k for k, r in enumerate(relaxed) if r is not None]
      fitness = np.full(len(structures), np.inf)
      objs = torch.full((M, len(structures)), float('inf'))
      if ok:
        f, o = score([relaxed[k] for k in ok])
        fitness[ok] = f
        objs[:, ok] = o
      out = [None if relaxed[k] is None else {'structure': relaxed[k],
        'fitness': float(fitness[k]), 'objs': objs[:, k],
        'energy': energies[k], 'converged': converged[k], 'fmax': fmax}
        for k in range(len(structures))]
      return out if keep_failed else [d for d in out if d is not None]

    # Primitive cells, so different supercells of one structure match (e.g.
    # anatase in several 24-atom cells), and supercells attempted, so a
    # structure that reduces to a smaller cell still matches a distorted
    # copy that does not reduce. The tolerances are unchanged by either
    matcher = StructureMatcher(ltol = match_tols[0], stol = match_tols[1],
      angle_tol = match_tols[2], primitive_cell = True, scale = False,
      attempt_supercell = True)

    def same(a, b, energy_tol = 0.01, volume_tol = 0.05):
      """Whether individuals (or structures, with energy None) a and b are
      the same structure: close in energy per atom and volume, and matched
      by the StructureMatcher."""
      sa = a['structure'] if isinstance(a, dict) else a
      sb = b['structure'] if isinstance(b, dict) else b
      if isinstance(a, dict) and isinstance(b, dict) and np.isfinite(
        a['energy']) and np.isfinite(b['energy']) and abs(
        a['energy'] - b['energy']) > energy_tol:
        return False
      if abs(sa.volume - sb.volume) > volume_tol * max(sa.volume, sb.volume):
        return False
      try:
        return bool(matcher.fit(sa, sb))
      except Exception:
        return False

    def mark_duplicates(individuals):
      """Sorts the individuals by fitness and flags each that matches a
      better one."""
      individuals.sort(key = lambda d: d['fitness'])
      kept = []
      for d in individuals:
        d['duplicate'] = np.isfinite(d['fitness']) and any(
          same(d, k) for k in kept)
        if not d['duplicate'] and np.isfinite(d['fitness']):
          kept.append(d)
      return len(kept)

    rejectors = [c for c in overlap_constraints]
    def acceptable(frac, mat):
      if not sane_cell(mat, min_angle):
        return None
      s = make_structure(template, frac, mat)
      for c in rejectors:
        if c.hard_constraint(s):
          return None
      return s

    # 1. Initial population
    if init_pool > pop:
      f, _ = score(pool)
      order = np.argsort(f, kind = 'stable')
      pool = [pool[k] for k in order[:pop]]
      print(f'USPEX: kept the best {pop} of {init_pool} samples (objective '
        f'{f[order[0]]:.4g} to {f[order[pop - 1]]:.4g}, as sampled)',
        flush = True)
    population = evaluate(pool, relax_steps)
    archive = list(population)
    obj_values = torch.full((M, gens, pop), float('nan')
      ) if save_obj_values else None

    Vuc = None
    op_counts = np.zeros(4, dtype = int)
    # Wall time of each generation (the first includes the setup and the
    # initial pool)
    gen_times = []
    t_gen = t_start
    for g in range(gens):
      now = time.perf_counter()
      gen_times.append(now - t_gen)
      t_gen = now
      n_distinct = mark_duplicates(population)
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
      if g == gens - 1 or len(finite) == 0:
        break
      if time_limit is not None:
        elapsed = time.perf_counter() - t_start
        expected = max(gen_times)
        if elapsed + expected * (1 + time_reserve) > time_limit:
          print(f'USPEX: stopping after {g + 1} generations to stay within '
            f'the time limit of {time_limit / 60:.1f} min ({elapsed / 60:.1f} '
            f'min used, about {expected / 60:.1f} min per generation)',
            flush = True)
          break

      # Next generation: the elite, then children
      elite = [d for d in parents if np.isfinite(d['fitness'])][:n_elite]
      weights = rank_weights(fitness, survival, select_p)
      canon = [(d['structure'].frac_coords, canonical_lattice(
        d['structure'].lattice)) for d in parents]
      children = []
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
            continue
          mat = mat * (Vuc / det) ** (1 / 3)
          child = acceptable(frac, mat)
          if child is not None:
            op_counts[op] += 1
            break
        if child is None:
          child = parents[np.random.choice(len(parents), p = weights)][
            'structure'].copy()
        children.append(child)
      new = evaluate(children, relax_steps)
      archive += new
      population = elite + new

    print('USPEX operators used: ' + ', '.join(f'{name} {n}' for name, n in
      zip(op_names, op_counts) if probs[op_names.index(name)] > 0),
      flush = True)

    # 3. Selection
    ranked = sorted([d for d in archive if np.isfinite(d['fitness'])],
      key = lambda d: d['fitness'])
    candidates = []
    for d in ranked:
      if distinct_from_dataset and any(same(d['structure'], s)
        for s in dataset.structures):
        continue
      if any(same(d, c) for c in candidates):
        continue
      candidates.append(d)
      if len(candidates) == n_candidates:
        break
    print(f'USPEX: {len(candidates)} distinct candidates from {len(archive)} '
      'relaxed structures', flush = True)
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
        candidates[k] = d
      candidates.sort(key = lambda d: d['fitness'])
    for k, d in enumerate(candidates):
      print(f'  candidate {k}: fitness {d["fitness"]:.4g}, '
        f'{d["energy"]:.4f} eV/atom', flush = True)

    checks = [c for c in constraints if not c.hard_only] + [
      c for c in constraints if c.hard_only]
    selected = []
    n_rejected = 0
    for d in candidates:
      if not np.isfinite(d['fitness']) or any(same(d['structure'], s)
        for s in selected):
        continue
      rejected = False
      for c in checks:
        if c.hard_constraint(d['structure']):
          reason = getattr(c, 'last_reason', None)
          print(f'Candidate rejected by {type(c).__name__}'
            + (f': {reason}' if reason else ''), flush = True)
          rejected = True
          n_rejected += 1
          break
      if not rejected:
        selected.append(d['structure'])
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
    return selected, obj_values
