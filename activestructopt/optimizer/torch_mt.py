from activestructopt.model.base import BaseModel
from activestructopt.dataset.base import BaseDataset
from activestructopt.objective.base import BaseObjective
from activestructopt.optimizer.base import (BaseOptimizer, BestPerStart,
  alloc_retries)
from activestructopt.sampler.base import BaseSampler
from activestructopt.constraint.base import BaseConstraint
from activestructopt.energy.base import BaseEnergy
from activestructopt.common.registry import registry
from pymatgen.core.structure import IStructure
from pymatgen.core import Lattice
import torch
import numpy as np

def _mad(x):
  """Median absolute deviation of the 1D array x."""
  return float(np.median(np.abs(x - np.median(x))))

def auto_energy_scale(models, dataset, objective, energy_model, nuisances,
  targets, device, batch_size = 32):
  """MAD(L) / MAD(E) over the dataset structures, where L is the surrogate
  objective (summed over the models, after the nuisance fit, as in the
  optimizer) and E the energy (eV) of each structure: the energy weight that
  makes the two terms vary by comparable amounts across the dataset. The
  median absolute deviation is used rather than the standard deviation so a
  few outliers (e.g. a high energy structure) do not set the scale. Returns
  None if either spread is zero or not finite."""
  structures = dataset.structures
  Ls, Es = [], []
  start = 0
  while start < len(structures):
    stop = min(start + batch_size, len(structures))
    try:
      with torch.no_grad():
        pos = [torch.tensor(s.cart_coords, dtype = torch.float32,
          device = device) for s in structures[start:stop]]
        cell = [torch.tensor(s.lattice.matrix, dtype = torch.float32,
          device = device) for s in structures[start:stop]]
        batch_data = models[0].batch_pos_cell(pos, cell, structures[0])
        predictions = [models[m].predict(batch_data, prepared = True,
          mask = dataset.simfuncs[m].mask, return_members =
          objective.needs_members) for m in range(len(models))]
        for m, nu in enumerate(nuisances):
          if nu is not None:
            predictions[m] = nu.apply(predictions[m], targets[m],
              nu.initial_params(predictions[m], targets[m]))
        objs, _ = objective.get(predictions, targets, device = device,
          N = stop - start, M = len(models))
        Ls.append(torch.sum(objs, dim = 0).detach().cpu().numpy())
        Es.append(energy_model.get(batch_data).detach().cpu().numpy())
        del predictions, objs, batch_data
      start = stop
    except torch.cuda.OutOfMemoryError:
      torch.cuda.empty_cache()
      assert batch_size > 1, "Out of memory with only one structure"
      batch_size //= 2
  L, E = np.concatenate(Ls), np.concatenate(Es)
  keep = np.isfinite(L) & np.isfinite(E)
  mad_L, mad_E = _mad(L[keep]), _mad(E[keep])
  print(f'Auto energy scale: MAD(L) = {mad_L:.4g}, MAD(E) = {mad_E:.4g} eV '
    f'over {int(keep.sum())} dataset structures', flush = True)
  if not (mad_L > 0 and mad_E > 0 and np.isfinite(mad_L / mad_E)):
    return None
  return mad_L / mad_E

@registry.register_optimizer("TorchMT")
class TorchMT(BaseOptimizer):
  supports_avoid = True
  uses_gradients = True

  def __init__(self) -> None:
    pass

  def run(self, models: list[BaseModel], dataset: BaseDataset,
    objective: BaseObjective, sampler: BaseSampler,
    constraints: list[BaseConstraint], N = 1, starts = 128,
    iters_per_start = 100, optimizer = "Adam",
    optimizer_args = {}, optimize_atoms = True,
    optimize_lattice = False, save_obj_values = False,
    pos_lr = 0.001, cell_lr = 0.001, random_starts = False,
    save_only_constrained_structures = False, min_distance = 0.25,
    energy_model: BaseEnergy = None, energy_scale = 0.0,
    energy_scale_mult = 1.0, nuisance_lr = None, avoid = (),
    **kwargs) -> list[IStructure]:
    """Returns the best structure found by each start, sorted by objective,
    keeping only the first N that are at least min_distance (Å, see
    optimizer.base.rms_distance) from each other, the dataset and the
    structures of avoid.

    If energy_model is given and energy_scale is nonzero, energy_scale times
    the energy (eV) of each structure is added to its objective. With
    energy_scale = 'auto', the scale is energy_scale_mult times MAD(L) /
    MAD(E) over the dataset structures (see auto_energy_scale), recomputed
    at every call, so energy_scale_mult is in units of that spread ratio and
    carries over between targets and objectives. If the ratio cannot be
    computed, the energy is not used. A numeric energy_scale is also
    multiplied by energy_scale_mult.

    Constraints with hard_only set (e.g. MLIPBurnIn) are left out of the
    objective and applied to the suggested structures as they are selected:
    candidates they reject are skipped in favor of the next best.

    If a simulation has structure-wide nuisance parameters (see
    BaseSimulation.get_nuisance, e.g. ΔE0 of EXAFS), each start has its own,
    initialized from the predictions for its starting structure (a grid
    search for ΔE0) and optimized alongside the structure with learning rate
    nuisance_lr (or the simulation's default). The model's predictions are
    of the raw spectra, which the nuisance fit maps onto the target before
    the objective."""
    self.check_objective(objective)
    # Hard only constraints (e.g. MLIPBurnIn) are not differentiable, so they
    # filter the suggested structures instead of entering the objective
    hard_constraints = [c for c in constraints if c.hard_only]
    constraints = [c for c in constraints if not c.hard_only]

    auto_scale = isinstance(energy_scale, str)
    if auto_scale and energy_scale != 'auto':
      raise ValueError(f"energy_scale must be a number or 'auto', not "
        f"{energy_scale!r}")
    use_energy = energy_model is not None and energy_scale_mult != 0.0 and (
      auto_scale or energy_scale != 0.0)
    if use_energy and not auto_scale:
      energy_scale = energy_scale_mult * energy_scale

    starting_structures = [sampler.sample(
      ) for _ in range(starts)] if random_starts else [dataset.structures[
      j].copy() if j < dataset.N else sampler.sample(
      ) for j in range(starts)]

    obj_values = torch.zeros((len(models), iters_per_start, starts),
      device = 'cpu') if save_obj_values else None

    device = models[0].device
    nstarts = len(starting_structures)
    # Best structures found by each start. The unmodified starts taken from
    # the dataset are not recorded, as they have already been simulated.
    best = BestPerStart(nstarts, device,
      save_only_constrained = save_only_constrained_structures,
      skip_first = [(not random_starts) and j < dataset.N
        for j in range(nstarts)])
    targets = [torch.tensor(target, device = device) for target in dataset.targets]

    data_pos = [torch.Tensor([site.coords.tolist() for site in struct.sites]
      ).to(device) for struct in starting_structures]
    data_cell = [torch.Tensor(struct.lattice.matrix.tolist()).to(device
      ) for struct in starting_structures]

    # Nuisance parameters of each model's simulation, one tensor per start
    nuisances = [getattr(dataset.simfuncs[m], 'get_nuisance',
      lambda device: None)(device) for m in range(len(models))]
    nuisance_params = [None if nu is None else [torch.zeros(nu.n_params,
      device = device, requires_grad = True) for _ in range(nstarts)]
      for nu in nuisances]

    if use_energy and auto_scale:
      ratio = auto_energy_scale(models, dataset, objective, energy_model,
        nuisances, targets, device)
      if ratio is None:
        print('WARNING: auto energy scale could not be computed from the '
          'dataset; the energy is not used', flush = True)
        use_energy = False
      else:
        energy_scale = energy_scale_mult * ratio
        print(f'Energy scale: {energy_scale:.4g} ({energy_scale_mult:g} x '
          f'{ratio:.4g})', flush = True)

    to_optimize = []
    if optimize_atoms:
      to_optimize += [{'params': p, 'lr': pos_lr} for p in data_pos]
    if optimize_lattice:
      to_optimize += [{'params': c, 'lr': cell_lr} for c in data_cell]
    for nu, params in zip(nuisances, nuisance_params):
      if nu is not None:
        to_optimize += [{'params': p, 'lr': nu.default_lr if (
          nuisance_lr is None) else nuisance_lr} for p in params]
    optimizer = getattr(torch.optim, optimizer)(to_optimize,
      **(optimizer_args))

    split = int(np.ceil(np.log2(nstarts)))
    orig_split = split

    for i in range(iters_per_start):
      predicted = False
      retries = alloc_retries(device)
      while not predicted:
        try:
          for k in range(2 ** (orig_split - split)):
            starti = k * (2 ** split)
            stopi = min((k + 1) * (2 ** split) - 1, nstarts - 1)

            optimizer.zero_grad()
            for j in range(nstarts):
              data_cell[j].requires_grad_(False)
              data_pos[j].requires_grad_(False)

            for j in range(stopi - starti + 1):
              if optimize_atoms:
                data_pos[starti + j].requires_grad_()
              if optimize_lattice:
                data_cell[starti + j].requires_grad_()

            batch_data = models[0].batch_pos_cell(
              data_pos[starti:(stopi+1)], data_cell[starti:(stopi+1)],
              starting_structures[0])

            # Get Predictions
            predictions = [models[m].predict(batch_data, prepared = True,
              mask = dataset.simfuncs[m].mask) for m in range(len(models))]

            # Fit of the nuisance parameters, initialized at the first
            # iteration from the predictions for the starting structures
            for m, nu in enumerate(nuisances):
              if nu is None:
                continue
              batch_params = nuisance_params[m][starti:(stopi + 1)]
              if i == 0:
                init = nu.initial_params(predictions[m], targets[m])
                with torch.no_grad():
                  for j, p in enumerate(batch_params):
                    p.copy_(init[j])
              predictions[m] = nu.apply(predictions[m], targets[m],
                torch.stack(batch_params))

            # Calculate Objectives
            objs, obj_total = objective.get(predictions, targets,
              device = device, N = stopi - starti + 1, M = len(models))

            # Calculate Constraints
            constraint_vals = torch.zeros(stopi - starti + 1, device = device)
            for constraint in constraints:
              constraint_vals += constraint.soft_constraint(batch_data, data_style = 'mt')

            # Calculate Energies
            energy_vals = energy_scale * energy_model.get(batch_data
              ) if use_energy else torch.zeros(stopi - starti + 1,
              device = device)

            for j in range(stopi - starti + 1):
              for m in range(len(models)):
                objs[m][j] += (constraint_vals[j] + energy_vals[j]
                  ) / len(models)
                objs[m][j] = objs[m][j].detach()
                if save_obj_values:
                  obj_values[m, i, starti + j] = objs[m][j].detach().cpu()
              obj_total += constraint_vals[j] + energy_vals[j]

            objs_to_compare = torch.sum(torch.nan_to_num(objs, nan = torch.inf),
              dim = 0)

            for j in range(stopi - starti + 1):
              if data_pos[starti + j].isnan().any() or (
                data_cell[starti + j].isnan().any()) or (
                objs_to_compare[j].isnan().any()):
                objs_to_compare[j] = torch.inf

            # Save Best Value of each start
            best.update(i, starti, objs_to_compare, constraint_vals,
              data_pos[starti:(stopi+1)], data_cell[starti:(stopi+1)])

            if i != iters_per_start - 1:
              obj_total.backward()
              optimizer.step()
              for nu, params in zip(nuisances, nuisance_params):
                if nu is not None:
                  for p in params[starti:(stopi + 1)]:
                    nu.project_(p)

            del predictions, objs, obj_total, energy_vals
          predicted = True
        except torch.cuda.OutOfMemoryError:
          split -= 1
          assert split >= 0, "Out of memory with only one structure"
        except RuntimeError as e:
          if "out of memory" in str(e) or "unknown error" in str(e):
            split -= 1
            assert split >= 0, "Out of memory with only one structure"
          else:
            raise e
      # The iteration succeeded, but only after the allocator freed its cache
      # and retried: smaller groups of starts from now on
      if alloc_retries(device) > retries and split > 0:
        split -= 1
        torch.cuda.empty_cache()
        print(f'TorchMT: the GPU allocator had to retry, so the starts are '
          f'now optimized in groups of {2 ** split}', flush = True)

    del targets, data_pos, data_cell, nuisance_params

    return best.select(starting_structures[0],
      list(dataset.structures) + list(avoid), N,
      min_distance = min_distance, hard_constraints = hard_constraints
      ), obj_values
