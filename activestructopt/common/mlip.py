"""A pretrained MLIP (e.g. UMA) shared by everything that uses it in a process
(e.g. the UMAEnergy energy model and the MLIPForces constraint), and helpers
for using it on the MatterTune ORB AtomGraphs batches of the 'mt' data style,
with gradients with respect to the positions and cell attached by hand, since
the ASE calculator is not differentiable through torch."""
from collections import OrderedDict
import numpy as np

# Shared MLIPs, keyed by (mlip, task_name, inference_settings, device)
_MLIPS = {}

def get_mlip(mlip = 'uma-s-1p2p1', task_name = 'omat',
  inference_settings = 'nitro', device = 'cuda'):
  """The MLIP with these settings, shared so the model is loaded and kept in
  GPU memory once per process. The model itself is only loaded when first
  used (see MLIP.calculator), so a process that builds the constraints and
  energy models but never evaluates them (e.g. the main process when the
  optimization runs in sbatch GPU jobs) never touches the GPU."""
  key = (mlip, task_name, inference_settings, device)
  if key not in _MLIPS:
    _MLIPS[key] = MLIP(*key)
  return _MLIPS[key]

class MLIP:
  """A pretrained MLIP with its ASE calculator, and a cache of its results so
  that users evaluating the same structure (e.g. an energy model and a
  constraint in the same optimizer iteration) only compute it once."""
  def __init__(self, mlip, task_name, inference_settings, device,
    cache_size = 4096):
    if not mlip.startswith('uma'):
      raise NotImplementedError(f'MLIP {mlip} not implemented')
    self.mlip = mlip
    self.task_name = task_name
    self.inference_settings = inference_settings
    self.device = device
    self._calculator = None
    self.cache = OrderedDict()
    self.cache_size = cache_size
    # Batched evaluation (see calculate_many): structures per MLIP call,
    # whether it is used, and whether it has been checked against calculate
    self.batch_size = 64
    self.batching = True
    self.batch_checked = False

  @property
  def calculator(self):
    """The ASE calculator, loading the model on first access."""
    if self._calculator is None:
      try:
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
      except ImportError as e:
        raise ImportError("Error loading fairchem.core") from e
      predictor = pretrained_mlip.get_predict_unit(self.mlip,
        device = self.device, inference_settings = self.inference_settings)
      self._calculator = FAIRChemCalculator(predictor,
        task_name = self.task_name)
    return self._calculator

  @staticmethod
  def _key(atoms):
    return (atoms.numbers.tobytes(), atoms.positions.tobytes(),
      atoms.cell.array.tobytes())

  def _store(self, key, results):
    self.cache[key] = results
    if len(self.cache) > self.cache_size:
      self.cache.popitem(last = False)

  def calculate(self, atoms):
    """A dict of the energy (eV), forces (eV/Å, (natoms, 3)) and stress
    (eV/Å^3, (3, 3)) of atoms, which is not modified."""
    key = self._key(atoms)
    if key in self.cache:
      self.cache.move_to_end(key)
      return self.cache[key]

    atoms = atoms.copy()
    atoms.calc = self.calculator
    results = {
      'energy': atoms.get_potential_energy(),
      'forces': atoms.get_forces(apply_constraint = False),
      'stress': atoms.get_stress(voigt = False, apply_constraint = False),
    }
    self._store(key, results)
    return results

  def calculate_many(self, atoms_list):
    """calculate for each of atoms_list, with the structures that are not
    cached evaluated together, batch_size structures per call of the MLIP,
    rather than one call each. The batch goes through the same conversion
    (the calculator's a2g) and predict unit as calculate. The first batch is
    checked against calculate for one of its structures, and if batching
    fails (e.g. a fairchem version without this interface) or disagrees,
    the structures are evaluated one at a time from then on."""
    keys = [self._key(atoms) for atoms in atoms_list]
    results = [None] * len(atoms_list)
    todo = {}  # key -> index of the first structure with it
    for i, key in enumerate(keys):
      if key in self.cache:
        self.cache.move_to_end(key)
        results[i] = self.cache[key]
      elif key not in todo:
        todo[key] = i

    pending = list(todo.values())
    while self.batching and pending:
      chunk = pending[:self.batch_size]
      try:
        batch_results = self._predict_batch([atoms_list[i] for i in chunk])
        if not self.batch_checked:
          self._check_batch(atoms_list[chunk[0]], batch_results[0])
      except Exception as e:
        if _is_oom(e) and self.batch_size > 1:
          self.batch_size //= 2
          _empty_cuda_cache()
          continue
        self.batching = False
        print(f'WARNING: batched MLIP evaluation failed or disagreed with '
          f'single evaluation ({type(e).__name__}: {e}); evaluating one '
          'structure at a time from now on', flush = True)
        break
      for i, r in zip(chunk, batch_results):
        self._store(keys[i], r)
      pending = pending[len(chunk):]

    for i, key in enumerate(keys):
      if results[i] is None:
        results[i] = self.cache[key] if key in self.cache else (
          self.calculate(atoms_list[i]))
    return results

  def _predict_batch(self, atoms_list):
    """The results of calculate for each of atoms_list, from one call of the
    predict unit on the batch of all of them."""
    from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch
    calc = self.calculator
    data = []
    for atoms in atoms_list:
      atoms = atoms.copy()
      # As FAIRChemCalculator.calculate, which sets defaults (e.g. charge and
      # spin) in atoms.info before the conversion
      calc.predictor.validate_atoms_data(atoms, calc.task_name)
      data.append(calc.a2g(atoms))
    pred = calc.predictor.predict(atomicdata_list_to_batch(data))
    n = len(atoms_list)
    energy = pred['energy'].detach().cpu().numpy().reshape(n)
    forces = np.split(pred['forces'].detach().cpu().numpy(),
      np.cumsum([len(atoms) for atoms in atoms_list])[:-1])
    stress = pred['stress'].detach().cpu().numpy().reshape(n, 3, 3).astype(
      np.float64)
    # The calculator symmetrizes the stress in its conversion to Voigt form
    stress = (stress + stress.transpose(0, 2, 1)) / 2
    return [{'energy': float(energy[i]), 'forces': forces[i],
      'stress': stress[i]} for i in range(n)]

  def _check_batch(self, atoms, batched, energy_tol = 1e-3, force_tol = 1e-2):
    """Raises a ValueError if the batched results of atoms differ from those
    of calculate by more than energy_tol (eV/atom) or force_tol (eV/Å)."""
    single = self.calculate(atoms)
    dE = abs(batched['energy'] - single['energy']) / len(atoms)
    dF = float(np.max(np.abs(batched['forces'] - single['forces'])))
    if not (dE <= energy_tol and dF <= force_tol):
      raise ValueError(f'batched and single results differ by {dE:.3g} '
        f'eV/atom in energy and {dF:.3g} eV/Å in force')
    self.batch_checked = True
    print(f'Batched MLIP evaluation agrees with single evaluation (energy '
      f'{dE:.2g} eV/atom, force {dF:.2g} eV/Å)', flush = True)

def _is_oom(e):
  return 'out of memory' in str(e).lower() or type(e).__name__ == (
    'OutOfMemoryError')

def _empty_cuda_cache():
  try:
    import torch
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
  except ImportError:
    pass

def mt_systems(data):
  """Splits a MatterTune ORB AtomGraphs batch into (positions, atomic numbers,
  cell) tensors for each structure. The positions are already wrapped into
  the cell, keeping their gradient with respect to the positions and cell."""
  import torch
  n_node = data.n_node.detach().cpu().tolist()
  positions = torch.split(data.node_features['positions'], n_node)
  numbers = torch.split(data.atomic_numbers, n_node)
  cells = data.system_features['cell']
  return list(zip(positions, numbers, cells))

def to_atoms(pos, numbers, cell):
  """ASE Atoms (float64) for one structure."""
  from ase import Atoms
  return Atoms(numbers = numbers.detach().cpu().numpy(),
    positions = pos.detach().cpu().numpy().astype(np.float64),
    cell = cell.detach().cpu().numpy().astype(np.float64), pbc = True)

def cell_gradient(atoms, results):
  """dE/dh (eV/Å) at fixed Cartesian positions, with the lattice vectors as
  the rows of h and x = f h, from the MLIP results for atoms. The stress
  gives the derivative at fixed fractional coordinates f, V h^-T σ, so
  dE/dh = V h^-T σ + f^T F."""
  inv_cell = np.linalg.inv(atoms.cell.array)
  frac = atoms.positions @ inv_cell
  return atoms.get_volume() * inv_cell.T @ results['stress'] + (
    frac.T @ results['forces'])

def attach_gradient(value, pos, cell, grad_pos, grad_cell = None):
  """A tensor equal to value whose gradient with respect to pos (and cell,
  if grad_cell is given) is grad_pos (and grad_cell)."""
  import torch
  out = torch.tensor(value, dtype = pos.dtype, device = pos.device)
  out = out + torch.sum(torch.tensor(grad_pos, dtype = pos.dtype,
    device = pos.device) * (pos - pos.detach()))
  if grad_cell is not None:
    out = out + torch.sum(torch.tensor(grad_cell, dtype = cell.dtype,
      device = cell.device) * (cell - cell.detach()))
  return out
