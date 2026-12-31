from abc import ABC, abstractmethod

class BaseEnergy(ABC):
  # For the last call of relax_many (or relax, a list of one), a dict for each
  # structure of the FIRE steps taken and the largest force at the end (eV/Å,
  # including the cell degrees of freedom if relaxed), None if it failed
  last_relaxations = None

  @abstractmethod
  def __init__(self, **kwargs):
    pass

  @abstractmethod
  def get(self, data):
    """Returns a tensor of the energy (eV) of each structure in the batch
    data (the MatterTune ORB AtomGraphs used by the 'mt' data style),
    differentiable with respect to the positions and cell."""
    pass

  @property
  def calculator(self):
    """An ASE calculator of the same energy, used by relax."""
    raise NotImplementedError(f'{type(self).__name__} has no ASE calculator')

  def relax(self, structure, fmax = 0.05, steps = 500, relax_cell = True):
    """Relaxes the pymatgen structure with FIRE on the ASE calculator (and
    its cell, with a FrechetCellFilter, if relax_cell) until the largest
    force is below fmax (eV/Å) or for at most steps steps. Returns the
    relaxed Cartesian positions (natoms, 3) and cell (3, 3) as numpy arrays,
    in the order of the structure's sites, its energy (eV) and whether it
    converged."""
    try:
      from ase.optimize import FIRE
      from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:
      raise ImportError('Error loading ase') from e
    atoms = AseAtomsAdaptor().get_atoms(structure)
    atoms.calc = self.calculator
    to_relax = atoms
    if relax_cell:
      try:
        from ase.filters import FrechetCellFilter as CellFilter
      except ImportError:
        from ase.constraints import ExpCellFilter as CellFilter
      to_relax = CellFilter(atoms)
    self.last_relaxations = [None]
    opt = FIRE(to_relax, logfile = None)
    converged = opt.run(fmax = fmax, steps = steps)
    # The forces of the last step, which the calculator still has
    self.last_relaxations = [{'steps': int(opt.nsteps), 'max_force': float(
      (to_relax.get_forces() ** 2).sum(axis = 1).max() ** 0.5)}]
    return (atoms.get_positions(), atoms.cell.array.copy(),
      float(atoms.get_potential_energy()), bool(converged))

  def calculate_many(self, atoms_list):
    """The energy (eV), forces (eV/Å, (natoms, 3)) and stress (eV/Å^3,
    (3, 3)) of each of atoms_list, as dicts, which relax_many evaluates
    together. None (the default) if the energy model has no batched
    evaluation, and relax_many then relaxes one structure at a time."""
    return None

  def relax_many(self, structures, fmax = 0.05, steps = 500,
    relax_cell = True):
    """relax for each of structures, with the same FIRE dynamics (and
    FrechetCellFilter, if relax_cell) for each structure, but with the
    energy and forces of all the structures still relaxing evaluated
    together at each step (see calculate_many), rather than one structure
    at a time. A structure stops when its largest force (including the cell
    degrees of freedom) is below fmax, as in FIRE.run, or after steps steps.
    Returns, for each structure, the tuple of relax, or None if its
    relaxation failed."""
    try:
      from ase.optimize import FIRE
      from ase.calculators.singlepoint import SinglePointCalculator
      from ase.stress import full_3x3_to_voigt_6_stress
      from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:
      raise ImportError('Error loading ase') from e
    import numpy as np

    adaptor = AseAtomsAdaptor()
    atoms = [adaptor.get_atoms(s) for s in structures]
    info = [None] * len(atoms)
    self.last_relaxations = info
    if len(atoms) == 0:
      return []
    probe = self.calculate_many(atoms[:1])
    if probe is None:
      out = []
      for i, s in enumerate(structures):
        try:
          out.append(self.relax(s, fmax = fmax, steps = steps,
            relax_cell = relax_cell))
          info[i] = self.last_relaxations[0]
        except Exception as e:
          print(f'Relaxation failed: {e}', flush = True)
          out.append(None)
      self.last_relaxations = info
      return out

    if relax_cell:
      try:
        from ase.filters import FrechetCellFilter as CellFilter
      except ImportError:
        from ase.constraints import ExpCellFilter as CellFilter
      to_relax = [CellFilter(a) for a in atoms]
    else:
      to_relax = atoms
    opts = [FIRE(r, logfile = None) for r in to_relax]
    energies = [np.nan] * len(atoms)
    converged = [False] * len(atoms)
    failed = [False] * len(atoms)
    active = list(range(len(atoms)))
    for step in range(steps + 1):
      try:
        results = self.calculate_many([atoms[i] for i in active])
      except Exception as e:
        print(f'Batched relaxation failed ({type(e).__name__}: {e}); '
          'relaxing one structure at a time', flush = True)
        out = []
        for i, s in enumerate(structures):
          if i in active:
            try:
              info[i] = None
              out.append(self.relax(s, fmax = fmax, steps = steps,
                relax_cell = relax_cell))
              info[i] = self.last_relaxations[0]
            except Exception as e2:
              print(f'Relaxation failed: {e2}', flush = True)
              out.append(None)
          else:
            out.append(None if failed[i] else (atoms[i].get_positions(),
              atoms[i].cell.array.copy(), energies[i], converged[i]))
        self.last_relaxations = info
        return out
      still = []
      for i, r in zip(active, results):
        a = atoms[i]
        a.calc = SinglePointCalculator(a, energy = float(r['energy']),
          forces = np.asarray(r['forces'], dtype = float),
          stress = full_3x3_to_voigt_6_stress(np.asarray(r['stress'],
          dtype = float)))
        energies[i] = float(r['energy'])
        f = to_relax[i].get_forces()
        if not np.all(np.isfinite(f)):
          failed[i] = True
          info[i] = None
          continue
        max_force = np.sqrt(np.max(np.sum(f ** 2, axis = 1)))
        info[i] = {'steps': step, 'max_force': float(max_force)}
        if max_force < fmax:
          converged[i] = True
          continue
        if step < steps:
          try:
            opts[i].step()
          except Exception as e:
            print(f'Relaxation failed: {e}', flush = True)
            failed[i] = True
            info[i] = None
            continue
          still.append(i)
      active = still
      if len(active) == 0:
        break
    return [None if failed[i] else (atoms[i].get_positions(),
      atoms[i].cell.array.copy(), energies[i], converged[i])
      for i in range(len(atoms))]
