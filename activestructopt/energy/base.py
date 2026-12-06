from abc import ABC, abstractmethod

class BaseEnergy(ABC):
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
    converged = FIRE(to_relax, logfile = None).run(fmax = fmax, steps = steps)
    return (atoms.get_positions(), atoms.cell.array.copy(),
      float(atoms.get_potential_energy()), bool(converged))
