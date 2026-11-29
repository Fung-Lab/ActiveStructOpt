from abc import ABC, abstractmethod
from pymatgen.core.structure import IStructure

class BaseConstraint(ABC):
  # Constraints that only implement hard_constraint (e.g. ones that run an
  # MD or relaxation). Optimizers leave these out of the differentiable
  # objective and apply them to the suggested structures instead.
  hard_only = False

  @abstractmethod
  def __init__(self, **kwargs):
    pass

  @abstractmethod
  def soft_constraint(self, data, **kwargs):
    pass

  @abstractmethod
  def hard_constraint(self, structure: IStructure, **kwargs):
    pass
