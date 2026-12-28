from abc import ABC, abstractmethod
import torch

class BaseObjective(ABC):
  # Whether the total returned by get can be differentiated with respect to
  # the predictions, as gradient based optimizers need
  supports_gradients = True
  # Whether get needs the predictions of the members of the ensemble, after
  # their mean and standard deviation (predict with return_members = True)
  needs_members = False

  @abstractmethod
  def __init__(self, **kwargs) -> None:
    pass

  def setup(self, dataset):
    """Called with the dataset before each optimization, for objectives that
    depend on it (e.g. on its lowest mismatch)."""
    pass

  @abstractmethod
  def get(self, prediction: list[torch.Tensor], target, device = 'cpu', N = 1):
    pass
