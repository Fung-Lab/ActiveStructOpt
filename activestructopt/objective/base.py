from abc import ABC, abstractmethod
import torch

class BaseObjective(ABC):
  # Whether the total returned by get can be differentiated with respect to
  # the predictions, as gradient based optimizers need
  supports_gradients = True
  # Whether get needs the predictions of the members of the ensemble, after
  # their mean and standard deviation (predict with return_members = True)
  needs_members = False
  # Whether setup needs samples
  needs_samples = False

  @abstractmethod
  def __init__(self, **kwargs) -> None:
    pass

  def setup(self, dataset, models = None, samples = ()):
    """Called before each optimization, for objectives that depend on the
    dataset (e.g. on its lowest mismatch), the trained and calibrated models,
    or their predictions for samples, structures from the sampler that are not
    in the dataset (only sure to be given if needs_samples)."""
    pass

  def scales(self):
    """The parameters set by setup, in JSON types, for the logs, or None."""
    return None

  @abstractmethod
  def get(self, prediction: list[torch.Tensor], target, device = 'cpu', N = 1):
    pass
