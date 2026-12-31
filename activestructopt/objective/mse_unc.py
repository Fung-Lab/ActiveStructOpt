import numpy as np
import torch
from activestructopt.objective.base import BaseObjective
from activestructopt.common.registry import registry

def pool_predictions(model, simfunc, target, structures):
  """The mean squared error to the target and the mean calibrated standard
  deviation predicted by a CalibratedEnsemble for each structure (two numpy
  arrays, (N,)), after the nuisance fit, if the simulation has one, as in the
  optimizers. The fit can scale the spectra, and so their uncertainty."""
  with torch.no_grad():
    prediction = model.scaled_prediction(torch.tensor(
      model.predict_structures(structures, simfunc.mask)))
    target = torch.as_tensor(np.array(target), dtype = prediction.dtype)
    nuisance = getattr(simfunc, 'get_nuisance', lambda device: None)('cpu')
    if nuisance is not None:
      prediction = nuisance.apply(prediction, target,
        nuisance.initial_params(prediction, target))
    mse = torch.mean((target - prediction[0]) ** 2, dim = -1)
    unc = torch.mean(torch.abs(prediction[1]), dim = -1)
  return mse.numpy(), unc.numpy()

@registry.register_objective("MSEUncertainty")
class MSEUncertainty(BaseObjective):
  """Mean squared error minus a bonus for the uncertainty, λ tanh(u / s), with
  u the mean standard deviation of the prediction over its points. λ, in the
  units of the mean squared error, is the largest bonus, and s, in the units
  of the spectrum, the uncertainty at which it saturates.

  Either can be 'auto', to be set from the data for each model by setup, once
  per step, and fixed during the optimization:
    λ = κ times the lowest mismatch. The bonus then shrinks as the fit
      improves. With several models, the mismatches are those of the structure
      with the lowest (weighted) sum, so the largest total bonus is κ times
      that sum. The mismatches must be mean squared errors.
    s = the median of u over structures from the sampler that are not in the
      dataset, so a structure of typical uncertainty gets tanh(1) = 76% of the
      largest bonus. Needs a calibrated ensemble (e.g. MTEnsemble or
      UMAEnsemble).
  κ is only used if λ is 'auto'."""

  def __init__(self, λ = 0.0005, weights = None, s = 1.0, κ = 0.5,
    **kwargs) -> None:
    for name, value in (('λ', λ), ('s', s)):
      if isinstance(value, str) and value != 'auto':
        raise ValueError(f"{name} must be a number or 'auto', not {value!r}")
    if s != 'auto' and not s > 0:
      raise ValueError('s must be positive')
    if not κ >= 0:
      raise ValueError('κ must not be negative')
    self.λ = λ
    self.s = s
    self.κ = κ
    self.weights = weights
    self.needs_samples = s == 'auto'
    # The values used for each model, once known
    self._λs = None
    self._ss = None

  def setup(self, dataset, models = None, samples = ()):
    M = len(dataset.mismatches)
    self._λs = self._auto_λ(dataset) if self.λ == 'auto' else [self.λ] * M
    if self.s != 'auto':
      self._ss = [self.s] * M
    else:
      self._ss = self._auto_s(dataset, models, samples)
    if 'auto' in (self.λ, self.s):
      for j in range(M):
        print(f'MSEUncertainty scales of model {j}: λ = {self._λs[j]:.4g}, '
          f's = {self._ss[j]:.4g}', flush = True)

  def _auto_λ(self, dataset):
    mismatches = np.array(dataset.mismatches, dtype = float) # (M, N)
    weights = np.ones(len(mismatches)) if self.weights is None else np.array(
      self.weights, dtype = float)
    totals = weights @ mismatches
    if not np.isfinite(totals).any():
      raise ValueError("MSEUncertainty with λ = 'auto' needs a simulated "
        'structure with a finite mismatch')
    best = np.argmin(np.where(np.isfinite(totals), totals, np.inf))
    return [self.κ * float(m) for m in mismatches[:, best]]

  def _auto_s(self, dataset, models, samples):
    if models is None or any(not hasattr(model, 'predict_structures')
      for model in models):
      raise ValueError("MSEUncertainty with s = 'auto' needs the models, "
        'which must be calibrated ensembles (e.g. MTEnsemble or '
        'UMAEnsemble)')
    structures = list(samples)
    if len(structures) == 0:
      print("WARNING: no new samples to set MSEUncertainty's s from; using "
        'the dataset, where the uncertainty is lower', flush = True)
      structures = dataset.structures
    ss = []
    for j, model in enumerate(models):
      mse, unc = pool_predictions(model, dataset.simfuncs[j],
        dataset.targets[j], structures)
      keep = np.isfinite(mse) & np.isfinite(unc)
      s = float(np.median(unc[keep])) if keep.any() else 0.0
      if not s > 0:
        print(f'WARNING: no uncertainty to set s of model {j} from; using 1',
          flush = True)
        s = 1.0
      else:
        ratio = np.median(self._λs[j] * np.tanh(unc[keep] / s)) / np.median(
          mse[keep])
        print(f'MSEUncertainty of model {j}: the median bonus is {ratio:.2g} '
          f'of the median predicted MSE of {int(keep.sum())} structures',
          flush = True)
      ss.append(s)
    return ss

  def scales(self):
    """The λ and s used for each model, in JSON types, for the logs."""
    return None if self._λs is None else {
      'λ': [float(λ) for λ in self._λs], 's': [float(s) for s in self._ss]}

  def get(self, predictions: list[torch.Tensor], targets, device = 'cpu', N = 1, M = 1):
    λs, ss = self._λs, self._ss
    if λs is None:
      if 'auto' in (self.λ, self.s):
        raise ValueError("MSEUncertainty.setup must be called before get if "
          "λ or s is 'auto'")
      λs, ss = [self.λ] * M, [self.s] * M

    if self.weights is None:
      weights = torch.ones(M, device = device)
    else:
      weights = torch.tensor(self.weights, device = device)
    
    mses = torch.zeros((M, N), device = device)
    mse_total = torch.tensor([0.0], device = device)
    for i in range(N):
      for j in range(M):
        mean_unc = torch.mean(torch.abs(predictions[j][1][i]))
        unc_term = torch.tanh(mean_unc / ss[j])
        mse =  weights[j] * (torch.mean(torch.pow(targets[j] - predictions[j][0][i], 2)) - λs[j] * unc_term)
        mse_total = mse_total + mse
        mses[j][i] = mse.detach()
        del mse
    return mses, mse_total
