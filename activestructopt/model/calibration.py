from activestructopt.model.base import BaseModel
from activestructopt.optimizer.base import rms_distance
from abc import abstractmethod
import numpy as np
import torch

# Calibration of the spread of a k-fold ensemble without a test set.
#
# The deviations of the members from their mean are multiplied by a scalar a,
# so that the squared error of the mean prediction is on average the variance
# of the scaled ensemble. a is found from
#   1. a prior, from the held-out errors of the folds (see
#      CalibratedEnsemble.calibrate), and
#   2. the errors of the predictions made for the previous suggestions, each
#      made before the structure was simulated and trained on, so they are out
#      of sample, and where the optimizer searches.
#
# Recalibrating online, on the data the optimization itself collects:
#   Deshpande, Marx & Kuleshov, "Online Calibrated and Conformal Prediction
#   Improves Bayesian Optimization", AISTATS, PMLR 238 (2024)
# (their algorithm calibrates quantiles; here only a scale is fit).
# Using the held-out residuals of the folds in place of a test set:
#   Barber, Candès, Ramdas & Tibshirani, "Predictive inference with the
#   jackknife+", Ann. Stat. 49, 486 (2021)
# (the CV+ method; its coverage guarantee does not carry over to this scale).

def calibration_space(simfunc, spectra):
  """The spectra (numpy, (..., outdim)) where the objective compares them, so
  the calibration weighs their points as the objective does: k-weighted on
  the fit window (at ΔE0 = 0) for a simulation whose nuisance can resample raw
  spectra (see EXAFSNuisance), otherwise unchanged."""
  spectra = np.asarray(spectra, dtype = np.float64)
  nuisance = getattr(simfunc, 'get_nuisance', lambda device: None)('cpu')
  if nuisance is None or not hasattr(nuisance, 'resample'):
    return spectra
  return nuisance.resample(torch.tensor(spectra), torch.zeros(
    spectra.shape[:-1], dtype = torch.float64)).numpy()

def average_spectrum(y, mask, norm = None):
  """The average of the simulated spectra y, (natoms, outdim), over the atoms
  in mask, scaled to norm if given (for models that only predict the shape of
  the spectrum, see UMAEnsemble.train)."""
  average = np.mean(np.array(y)[np.array(mask, dtype = bool)], axis = 0)
  return average if norm is None else average * (norm / np.linalg.norm(
    average))

def ensemble_variance(members):
  """Variance of the members, (k, ..., npoints), about their mean, averaged
  over the points."""
  return np.mean(np.var(members, axis = 0), axis = -1)

def update_scale(prior, ratios, n_prior):
  """The scale a, where a^2 is the average of the ratios of squared error to
  ensemble variance and of prior^2, the latter with the weight of n_prior
  ratios. This is the posterior scale of a^2 for Gaussian errors of variance
  a^2 times the ensemble variance, with a scaled inverse chi-squared prior and
  each structure counted as one observation, as the errors of the points of a
  spectrum are correlated."""
  return float(np.sqrt((n_prior * prior ** 2 + np.sum(ratios)) / (
    n_prior + len(ratios))))

class CalibratedEnsemble(BaseModel):
  """A k-fold ensemble whose spread is calibrated. Subclasses set k, scalar
  (1 until calibrated) and sim_index, and norm if they only predict the shape
  of the spectra (see average_spectrum), and call initial_calibration at the
  end of train."""
  # What the last calibrate found, in JSON types: scale, prior,
  # n_predictions, the number of previous predictions it used, and
  # heldout_error, the mean squared held-out error of the initial samples
  # (None with a test set)
  calibration = None

  @abstractmethod
  def batch_structures(self, structures):
    """The prepared batch of a list of structures."""
    pass

  @abstractmethod
  def predict_members(self, structure, mask):
    """The uncalibrated predictions of the members for a prepared batch, (k,
    nstructures, outdim), averaged over the atoms in mask."""
    pass

  def predict(self, structure, prepared = False, mask = None,
    return_members = False, **kwargs):
    if not prepared:
      raise NotImplementedError
    return self.scaled_prediction(self.predict_members(structure, mask),
      return_members)

  def scaled_prediction(self, members, return_members = False):
    """The mean and calibrated standard deviation of the members, (2,
    nstructures, outdim), followed, if return_members, by the members with
    their deviations from the mean scaled by the calibration, (2 + k,
    nstructures, outdim)."""
    mean = torch.mean(members, dim = 0)
    # last term to remove Bessel correction and match numpy behavior
    # https://github.com/pytorch/pytorch/issues/1082
    std = self.scalar * torch.std(members, dim = 0) * np.sqrt(
      (self.k - 1) / self.k)
    prediction = torch.stack((mean, std))
    if return_members:
      prediction = torch.cat((prediction, mean + self.scalar * (
        members - mean)))
    return prediction

  def predict_structures(self, structures, mask, batch_size = 32):
    """Uncalibrated predictions of the members for the structures, as a numpy
    array (k, nstructures, outdim)."""
    members = []
    with torch.no_grad():
      for start in range(0, len(structures), batch_size):
        batch = self.batch_structures(structures[start:(start + batch_size)])
        members.append(self.predict_members(batch, mask).cpu().numpy())
    return np.concatenate(members, axis = 1).astype(np.float64)

  def initial_calibration(self, dataset):
    """Called at the end of training. Returns the mean absolute error on the
    test set, if the dataset has one, which then also sets the scale, or
    otherwise of the prediction of each structure by the member whose
    validation fold it is in. The scale is then 1 until calibrate is
    called."""
    self._heldout_error = None
    if len(dataset.test_indices) > 0:
      mae, _, _ = self.set_scalar_calibration(dataset)
      self.scalar = abs(float(self.scalar))
      self._prior_scale = self.scalar
      return mae

    self.scalar = 1.0
    self._prior_scale = None
    simfunc = dataset.simfuncs[self.sim_index]
    norm = getattr(self, 'norm', None)
    fold_of = {j: i for i, fold in enumerate(dataset.kfolds) for j in fold}
    indices = sorted(fold_of)
    members = self.predict_structures([dataset.structures[j]
      for j in indices], simfunc.mask)
    heldout = np.stack([members[fold_of[j], n] for n, j in enumerate(
      indices)])
    targets = np.stack([average_spectrum(dataset.ys[self.sim_index][j],
      simfunc.mask, norm) for j in indices])

    # Only the initial samples (the first structure is the starting one, and
    # those after start_N are suggestions) follow the sampler's distribution
    sampled = np.array([0 < j < dataset.start_N for j in indices])
    if sampled.any():
      self._heldout_error = float(np.mean((calibration_space(simfunc,
        heldout[sampled]) - calibration_space(simfunc, targets[sampled])
        ) ** 2))
    return float(np.mean(np.abs(heldout - targets)))

  def set_scalar_calibration(self, dataset):
    try:
      from scipy.stats import norm
      from scipy.optimize import minimize
    except ImportError as e:
      raise ImportError('Error loading scipy') from e
    self.scalar = 1.0

    test_data = self.batch_structures(
      [dataset.structures[i] for i in dataset.test_indices])
    test_targets = [dataset.ys[self.sim_index][i] for i in dataset.test_indices]

    with torch.inference_mode():
      test_res = self.predict(test_data, prepared = True,
        mask = dataset.simfuncs[self.sim_index].mask)
    aes = []
    zscores = []
    for i in range(len(test_targets)):
      target = np.mean(test_targets[i][np.array(
        dataset.simfuncs[self.sim_index].mask)], axis = 0)
      for j in range(len(target)):
        zscores.append((
          test_res[0][i][j].item() - target[j]) / test_res[1][i][j].item())
        aes.append(np.abs(test_res[0][i][j].item() - target[j]))
    zscores = np.sort(zscores)
    normdist = norm()
    f = lambda x: np.trapezoid(np.abs(np.cumsum(np.ones(len(zscores))) / len(
      zscores) - normdist.cdf(zscores / x[0])), normdist.cdf(zscores / x[0]))
    self.scalar = minimize(f, [1.0]).x[0]
    return np.mean(aes), normdist.cdf(np.sort(zscores) /
      self.scalar), np.cumsum(np.ones(len(zscores))) / len(zscores)

  def calibrate(self, dataset, samples = (), n_prior = 5):
    """Sets the scale from the prior and the predictions made for the previous
    suggestions (dataset.predictions), and returns it.

    The prior, with the weight of n_prior suggestions, is the test set
    calibration if there is a test set, and otherwise the square root of the
    mean squared held-out error of the initial samples over the mean ensemble
    variance on samples: structures from the same sampler that are not in the
    dataset (see fresh_samples), which need no simulation. The variance is not
    taken on the held-out structures themselves, since the other k - 1
    members were trained on them. The error is that of single members, which
    is, if anything, larger than that of their mean."""
    simfunc = dataset.simfuncs[self.sim_index]
    prior = self._prior_scale
    if prior is None:
      prior = 1.0
      variance = 0.0
      if self._heldout_error is not None and len(samples) > 0:
        variance = float(np.mean(ensemble_variance(calibration_space(simfunc,
          self.predict_structures(samples, simfunc.mask)))))
      if variance > 0 and np.isfinite(self._heldout_error / variance):
        prior = float(np.sqrt(self._heldout_error / variance))
      else:
        print('WARNING: no prior for the uncertainty calibration could be '
          'computed; using 1', flush = True)

    ratios = []
    for record in getattr(dataset, 'predictions', []):
      members = record['members'][self.sim_index]
      if members is None:
        continue
      members = calibration_space(simfunc, members)
      target = calibration_space(simfunc, average_spectrum(
        dataset.ys[self.sim_index][record['index']], simfunc.mask,
        record['norms'][self.sim_index]))
      variance = ensemble_variance(members)
      ratio = np.mean((np.mean(members, axis = 0) - target) ** 2
        ) / variance if variance > 0 else np.nan
      if np.isfinite(ratio):
        ratios.append(ratio)

    self.scalar = update_scale(prior, ratios, n_prior)
    self.calibration = {'scale': self.scalar, 'prior': float(prior),
      'n_predictions': len(ratios), 'heldout_error': self._heldout_error}
    print(f'Uncertainty calibration of model {self.sim_index}: scale '
      f'{self.scalar:.4g} (prior {prior:.4g}, {len(ratios)} previous '
      'predictions)', flush = True)
    return self.scalar

def fresh_samples(sampler, dataset, n, tol = 1e-3):
  """Up to n structures from the sampler that are not in the dataset (within
  an RMS distance of tol Å). A sampler may repeat the dataset's structures,
  e.g. FromFile without shuffle starts from the same ones in every job; the
  ensemble was trained on them, so its spread on them is too small."""
  samples = []
  for _ in range(n + len(dataset.structures)):
    if len(samples) >= n:
      break
    sample = sampler.sample()
    if all(rms_distance(sample, s) > tol for s in dataset.structures):
      samples.append(sample)
  return samples

def predict_suggestions(models, dataset, structures):
  """The uncalibrated predictions of every model for each suggested structure,
  to be saved with it (see KFoldsDataset.record_prediction) and compared to
  its simulation: a list of dicts of JSON types, with the members' spectra
  (k, outdim) and the norm they were scaled to, for each model (None for a
  model that is not a calibrated ensemble)."""
  if len(structures) == 0:
    return []
  members = [model.predict_structures(structures, dataset.simfuncs[m].mask
    ) if isinstance(model, CalibratedEnsemble) else None
    for m, model in enumerate(models)]
  return [{'members': [None if p is None else p[:, i].tolist()
      for p in members],
    'norms': [getattr(model, 'norm', None) for model in models]}
    for i in range(len(structures))]
