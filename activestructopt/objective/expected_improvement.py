import math
import numpy as np
import torch
from activestructopt.objective.base import BaseObjective
from activestructopt.common.registry import registry

# Expected improvement of a function g of a vector-valued prediction h, by
# sampling h (EI-CF, their Eqs. 2-3 and Algorithm 1):
#   Astudillo & Frazier, "Bayesian Optimization of Composite Functions", ICML,
#   PMLR 97 (2019), arXiv:1906.01537
# Here h is the spectrum and g its (negative) mean squared error to the
# target. The same problem, with a closed form for independent errors of equal
# variance (used as a check of the sampling, see independent):
#   Uhrenholt & Jensen, "Efficient Bayesian Optimization for Target Vector
#   Estimation", AISTATS, PMLR 89 (2019)
# The improvement is smoothed and its logarithm used, so structures that are
# not expected to improve are still ranked, as in LogEI:
#   Ament, Daulton, Eriksson, Balandat & Bakshy, "Unexpected Improvements to
#   Expected Improvement for Bayesian Optimization", NeurIPS (2023),
#   arXiv:2310.20708

def draw_normals(ks, ds, R, seed, device = 'cpu'):
  """The random numbers of R samples for M models with ks[j] members and ds[j]
  points: for each model, standard normals Z, (R, k), and e, (R,), and
  chi-squared variables of d - 1 degrees of freedom, (R,). Z and e are from a
  scrambled Sobol sequence, independent between the models."""
  sobol = torch.quasirandom.SobolEngine(sum(ks) + len(ks), scramble = True,
    seed = seed)
  u = sobol.draw(R, dtype = torch.float64)
  normals = torch.special.ndtri(torch.clamp(u, 1e-9, 1 - 1e-9))
  # A NumPy generator, so the global RNGs are not advanced
  rng = np.random.default_rng(seed)
  draws, start = [], 0
  for k, d in zip(ks, ds):
    chi2 = torch.tensor(rng.chisquare(d - 1, R) if d > 1 else np.zeros(R))
    draws.append((normals[:, start:(start + k)].to(device),
      normals[:, start + k].to(device), chi2.to(device)))
    start += k + 1
  return draws

def sample_mse(members, target, draws, independent = 0.0):
  """Samples, (R, N), of the mean squared error to the target, (d,), of the
  spectra of N structures, given the calibrated predictions of the members of
  the ensemble, (k, N, d).

  The spectrum is h = μ + D^T Z + τ ε, with μ the mean of the members, the
  rows of D their deviations from it over sqrt(k), and Z and ε standard
  normal, so its covariance is that of the ensemble, including the
  correlations between the points (D^T is C_n in Eq. 3 of Astudillo &
  Frazier). With δ = μ - target,
    |δ + D^T Z|^2 = |δ|^2 + 2 Z.(D δ) + Z^T (D D^T) Z,
  so the spectra themselves are not needed. independent is the fraction of the
  variance that is moved from the ensemble's covariance to independent errors
  of variance τ^2 at each point. Only the component e of ε along the residual,
  and the squared norm of the rest, chi-squared with d - 1 degrees of freedom,
  matter."""
  Z, e, chi2 = draws
  members = members.to(torch.float64)
  k, _, d = members.shape
  mean = torch.mean(members, dim = 0)
  δ = mean - target.to(torch.float64)
  D = (members - mean) / math.sqrt(k)
  variance = torch.sum(D ** 2, dim = (0, 2)) / d # (N,)
  D = D * math.sqrt(1 - independent)
  Dδ = torch.einsum('ind,nd->ni', D, δ)
  DD = torch.einsum('ind,jnd->nij', D, D)
  sq = torch.sum(δ ** 2, dim = -1) + 2 * Z @ Dδ.T + torch.einsum(
    'ri,nij,rj->rn', Z, DD, Z)
  sq = torch.clamp(sq, min = 0.0)
  if independent > 0:
    τ = torch.sqrt(independent * variance)
    sq = (torch.sqrt(sq) + τ * e[:, None]) ** 2 + τ ** 2 * chi2[:, None]
  return sq / d

def log_expected_improvement(mse, best, smoothing = 0.01):
  """Log of the expected improvement relative to best, E[max(0, best - mse)] /
  best, over the samples mse, (R, N). max(0, x) is smoothed to t φ(x / t),
  with t = smoothing * best and φ the fat softplus of Ament et al. (Eq. 19),
  φ(x) = softplus(x) + 0.1 / (1 + x^2). Its tail makes the log fall only
  logarithmically with the distance from improving, so its range over very
  different structures stays moderate (e.g. next to an energy or a
  constraint), and never vanish. The smoothing adds at most (0.1 + ln 2)
  smoothing to the expected improvement (relative to best)."""
  t = smoothing * best
  x = (best - mse) / t
  improvement = torch.nn.functional.softplus(x) + 0.1 / (1 + x ** 2)
  return math.log(smoothing) + torch.log(torch.mean(improvement, dim = 0))

@registry.register_objective("ExpectedImprovement")
class ExpectedImprovement(BaseObjective):
  """-log of the expected improvement (relative to the lowest mismatch) of the
  mean squared error, over samples from the calibrated ensemble. There is no
  weight between exploration and exploitation to set.

  With several models, the errors are summed (with weights) in each sample,
  assuming the errors of different models are independent, and the improvement
  is that of the sum over the lowest (weighted) sum of the dataset. The value
  returned for each model is the total over the number of models.

  setup must be called with the dataset, which gives the lowest mismatch,
  before get. The samples are the same for every structure, so the noise of
  the sampling largely cancels when structures are compared, and change when
  the dataset grows. The mismatches of the simulations must be mean squared
  errors.

  For optimizers that only compare values (USPEX, RMC); gradients are not
  supported.

  The values are not in the units of a mismatch, so weights relative to it
  (e.g. a numeric energy_scale) have to be reconsidered.

  samples: number of samples (a power of 2, for the Sobol sequence).
  smoothing: see log_expected_improvement.
  independent: see sample_mse. 0 (the default) uses the covariance of the
  ensemble, and 1 the independent errors of Uhrenholt & Jensen."""
  supports_gradients = False
  needs_members = True

  def __init__(self, weights = None, samples = 4096, smoothing = 0.01,
    independent = 0.0, seed = 0, **kwargs) -> None:
    if not 0 <= independent <= 1:
      raise ValueError('independent must be between 0 and 1')
    if smoothing <= 0:
      raise ValueError('smoothing must be positive')
    self.weights = weights
    self.samples = samples
    self.smoothing = smoothing
    self.independent = independent
    self.seed = seed
    self.best = None
    self._draws = {}

  def setup(self, dataset, models = None, samples = ()):
    mismatches = np.array(dataset.mismatches, dtype = float) # (M, N)
    weights = np.ones(len(mismatches)) if self.weights is None else np.array(
      self.weights, dtype = float)
    totals = weights @ mismatches
    totals = totals[np.isfinite(totals)]
    if len(totals) == 0:
      raise ValueError(f'{type(self).__name__} needs a simulated structure '
        'with a finite mismatch')
    # Positive, as the improvement is relative to it
    self.best = max(float(np.min(totals)), 1e-300)
    self._step_seed = self.seed + mismatches.shape[1]
    self._draws = {}

  def log_acquisition(self, mse):
    """Log of the acquisition function, (N,), over the samples mse, (R, N),
    of the (weighted) sum of the mean squared errors."""
    return log_expected_improvement(mse, self.best, self.smoothing)

  def get(self, predictions: list[torch.Tensor], targets, device = 'cpu',
    N = 1, M = 1):
    if torch.is_grad_enabled() and any(p.requires_grad for p in predictions):
      raise ValueError(f'{type(self).__name__} does not support gradients; '
        'use it with an optimizer that does not need them (e.g. USPEX or RMC)')
    if self.best is None:
      raise ValueError(f'{type(self).__name__}.setup(dataset) must be called '
        'before get')
    if any(p.shape[0] < 4 for p in predictions):
      raise ValueError(f'{type(self).__name__} needs the predictions of the '
        'members of an ensemble (predict with return_members = True, e.g. '
        'MTEnsemble or UMAEnsemble)')

    with torch.no_grad():
      members = [p[2:] for p in predictions]
      ks = tuple(p.shape[0] for p in members)
      ds = tuple(p.shape[2] for p in members)
      key = (ks, ds, str(device))
      if key not in self._draws:
        self._draws[key] = draw_normals(ks, ds, self.samples,
          self._step_seed, device)
      mse = torch.zeros((self.samples, N), dtype = torch.float64,
        device = device)
      for j in range(M):
        weight = 1.0 if self.weights is None else self.weights[j]
        mse += weight * sample_mse(members[j], targets[j],
          self._draws[key][j], self.independent)
      total = -self.log_acquisition(mse)
      total = total.to(predictions[0].dtype)
      return (total / M).expand(M, N).clone(), torch.sum(total).reshape(1)
