import torch
from activestructopt.objective.expected_improvement import ExpectedImprovement
from activestructopt.common.registry import registry

def log_probability_of_improvement(mse, best, smoothing = 0.01):
  """Log of the probability of improvement, P(mse < best), over the samples
  mse, (R, N). The step function of x = (best - mse) / t, with t = smoothing *
  best, is smoothed to the derivative of the fat softplus used in
  log_expected_improvement,
    φ'(x) = sigmoid(x) - 0.2 x / (1 + x^2)^2,
  so this is the derivative of that smoothed expected improvement with respect
  to best (at fixed t), as the probability of improvement is of the expected
  improvement. φ' increases from 0 to 1, with φ'(0) = 1/2, and its tail,
  0.2 / |x|^3, keeps structures that are not expected to improve ranked, with
  a log that falls only logarithmically with the distance from improving."""
  x = (best - mse) / (smoothing * best)
  improves = torch.sigmoid(x) - 0.2 * x / (1 + x ** 2) ** 2
  return torch.log(torch.mean(improves, dim = 0))

@registry.register_objective("ProbabilityOfImprovement")
class ProbabilityOfImprovement(ExpectedImprovement):
  """-log of the probability that the mean squared error is lower than the
  lowest mismatch, over samples from the calibrated ensemble.

  The samples, the treatment of several models, the parameters and the
  requirements (setup, an ensemble, an optimizer without gradients) are those
  of ExpectedImprovement. Only whether a sample improves counts, not by how
  much, so this favors small but likely improvements, and exploits more than
  ExpectedImprovement.

  smoothing: see log_probability_of_improvement. Improvements or shortfalls
  small relative to smoothing * (lowest mismatch) count as about half."""

  def log_acquisition(self, mse):
    return log_probability_of_improvement(mse, self.best, self.smoothing)
