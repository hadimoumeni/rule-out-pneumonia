"""Temperature scaling, fitted on source/tune only."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    z = logits / temperature
    return float(-np.mean(labels * log_expit(z) + (1 - labels) * log_expit(-z)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """T > 0 minimising NLL of sigmoid(logit / T). Searched on log T for stability."""
    result = minimize_scalar(
        lambda log_t: nll(logits, labels, float(np.exp(log_t))),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    return float(np.exp(result.x))


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return np.asarray(expit(logits / temperature))
