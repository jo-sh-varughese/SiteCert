import numpy as np
import pytest


def sample_labels(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw y_i ~ Categorical(probs_i), so that ``probs`` is perfectly calibrated."""
    return np.minimum((rng.random((len(probs), 1)) > np.cumsum(probs, 1)).sum(1),
                      probs.shape[1] - 1)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def calibrated_logits(rng):
    """Logits z with labels drawn from softmax(z / 2): the true temperature is 2."""
    z = rng.normal(scale=3.0, size=(6000, 4))
    p = np.exp(z / 2.0)
    p /= p.sum(1, keepdims=True)
    return z, sample_labels(p, rng)
