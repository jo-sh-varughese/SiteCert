import numpy as np
import pytest

from sitecert.data.stress import (PREVALENCE, StressSpec, apply, blur, hed_perturb, jpeg,
                                  resample_to_prior, single_factor_grid)


@pytest.fixture
def tiles():
    rng = np.random.default_rng(0)
    t = np.full((3, 64, 64, 3), 240, np.uint8)
    t[:, 16:48, 16:48] = rng.integers(60, 200, (3, 32, 32, 3)).astype(np.uint8)
    t[..., 1] //= 2
    return t


def test_identity_at_zero_severity(tiles):
    assert np.array_equal(apply(tiles, StressSpec(), seed=0), tiles)


def test_severity_is_monotone_and_reproducible(tiles):
    rng = lambda: np.random.default_rng(3)  # noqa: E731
    d = [np.abs(hed_perturb(tiles, s, rng()).astype(int) - tiles).mean() for s in (0.05, 0.2)]
    assert 0 < d[0] < d[1]
    assert np.array_equal(apply(tiles, StressSpec("strong"), 7), apply(tiles, StressSpec("strong"), 7))
    sharp = lambda x: np.abs(np.diff(x.astype(int), axis=1)).mean()  # noqa: E731
    assert sharp(blur(tiles, 3.0)) < sharp(blur(tiles, 1.0)) < sharp(tiles)
    assert np.abs(jpeg(tiles, 20).astype(int) - tiles).mean() > np.abs(jpeg(tiles, 80).astype(int) - tiles).mean()


def test_grid_and_prevalence_resampling():
    assert len(single_factor_grid()) == 10
    y = np.repeat(np.arange(4), [400, 300, 200, 100])
    for prior in PREVALENCE.values():
        idx = resample_to_prior(y, prior, 500, np.random.default_rng(0))
        got = np.bincount(y[idx], minlength=4) / 500
        assert np.allclose(got, prior, atol=0.01)
    with pytest.raises(ValueError):
        resample_to_prior(np.zeros(10, int), (0.5, 0.5, 0, 0), 10, np.random.default_rng(0))
