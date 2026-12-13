import numpy as np
import pytest

from seisdsp.sampling import sinc_reconstruct


def test_reconstruction_at_samples():
    samples = np.array([1.0, -2.0, 0.5, 3.0])
    t0, dt = -0.5, 0.125
    t = t0 + dt * np.arange(samples.size)
    original = samples.copy()
    np.testing.assert_allclose(sinc_reconstruct(t, samples, dt, t0), samples, atol=1e-12)
    np.testing.assert_array_equal(samples, original)


def test_shifted_sinc_between_samples():
    t = np.linspace(-1, 1, 501)
    dt = 0.25
    samples = [0.0, 2.0, 0.0]
    actual = sinc_reconstruct(t, samples, dt, -dt)
    np.testing.assert_allclose(actual, 2 * np.sinc(t / dt), atol=1e-12)


def test_complex_samples():
    actual = sinc_reconstruct([0, 0.5], [1 + 2j], 1)
    np.testing.assert_allclose(actual, (1 + 2j) * np.sinc([0, 0.5]))


@pytest.mark.parametrize("dt", [0, -1, np.inf, np.nan])
def test_invalid_step(dt):
    with pytest.raises(ValueError):
        sinc_reconstruct([0], [1], dt)


def test_empty_samples():
    with pytest.raises(ValueError):
        sinc_reconstruct([0], [], 1)
