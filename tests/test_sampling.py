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


def test_bandlimited_signal_between_samples():
    # Спектр sinc²(8t) cos(2π·6t) ограничен частотой 14 Гц.
    # Частота отсчётов 40 Гц достаточна, но ряд усечён.
    def model(t):
        return np.sinc(8 * t) ** 2 * np.cos(2 * np.pi * 6 * t)

    dt = 0.025
    nodes = np.arange(-40, 41) * dt
    t = (np.arange(-20, 20) + 0.5) * dt
    actual = sinc_reconstruct(t, model(nodes), dt, nodes[0])
    error = actual - model(t)
    assert np.max(np.abs(error)) < 1e-5
    assert np.sqrt(np.mean(error**2)) < 1e-6


def test_reconstruction_across_blocks():
    dt, t0 = 0.125, -0.5
    t = t0 + (np.arange(517) + 0.3) * dt
    samples = np.cos(np.arange(1031)) + 1j * np.sin(np.arange(1031))
    u = (t[:, None] - t0) / dt - np.arange(samples.size)
    expected = np.sinc(u) @ samples
    np.testing.assert_allclose(sinc_reconstruct(t, samples, dt, t0), expected, atol=1e-12)


def test_empty_times():
    assert sinc_reconstruct([], [1], 1).shape == (0,)


@pytest.mark.parametrize(
    ("t", "samples"),
    [
        ([[0, 1]], [1, 2]),
        ([0, 1], [[1, 2]]),
        ([np.nan], [1]),
        ([np.inf], [1]),
        ([0], [np.nan]),
        ([0], [np.inf]),
    ],
)
def test_invalid_arrays(t, samples):
    with pytest.raises(ValueError):
        sinc_reconstruct(t, samples, 1)


@pytest.mark.parametrize("t0", [np.nan, np.inf, -np.inf])
def test_invalid_start_time(t0):
    with pytest.raises(ValueError):
        sinc_reconstruct([0], [1], 1, t0)
