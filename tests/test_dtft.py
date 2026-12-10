"""Проверки прямого и обратного ДВПФ."""

import numpy as np
import pytest

from seisdsp.fourier import dtft, idtft


def test_dtft_analytical_spectrum():
    n = np.arange(-1, 2)
    samples = np.ones(3)
    omega = np.linspace(-np.pi, np.pi, 257)
    expected = 1 + 2 * np.cos(omega)

    np.testing.assert_allclose(dtft(samples, n, omega), expected, atol=1e-12, rtol=0)


def test_dtft_periodicity():
    n = np.arange(-2, 3)
    samples = np.array([1, 2, 3, -1, 2])
    omega = np.linspace(-np.pi, np.pi, 257)

    np.testing.assert_allclose(
        dtft(samples, n, omega + 2 * np.pi),
        dtft(samples, n, omega),
        atol=1e-12,
        rtol=0,
    )


def test_dtft_shifted_impulse():
    omega = np.linspace(-np.pi, np.pi, 257)
    expected = np.exp(-2j * omega)

    np.testing.assert_allclose(dtft([1], [2], omega), expected, atol=1e-12, rtol=0)


def test_idtft_reconstruction():
    n = np.arange(-2, 3)
    samples = np.array([1, 2, -3, 4, 2])
    omega = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    spectrum = dtft(samples, n, omega)

    np.testing.assert_allclose(idtft(spectrum, omega, n), samples, atol=1e-12, rtol=0)


def test_idtft_complex_signal():
    n = np.arange(-1, 2)
    samples = np.array([1 + 2j, -3j, 2 - 1j])
    omega = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    spectrum = dtft(samples, n, omega)

    np.testing.assert_allclose(idtft(spectrum, omega, n), samples, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "samples, n, omega",
    [
        ([1, 2], [0], [0]),
        ([1], [0.5], [0]),
        ([1, 2], [0, 0], [0]),
        ([np.inf], [0], [0]),
        ([1], [0], [np.nan]),
        ([], [], [0]),
    ],
)
def test_dtft_invalid_parameters(samples, n, omega):
    with pytest.raises(ValueError):
        dtft(samples, n, omega)


@pytest.mark.parametrize(
    "spectrum, omega, n",
    [
        ([1], [0], [0]),
        ([1, 2], [0, 1], [0]),
        ([1, 2], [0, np.pi], [0.5]),
        ([1, np.inf], [0, np.pi], [0]),
        ([1, 2], [0, np.nan], [0]),
    ],
)
def test_idtft_invalid_parameters(spectrum, omega, n):
    with pytest.raises(ValueError):
        idtft(spectrum, omega, n)
