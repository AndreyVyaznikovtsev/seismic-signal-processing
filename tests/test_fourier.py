"""Проверки ряда Фурье и дискретного преобразования Фурье."""

import numpy as np
import pytest

from seisdsp.fourier import dft, idft, rectangular_fourier_sum
from seisdsp.sequences import delta


def test_constant_term():
    t = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(rectangular_fourier_sum(t, 0), 0.5)


def test_first_harmonic():
    t = np.array([0.0, 1.0, 2.0])
    expected = [0.5 + 2 / np.pi, 0.5, 0.5 - 2 / np.pi]
    np.testing.assert_allclose(rectangular_fourier_sum(t, 1), expected)


def test_even_harmonic_and_jump():
    t = np.linspace(-2, 2, 201)
    np.testing.assert_allclose(
        rectangular_fourier_sum(t, 20), rectangular_fourier_sum(t, 19)
    )
    np.testing.assert_allclose(rectangular_fourier_sum([-1, 1], 100), 0.5)


@pytest.mark.parametrize("n, period", [(-1, 4), (1.5, 4), (1, 0), (1, np.inf)])
def test_invalid_parameters(n, period):
    with pytest.raises(ValueError):
        rectangular_fourier_sum([0], n, period)


def test_dft_delta():
    np.testing.assert_allclose(dft(delta(0, 8)), np.ones(8), atol=1e-12)
    k = np.arange(8)
    expected = np.exp(-2j * np.pi * k / 8)
    np.testing.assert_allclose(dft(delta(1, 8)), expected, atol=1e-12)


@pytest.mark.parametrize("length", [1, 5, 8, 13])
def test_dft_idft_match_numpy_fft(length):
    rng = np.random.default_rng(length)
    x = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    spectrum = dft(x)
    np.testing.assert_allclose(spectrum, np.fft.fft(x), atol=1e-11)
    np.testing.assert_allclose(idft(spectrum), np.fft.ifft(spectrum), atol=1e-11)
    np.testing.assert_allclose(idft(spectrum), x, atol=1e-11)


def test_dft_periodicity():
    x = np.array([1.0, -2.0, 0.5, 3.0, -1.0])
    n = x.size
    idx = np.arange(n)
    k = np.arange(n)[:, None]
    shifted = np.exp(-2j * np.pi * (k + n) * idx / n) @ x
    np.testing.assert_allclose(shifted, dft(x), atol=1e-11)


def test_dft_does_not_mutate_input():
    x = np.array([1.0, 2.0, -1.0, 0.5])
    original = x.copy()
    spectrum = dft(x)
    spectrum_copy = spectrum.copy()
    idft(spectrum)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(spectrum, spectrum_copy)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[1.0, 2.0]],
        [1.0, np.nan],
        [1.0, np.inf],
    ],
)
@pytest.mark.parametrize("fn", [dft, idft])
def test_dft_invalid_inputs(fn, bad):
    with pytest.raises(ValueError):
        fn(bad)
