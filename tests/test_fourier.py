"""Проверки частичной суммы ряда Фурье прямоугольного сигнала."""

import numpy as np
import pytest

from seisdsp.fourier import rectangular_fourier_sum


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
