"""Ряд Фурье и дискретное преобразование Фурье."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_signal(values: ArrayLike, name: str) -> NDArray[np.complex128]:
    """Проверить, что вход — непустой конечный одномерный массив."""
    arr = np.asarray(values, dtype=np.complex128)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} должен быть непустым одномерным массивом")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} должен содержать только конечные значения")
    return arr


def dft(x: ArrayLike) -> NDArray[np.complex128]:
    """Прямое дискретное преобразование Фурье конечной последовательности.

    Вычисляет коэффициенты по определению (нормировка ``1``, как в ``numpy.fft.fft``):

    .. math::
        S[k] = \\sum_{n=0}^{N-1} x[n] e^{-j 2\\pi k n / N}, \\quad k = 0, \\dots, N-1.

    Входной массив не изменяется.

    Parameters
    ----------
    x : array_like
        Непустая одномерная последовательность длины ``N`` из конечных
        действительных или комплексных отсчётов.

    Returns
    -------
    ndarray
        Комплексный массив коэффициентов ДПФ длины ``N``.

    Raises
    ------
    ValueError
        Если вход не одномерный, пустой или содержит ``NaN``/``inf``.

    Notes
    -----
    Реализация намеренно прямая (сложность :math:`O(N^2)`), без БПФ:
    она служит наглядным эталоном для проверки формул и сравнения с
    ``numpy.fft.fft``.
    """
    arr = _validate_signal(x, "x")
    n = arr.size
    k = np.arange(n)[:, None]
    m = np.arange(n)[None, :]
    kernel = np.exp(-2j * np.pi * k * m / n)
    return kernel @ arr


def idft(spectrum: ArrayLike) -> NDArray[np.complex128]:
    """Обратное дискретное преобразование Фурье конечного спектра.

    Восстанавливает последовательность по определению (нормировка ``1/N``,
    как в ``numpy.fft.ifft``):

    .. math::
        x[n] = \\frac{1}{N} \\sum_{k=0}^{N-1} S[k] e^{j 2\\pi k n / N},
        \\quad n = 0, \\dots, N-1.

    Входной массив не изменяется.

    Parameters
    ----------
    spectrum : array_like
        Непустой одномерный массив коэффициентов ДПФ длины ``N``
        из конечных значений.

    Returns
    -------
    ndarray
        Комплексный массив восстановленных отсчётов длины ``N``.

    Raises
    ------
    ValueError
        Если вход не одномерный, пустой или содержит ``NaN``/``inf``.
    """
    arr = _validate_signal(spectrum, "spectrum")
    n = arr.size
    m = np.arange(n)[:, None]
    k = np.arange(n)[None, :]
    kernel = np.exp(2j * np.pi * m * k / n) / n
    return kernel @ arr


def rectangular_fourier_sum(
    t: ArrayLike, n_harmonics: int, period: float = 4.0
) -> NDArray[np.float64]:
    """Частичная сумма ряда Фурье единичного прямоугольного сигнала.

    За один период сигнал равен единице при |t| < T/4 и нулю
    при T/4 < |t| < T/2. В точках скачка предел ряда равен 1/2.

    Parameters
    ----------
    t : array_like
        Моменты времени, с.
    n_harmonics : int
        Наибольший номер гармоники, неотрицательное целое число.
        Постоянная составляющая учитывается всегда.
    period : float
        Период сигнала, с. Должен быть конечным и положительным.

    Returns
    -------
    ndarray
        Частичная сумма в точках t, массив той же формы, что и t.

    Raises
    ------
    ValueError
        Если номер гармоники или период недопустимы.
    """
    if not isinstance(n_harmonics, int | np.integer) or n_harmonics < 0:
        raise ValueError("n_harmonics должно быть неотрицательным целым числом")
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period должен быть конечным и положительным")

    t = np.asarray(t, dtype=float)
    result = np.full_like(t, 0.5)
    for n in range(1, n_harmonics + 1, 2):
        coefficient = 2 * (-1) ** ((n - 1) // 2) / (np.pi * n)
        result += coefficient * np.cos(2 * np.pi * n * t / period)
    return result
