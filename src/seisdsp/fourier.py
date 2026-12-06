"""Частичные суммы ряда Фурье."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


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
