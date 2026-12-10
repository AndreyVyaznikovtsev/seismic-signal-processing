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


def dtft(samples: ArrayLike, n: ArrayLike, omega: ArrayLike) -> NDArray[np.complex128]:
    """Дискретно-временное преобразование Фурье конечной последовательности.

    Вычисляет спектр последовательности на заданной сетке
    нормированных круговых частот.

    Parameters
    ----------
    samples : array_like
        Значения отсчётов последовательности.
    n : array_like
        Целочисленные номера отсчётов.
    omega : array_like
        Нормированные круговые частоты, рад/отсчёт.

    Returns
    -------
    ndarray
        Комплексные значения спектра на заданной частотной сетке.

    Raises
    ------
    ValueError
        Если размеры массивов или значения параметров недопустимы.
    """
    samples = np.asarray(samples, dtype=np.complex128)
    n = np.asarray(n)
    omega = np.asarray(omega, dtype=float)

    if samples.ndim != 1 or n.ndim != 1 or omega.ndim != 1:
        raise ValueError("Входные массивы должны быть одномерными")

    if samples.size != n.size or samples.size == 0:
        raise ValueError("Число отсчётов и индексов должно совпадать")

    if not np.issubdtype(n.dtype, np.integer):
        raise ValueError("Номера отсчётов должны быть целыми числами")

    if np.unique(n).size != n.size:
        raise ValueError("Номера отсчётов не должны повторяться")

    if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(omega)):
        raise ValueError("Отсчёты и частоты должны быть конечными")

    kernel = np.exp(-1j * np.outer(omega, n))
    return kernel @ samples


def idtft(spectrum: ArrayLike, omega: ArrayLike, n: ArrayLike) -> NDArray[np.complex128]:
    """Численное обратное дискретно-временное преобразование Фурье.

    Восстанавливает отсчёты последовательности численным
    интегрированием спектра по одному периоду.

    Parameters
    ----------
    spectrum : array_like
        Комплексные значения спектра.
    omega : array_like
        Возрастающая равномерная сетка нормированных частот
        на одном периоде длиной 2*pi без правой границы.
    n : array_like
        Целочисленные номера восстанавливаемых отсчётов.

    Returns
    -------
    ndarray
        Восстановленные комплексные значения отсчётов.

    Raises
    ------
    ValueError
        Если размеры массивов или частотная сетка недопустимы.
    """
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    omega = np.asarray(omega, dtype=float)
    n = np.asarray(n)

    if spectrum.ndim != 1 or omega.ndim != 1 or n.ndim != 1:
        raise ValueError("Входные массивы должны быть одномерными")

    if spectrum.size != omega.size or omega.size < 2:
        raise ValueError("Необходимы как минимум две точки спектра")

    if not np.issubdtype(n.dtype, np.integer):
        raise ValueError("Номера отсчётов должны быть целыми числами")

    if not np.all(np.isfinite(spectrum)) or not np.all(np.isfinite(omega)):
        raise ValueError("Спектр и частоты должны быть конечными")

    step = 2 * np.pi / omega.size

    if not np.allclose(np.diff(omega), step, rtol=1e-9, atol=1e-12):
        raise ValueError("Частотная сетка должна покрывать один период")

    kernel = np.exp(1j * np.outer(n, omega))
    return (kernel @ spectrum) / omega.size
