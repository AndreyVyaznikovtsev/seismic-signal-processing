"""Восстановление сигнала по равномерным отсчётам."""

import numpy as np

_BLOCK_SIZE = 512


def sinc_reconstruct(t, samples, dt: float, t0: float = 0.0) -> np.ndarray:
    """Вычислить конечную сумму ряда Котельникова.

    Parameters
    ----------
    t : array_like
        Одномерный массив моментов восстановления, с.
    samples : array_like
        Одномерный массив последовательных равномерных отсчётов.
    dt : float
        Положительный шаг дискретизации, с.
    t0 : float, optional
        Момент первого отсчёта, с.

    Returns
    -------
    numpy.ndarray
        Значения конечной суммы в заданные моменты времени.

    Notes
    -----
    Сумма вычисляется блоками по моментам времени и отсчётам. Временные
    двумерные массивы содержат не более 512 × 512 элементов каждый;
    вычислительная сложность остаётся O(len(t) * len(samples)).
    """
    t = np.asarray(t, dtype=float)
    samples = np.asarray(samples)
    if t.ndim != 1 or samples.ndim != 1 or samples.size == 0:
        raise ValueError("t и samples должны быть одномерными; samples не пуст")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(t0):
        raise ValueError("dt должен быть положительным, dt и t0 — конечными")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(samples)):
        raise ValueError("Моменты времени и отсчёты должны быть конечными")
    result = np.zeros(t.size, dtype=np.result_type(samples.dtype, np.float64))
    for start in range(0, t.size, _BLOCK_SIZE):
        stop = min(start + _BLOCK_SIZE, t.size)
        times = (t[start:stop] - t0) / dt
        for first in range(0, samples.size, _BLOCK_SIZE):
            last = min(first + _BLOCK_SIZE, samples.size)
            u = times[:, None] - np.arange(first, last)
            result[start:stop] += np.sinc(u) @ samples[first:last]
    return result
