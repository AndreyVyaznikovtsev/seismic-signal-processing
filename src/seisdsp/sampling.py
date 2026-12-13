"""Восстановление сигнала по равномерным отсчётам."""

import numpy as np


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
    """
    t = np.asarray(t, dtype=float)
    samples = np.asarray(samples)
    if t.ndim != 1 or samples.ndim != 1 or samples.size == 0:
        raise ValueError("t и samples должны быть одномерными; samples не пуст")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(t0):
        raise ValueError("dt должен быть положительным, dt и t0 — конечными")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(samples)):
        raise ValueError("Моменты времени и отсчёты должны быть конечными")
    u = (t[:, None] - t0) / dt - np.arange(samples.size)
    return np.sinc(u) @ samples
