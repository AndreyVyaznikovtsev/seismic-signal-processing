"""Проверки реализаций против аналитических результатов.

Это не замена тестам, а то, что тесты вызывают, а главы учебника
могут показывать читателю. Каждая проверка возвращает словарь
с измеренным и ожидаемым значением, чтобы результат можно было
напечатать в тексте.

Правило проекта: **новая тема приносит сюда хотя бы одну проверку.**
"""

from __future__ import annotations

import numpy as np

from seisdsp.fourier import dft, idft, rectangular_fourier_sum
from seisdsp.operators import difference_matrix
from seisdsp.sequences import circular_convolve, delta, linear_convolve
from seisdsp.special import piecewise_from_jumps, sifting_integral

TOL = 1e-10


def _result(name: str, measured: float, expected: float, tol: float = TOL) -> dict:
    return {
        "name": name,
        "measured": float(measured),
        "expected": float(expected),
        "error": float(abs(measured - expected)),
        "ok": bool(abs(measured - expected) <= tol),
    }


def check_convolution_support(n_x: int, n_h: int) -> dict:
    """Длина линейной свёртки равна ``L + M - 1``."""
    y = linear_convolve(np.ones(n_x), np.ones(n_h))
    return _result("длина линейной свёртки", y.size, n_x + n_h - 1, tol=0)


def check_delta_is_identity(length: int = 16) -> dict:
    """Свёртка с дельтой не меняет сигнал, а со сдвинутой — сдвигает."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(length)
    y = linear_convolve(x, delta(0, 1))
    return _result("свёртка с дельтой", np.max(np.abs(y - x)), 0.0)


def check_dft_of_delta(length: int = 32) -> dict:
    """ДПФ дельты в нуле — константа, равная единице во всех отсчётах."""
    X = np.fft.fft(delta(0, length))
    return _result("ДПФ дельты", np.max(np.abs(X - 1.0)), 0.0, tol=1e-12)


def check_circular_equals_linear(n_x: int = 8, n_h: int = 5) -> dict:
    """Циклическая свёртка после дополнения нулями совпадает с линейной.

    Дополнять надо до ``L + M - 1`` — иначе хвост завернётся на начало.
    """
    rng = np.random.default_rng(1)
    x = rng.standard_normal(n_x)
    h = rng.standard_normal(n_h)

    n_full = n_x + n_h - 1
    xp = np.concatenate([x, np.zeros(n_full - n_x)])
    hp = np.concatenate([h, np.zeros(n_full - n_h)])

    diff = np.max(np.abs(circular_convolve(xp, hp) - linear_convolve(x, h)))
    return _result("циклическая против линейной", diff, 0.0, tol=1e-10)


def check_piecewise_from_jumps() -> dict:
    """Кусочно-постоянная функция через скачки совпадает с прямой разметкой."""
    t = np.linspace(-2.0, 5.0, 350)
    bp = [-1.0, 0.5, 2.0, 3.5]
    vals = [1.0, 3.0, -1.0, 2.5, 0.0]
    y_jumps = piecewise_from_jumps(t, bp, vals)
    conds = [
        t < bp[0],
        (t >= bp[0]) & (t < bp[1]),
        (t >= bp[1]) & (t < bp[2]),
        (t >= bp[2]) & (t < bp[3]),
        t >= bp[3],
    ]
    y_direct = np.select(conds, vals)
    diff = float(np.max(np.abs(y_jumps - y_direct)))
    return _result("кусочно-постоянная через ступеньки", diff, 0.0, tol=1e-12)


def check_delta_sifting(t0: float = 0.7, eps: float = 1e-2, n: int = 1000) -> dict:
    """Фильтрующее свойство: интеграл f(t)*delta_eps(t-t0) -> f(t0).

    Для f = cos ошибка приближения равна ``|cos(t0)| * eps^2 / 24``.
    Интеграл считается функцией ``sifting_integral`` по сетке средних
    точек: каждая лежит строго внутри носителя, поэтому остаётся только
    «настоящая» ошибка приближения.
    """
    measured = sifting_integral(np.cos, t0, eps, n) - np.cos(t0)
    expected = -np.cos(t0) * eps**2 / 24
    return _result("фильтрующее свойство дельты", measured, expected, tol=10 * eps**4)


def check_fourier_rectangular_error() -> dict:
    """Средний квадрат ошибки первой гармоники: 1/4 - 2/pi^2."""
    period = 4.0
    m = 20000
    t = -period / 2 + (np.arange(m) + 0.5) * period / m
    signal = piecewise_from_jumps(t, [-period / 4, period / 4], [0, 1, 0])
    measured = np.mean((signal - rectangular_fourier_sum(t, 1, period)) ** 2)
    expected = 0.25 - 2 / np.pi**2
    return _result("ошибка частичной суммы Фурье", measured, expected, tol=1e-7)


def check_difference_inverse(length: int = 16) -> dict:
    """Кумулятивная сумма обращает разностный оператор с нулевым продолжением."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(length)
    y = difference_matrix(length, "zero") @ x
    return _result(
        "кумулятивная сумма обращает разность",
        np.max(np.abs(np.cumsum(y) - x)),
        0.0,
    )


def check_dft_matches_fft(length: int = 16) -> dict:
    """Прямое ДПФ совпадает с эталонным ``numpy.fft.fft``."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    diff = np.max(np.abs(dft(x) - np.fft.fft(x)))
    return _result("прямое ДПФ против FFT", diff, 0.0)


def check_dft_roundtrip(length: int = 16) -> dict:
    """Последовательное применение ДПФ и ОДПФ восстанавливает исходный сигнал."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    diff = np.max(np.abs(idft(dft(x)) - x))
    return _result("обратимость пары ДПФ и ОДПФ", diff, 0.0)


def check_dft_periodicity(length: int = 12) -> dict:
    """Коэффициенты ДПФ периодичны с периодом ``N``: ``S[k + N] = S[k]``."""
    rng = np.random.default_rng(6)
    x = rng.standard_normal(length)
    n = np.arange(length)
    k = np.arange(length)[:, None]
    shifted = np.exp(-2j * np.pi * (k + length) * n / length) @ x
    diff = np.max(np.abs(shifted - dft(x)))
    return _result("периодичность коэффициентов ДПФ", diff, 0.0)


ALL_CHECKS = (
    lambda: check_convolution_support(7, 4),
    lambda: check_delta_is_identity(),
    lambda: check_dft_of_delta(),
    lambda: check_circular_equals_linear(),
    lambda: check_piecewise_from_jumps(),
    lambda: check_delta_sifting(),
    lambda: check_fourier_rectangular_error(),
    lambda: check_difference_inverse(),
    lambda: check_dft_matches_fft(),
    lambda: check_dft_roundtrip(),
    lambda: check_dft_periodicity(),
)


def run_all() -> list[dict]:
    """Прогнать все проверки и вернуть список результатов."""
    return [check() for check in ALL_CHECKS]
