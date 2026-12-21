"""Stambaugh (1999) predictive-regression worlds for the Amihud-Hurvich tests.

``y_t = beta * x_{t-1} + u_t``, ``x_t = rho * x_{t-1} + v_t``, ``u_t = corr * v_t + sqrt(1 - corr^2) * e_t``,
with ``v`` and ``e`` independent standard normals, so ``sigma_u = sigma_v = 1`` and ``phi = corr``. ``x_0`` is
drawn from the stationary law ``N(0, 1 / (1 - rho^2))``, or is 0 for a random walk (``rho = 1``).
"""

from __future__ import annotations

import numpy as np


def stambaugh_world(
    T: int, rho: float, corr: float, beta: float = 0.0, *, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``(y, x)``: ``T`` returns and the ``T + 1`` scores they follow."""
    v = rng.standard_normal(T)
    e = rng.standard_normal(T)
    u = corr * v + np.sqrt(1.0 - corr**2) * e
    x = np.empty(T + 1)
    x[0] = rng.standard_normal() / np.sqrt(1.0 - rho**2) if rho < 1.0 else 0.0
    for t in range(T):
        x[t + 1] = rho * x[t] + v[t]
    return beta * x[:-1] + u, x
