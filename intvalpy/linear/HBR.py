import numpy as np

from ..kernel.real_intervals import Interval
from ..kernel.utils import diag, compmat


def HBR(A, b):
    """Compute a Hansen-Bliek-Rohn enclosure for a square interval system.

    Parameters
    ----------
    A : Interval
        Square interval coefficient matrix.
    b : Interval
        Interval right-hand side with one entry per equation.

    Returns
    -------
    out : Interval
        An outer enclosure of the united solution set.

    Raises
    ------
    ValueError
        If the system dimensions are inconsistent or the H-matrix check fails.

    """
    n, m = A.shape
    if not (n == m):
        raise ValueError('Matrix is not square')
    if not (n == len(b)):
        raise ValueError('Inconsistent dimensions of matrix and right-hand side vector')

    # создадим глубокие копии и сделаем предобуславливание
    A, b = A.copy(), b.copy()
    C = np.linalg.inv(A.mid)
    A = C @ A
    b = C @ b

    # проверим, что A является H-матрицей
    dA = diag(A)
    A = compmat(A)
    B = np.linalg.inv(np.array(A, dtype=np.float64))
    v = abs(B @ np.ones(n))
    u = A @ v
    if not ((u > 0).any()):
        raise ValueError('Matrix of the system not an H-matrix')

    # проводим процедуру Хансена-Блика-Рона
    dAc = np.diag(A)
    A = A @ B - np.eye(n)
    w = np.max(-A / np.outer(u, np.ones(n)), axis=0)
    dlow = -(v*w - np.diag(B))
    B = B + v @ w
    u = B @ b.mag
    d = np.diag(B)
    alpha = dAc + (-1)/d
    if len(b.shape) == 1:
        beta = u / dlow - b.mag
        return (b + Interval(-beta, beta)) / (dA + Interval(-alpha, alpha))
    else:
        v = np.ones(n)
        beta = u / (d @ v) - b.mag
        return (b + Interval(-beta, beta)) / ( (dA + Interval(-alpha, alpha)) @ v )
