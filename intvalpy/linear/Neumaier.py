import numpy as np

from ..kernel.real_intervals import Interval


def Neumaier(A, b, y, w = None):
    """Estimate the tolerable solution set around y by the Neumaier method.

    Parameters
    ----------
    A : Interval
        Interval coefficient matrix.
    b : Interval
        Interval right-hand side with one entry per equation.
    y : np.array
        Center of the estimated box.
    w : np.array, optional
        Weights for the coordinate directions.

    Returns
    -------
    out : Interval
        Interval estimate of the tolerable solution set centered at y.

    """
    if(A.shape[0] != len(b)):
        raise Exception(f"Inconsistent dimensions matrix ({A.shape}) and right side ({len(b)})")
    if (A.shape[1] != len(y)):
        raise Exception(f"Inconsistent dimensions matrix ({A.shape}) and center point ({len(y)})")

    if w is not None:
        if (len(y) != len(w)):
            raise Exception(f"Inconsistent dimensions center point {len(b)}  and weights ({len(w)})")
        D = np.diag(w)
        A_w = A @ D
        estimation_box = D @ np.ones_like(y)
    else:
        A_w = A
        estimation_box = np.ones_like(y)
    r = (b.rad - (b.mid - A_w @ y).mag) / np.sum(A_w.mag, axis=1)
    return y + estimation_box * r * Interval(-1, 1)