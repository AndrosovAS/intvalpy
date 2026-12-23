import numpy as np

from ..kernel.new_objects import zeros


def Gauss(A, b):
    """Enclose the solution of a square system by interval Gaussian elimination.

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
        If all available pivots in a forward elimination step contain zero.

    """
    A, b = A.copy(), b.copy()
    n, _ = A.shape

    r = zeros((n, n))
    x = zeros(n)

    for j in range(n-1):
        mig = A[j:, j].mig
        argmax = np.argmax(mig)
        max_mig = mig[argmax]

        if not (max_mig > 0):
            raise ValueError('All subdiagonal elements of the column contain zeros.')

        k = argmax + j
        # swap rows, if necessary
        if k != j:
            A[[j, k], j:] = A[[k, j], j:]
            b[[j, k]] = b[[k, j]]

        # transformations of the forward step of the Gauss method
        r[j+1:, j] = A[j+1:, j]/A[j, j]
        A[j+1:, j+1:] = A[j+1:, j+1:] - r[j+1:, j] * A[j, j+1:]
        b[j+1:] = b[j+1:] - r[j+1:, j] * b[j]

    # backward step of the Gauss method
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - sum(A[i, i:] * x[i:])) / A[i, i]
    return x