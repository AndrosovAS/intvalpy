"""Public interface for the IntvalPy interval computation library."""

from . import kernel, linear, nonlinear, models
from .kernel import (
    BaseRecFun, LinearConstraint, sqrt, exp, log, sin, cos, sign, zeros, full, eye,
    Neumaier_system, Shary_system, Toft_system, unique, non_repeat, clear_zero_rows,
    get_shape, asinterval, intersection, ralgb5, ARITHMETICS, ClassicalArithmetic,
    KaucherArithmetic, Interval, SingleInterval, ArrayInterval, precision,
    INTERVAL_CLASSES, single_type, infinity, nan, dist, diag, compmat, isnan, wid, mid,
    rad, inf, sup, mag, khi, subset, superset, proper_subset, proper_superset, contain,
    supercontain, IPlot, abstract, elementary_functions, new_objects, preprocessing,
    interval_arithmetics, real_intervals, utils, visualization,
)
from .linear import (
    lineqs, IntLinIncR2, lineqs3D, IntLinIncR3, ChebNorm, Gauss_Seidel, Gauss, HBR,
    Neumaier, PPS, PSS, Rohn, Subdiff, ive, Tol, Uni, Uss, boundary_intervals,
    system_properties,
)
from .nonlinear import (
    HansenSengupta, Krawczyk, globopt, external_evaluation,
)
from .models import (
    WILS, ISPAE,
)
from . import _version

__version__ = _version.__version__

__all__ = [
    'kernel', 'linear', 'nonlinear', 'models', 'BaseRecFun', 'LinearConstraint', 'sqrt',
    'exp', 'log', 'sin', 'cos', 'sign', 'zeros', 'full', 'eye', 'Neumaier_system',
    'Shary_system', 'Toft_system', 'unique', 'non_repeat', 'clear_zero_rows',
    'get_shape', 'asinterval', 'intersection', 'ralgb5', 'ARITHMETICS',
    'ClassicalArithmetic', 'KaucherArithmetic', 'Interval', 'SingleInterval',
    'ArrayInterval', 'precision', 'INTERVAL_CLASSES', 'single_type', 'infinity', 'nan',
    'dist', 'diag', 'compmat', 'isnan', 'wid', 'mid', 'rad', 'inf', 'sup', 'mag', 'khi',
    'subset', 'superset', 'proper_subset', 'proper_superset', 'contain', 'supercontain',
    'IPlot', 'abstract', 'elementary_functions', 'new_objects', 'preprocessing',
    'interval_arithmetics', 'real_intervals', 'utils', 'visualization', 'lineqs',
    'IntLinIncR2', 'lineqs3D', 'IntLinIncR3', 'ChebNorm', 'Gauss_Seidel', 'Gauss',
    'HBR', 'Neumaier', 'PPS', 'PSS', 'Rohn', 'Subdiff', 'ive', 'Tol', 'Uni', 'Uss',
    'boundary_intervals', 'system_properties', 'HansenSengupta', 'Krawczyk', 'globopt',
    'external_evaluation', 'WILS', 'ISPAE',
]
