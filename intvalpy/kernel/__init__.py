"""Interval arithmetic, elementary functions and array utilities."""

from .abstract import BaseRecFun, LinearConstraint
from .elementary_functions import sqrt, exp, log, sin, cos, sign
from .new_objects import zeros, full, eye
from .new_objects import Neumaier_system, Shary_system, Toft_system
from .preprocessing import unique, non_repeat, clear_zero_rows
from .preprocessing import get_shape, asinterval, intersection
from .ralgb5 import ralgb5
from .interval_arithmetics import ARITHMETICS, ClassicalArithmetic, KaucherArithmetic
from .real_intervals import Interval, SingleInterval, ArrayInterval, precision
from .real_intervals import INTERVAL_CLASSES, single_type
from .utils import infinity, nan
from .utils import dist, diag, compmat, isnan
from .utils import wid, mid, rad, inf, sup, mag, khi
from .utils import subset, superset, proper_subset, proper_superset, contain, supercontain
from .visualization import IPlot
from . import (
    abstract, elementary_functions, new_objects, preprocessing, interval_arithmetics,
    real_intervals, utils, visualization,
)

__all__ = [
    'BaseRecFun', 'LinearConstraint', 'sqrt', 'exp', 'log', 'sin', 'cos', 'sign',
    'zeros', 'full', 'eye', 'Neumaier_system', 'Shary_system', 'Toft_system', 'unique',
    'non_repeat', 'clear_zero_rows', 'get_shape', 'asinterval', 'intersection',
    'ralgb5', 'ARITHMETICS', 'ClassicalArithmetic', 'KaucherArithmetic', 'Interval',
    'SingleInterval', 'ArrayInterval', 'precision', 'INTERVAL_CLASSES', 'single_type',
    'infinity', 'nan', 'dist', 'diag', 'compmat', 'isnan', 'wid', 'mid', 'rad', 'inf',
    'sup', 'mag', 'khi', 'subset', 'superset', 'proper_subset', 'proper_superset',
    'contain', 'supercontain', 'IPlot', 'abstract', 'elementary_functions',
    'new_objects', 'preprocessing', 'interval_arithmetics', 'real_intervals', 'utils',
    'visualization',
]
