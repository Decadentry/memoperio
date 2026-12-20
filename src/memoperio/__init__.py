"""memoperio: many-exposure, many-outcome association matrices for periodontal-systemic claims.

Research and education use only; not a medical device.
"""

from .matrix import association_matrix
from .multiverse import multiverse, summarise_multiverse
from .simulate import simulate
from .specificity import additive_effects, group_permutation, group_summary, outcome_ranks
from .survey import bh, coef_summary, logit

__version__ = "1.0.1"
__all__ = ["__version__", "additive_effects", "association_matrix", "bh", "coef_summary", "group_permutation",
           "group_summary", "logit", "multiverse", "outcome_ranks", "simulate", "summarise_multiverse"]
