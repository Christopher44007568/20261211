"""Streaming Bayesian factor for two binary-count groups.

The package uses a conjugate Beta-Binomial model.  The hot update path stores
four unbounded integer counts and never retains evidence history.  Evidence and
credible intervals are evaluated from the fixed counts when a report is
requested.
"""

from .errors import BayesFactorError, InvalidCountError, InvalidPriorError, InvalidRecordError
from .prior import PriorSpec
from .state import CountState, ShardSummary, merge_shards
from .tracker import BayesFactorTracker, BayesFactorReport
from .mathcore import beta_quantile, log_bayes_factor

__version__ = "1.0.0"

__all__ = [
    "BayesFactorTracker",
    "BayesFactorReport",
    "BayesFactorError",
    "InvalidCountError",
    "InvalidPriorError",
    "InvalidRecordError",
    "CountState",
    "ShardSummary",
    "PriorSpec",
    "merge_shards",
    "beta_quantile",
    "log_bayes_factor",
    "__version__",
]
