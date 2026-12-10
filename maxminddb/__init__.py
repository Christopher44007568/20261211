"""Compatibility surface for code that imports the conventional package name.

This package is a thin re-export of :mod:`mmdbreader`; it is not the official
MaxMind implementation.
"""

from mmdbreader import *  # noqa: F401,F403
from mmdbreader import __version__  # noqa: F401
