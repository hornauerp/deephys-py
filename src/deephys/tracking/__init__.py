"""Unit tracking across sessions of one chip and well by template matching
(``deephys track``; experimental).

See :mod:`deephys.tracking.project` for the step and its outputs and
:mod:`deephys.tracking.template` for the matching.
"""

from .project import collect_sessions, describe_groups, load_tracks, run_tracking

__all__ = ["collect_sessions", "describe_groups", "load_tracks", "run_tracking"]
