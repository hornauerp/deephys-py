"""E/I analyses on labelled recordings: burst-event metrics and the ``EIAnalyzer`` workflow.

``metrics``: pure functions on spike times and unit labels (E / I population activity around
network bursts against a rate-matched null, unit timing, burst rhythm, cell-type burst
features). ``analyzer``: per-recording workflow built on the network-burst detector.
"""

from .analyzer import (ActivityParams, ActivityResult, CorrelationResult, EIAnalyzer, EIParams,
                       NetworkBurstResult, RecordingData, unit_population_correlations)
from .metrics import (BURST_EI_METRICS, UNIT_TIMING_MEASURES, BurstEIParams, BurstEIResult,
                      BurstRhythmResult, RhythmParams, UnitTimingParams, burst_ei_metrics,
                      burst_rhythm, burst_unit_timing, cell_type_burst_feature_names,
                      compute_cell_type_burst_ei, movmean, pearson, timing_null_differences)

__all__ = [
    "ActivityParams", "ActivityResult", "BURST_EI_METRICS", "BurstEIParams", "BurstEIResult",
    "BurstRhythmResult", "CorrelationResult", "EIAnalyzer", "EIParams", "NetworkBurstResult",
    "RecordingData", "RhythmParams", "UNIT_TIMING_MEASURES", "UnitTimingParams",
    "burst_ei_metrics", "burst_rhythm", "burst_unit_timing", "cell_type_burst_feature_names",
    "compute_cell_type_burst_ei", "movmean", "pearson", "timing_null_differences",
    "unit_population_correlations",
]
