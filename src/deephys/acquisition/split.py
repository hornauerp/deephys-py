"""Splitting a concatenated sorting back into per-segment / per-window pieces."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spikeinterface.core import BaseSorting, load

from deephys.acquisition.recording import SegmentTable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitPiece:
    """One window of one segment, as a sorting with frames relative to the piece start."""

    segment_index: int
    window_index: int
    window_s: tuple[float, float]
    start_frame: int
    end_frame: int
    sorting: BaseSorting


def _windows_for(
    segments: SegmentTable, analysis_windows: dict[int, list[tuple[float, float]]] | None
) -> list[tuple[int, int, tuple[float, float]]]:
    indices = {s.index for s in segments.segments}
    if analysis_windows is not None:
        unknown = set(analysis_windows) - indices
        if unknown:
            raise ValueError(f"analysis_windows refers to unknown segments {sorted(unknown)}")
    out = []
    for seg in segments.segments:
        duration = seg.n_samples / seg.sampling_frequency
        wins = None if analysis_windows is None else analysis_windows.get(seg.index)
        if wins is None:
            wins = [(0.0, duration)]
        for j, (start, end) in enumerate(wins):
            start, end = float(start), float(end)
            if start < 0 or end <= start:
                raise ValueError(f"Invalid window ({start}, {end}) s in segment {seg.index}")
            if end > duration + 1.0 / seg.sampling_frequency:
                raise ValueError(
                    f"Window end {end} s exceeds the duration {duration:.3f} s of "
                    f"segment {seg.index}"
                )
            out.append((seg.index, j, (start, end)))
    return out


def split_sorting(
    sorting: BaseSorting,
    segments: SegmentTable,
    analysis_windows: dict[int, list[tuple[float, float]]] | None = None,
) -> list[SplitPiece]:
    """Cut a sorting on a concatenated recording into pieces.

    Parameters
    ----------
    sorting
        Sorting in the frames of the concatenated recording.
    segments
        Segment boundaries from ``concatenate``.
    analysis_windows
        Per segment index a list of ``(start_s, end_s)`` relative to the segment start;
        segments not listed (or all, if None) yield one piece covering the segment.

    Returns
    -------
    list of SplitPiece
        Ordered by segment, then window. Spike frames are relative to the piece start; a
        spike at the end frame belongs to the next piece (half-open interval).

    Raises
    ------
    ValueError
        If a window is empty, negative or longer than its segment.
    """
    by_index = {s.index: s for s in segments.segments}
    pieces = []
    for seg_index, win_index, (start, end) in _windows_for(segments, analysis_windows):
        seg = by_index[seg_index]
        fs = seg.sampling_frequency
        start_frame = seg.start_frame + int(round(start * fs))
        end_frame = min(seg.start_frame + int(round(end * fs)), seg.end_frame)
        pieces.append(
            SplitPiece(
                segment_index=seg_index,
                window_index=win_index,
                window_s=(start, end),
                start_frame=start_frame,
                end_frame=end_frame,
                sorting=sorting.frame_slice(start_frame, end_frame),
            )
        )
    return pieces


def _n_spikes(sorting: BaseSorting) -> tuple[int, int]:
    counts = [len(sorting.get_unit_spike_train(u)) for u in sorting.unit_ids]
    return int(sum(counts)), int(sum(c > 0 for c in counts))


def run_split(
    sorting: BaseSorting,
    segments: SegmentTable,
    folder: str | Path,
    analysis_windows: dict[int, list[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    """Split a sorting and save each piece as ``seg{i:02d}_win{j:02d}`` below ``folder``.

    Paths in the result are relative to ``folder.parent``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = folder.parent.resolve()
    out = []
    for piece in split_sorting(sorting, segments, analysis_windows):
        target = folder / f"seg{piece.segment_index:02d}_win{piece.window_index:02d}"
        piece.sorting.save(folder=target, format="numpy_folder", overwrite=True)
        n_spikes, n_active = _n_spikes(piece.sorting)
        out.append(
            {
                "segment_index": piece.segment_index,
                "window_index": piece.window_index,
                "window_s": list(piece.window_s),
                "start_frame": piece.start_frame,
                "end_frame": piece.end_frame,
                "sorting_folder": target.resolve().relative_to(base).as_posix(),
                "n_spikes": n_spikes,
                "n_units_active": n_active,
            }
        )
    logger.info("Split sorting into %d pieces", len(out))
    return {"pieces": out, "parent_sorting": None}


def load_pieces(well_folder: str | Path, outputs: dict[str, Any]) -> list[SplitPiece]:
    """Reload the pieces written by ``run_split`` from its outputs dict."""
    return [
        SplitPiece(
            segment_index=p["segment_index"],
            window_index=p["window_index"],
            window_s=tuple(p["window_s"]),
            start_frame=p["start_frame"],
            end_frame=p["end_frame"],
            sorting=load(Path(well_folder) / p["sorting_folder"]),
        )
        for p in outputs["pieces"]
    ]
