"""Per-channel amplitude diagnostics for a (channels, samples) window in µV."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

# Keep the existing DSPPipeline quality_score bounds, both exclusive.
MIN_RANGE_UV = 1.0
MAX_RANGE_UV = 150.0


@dataclass(frozen=True)
class ChannelQuality:
    """One zero-based channel and its peak-to-peak amplitude in this window."""

    index: int
    peak_to_peak_uv: float | None
    status: Literal["non_finite", "flat", "low_amplitude", "in_range", "high_amplitude"]


def summarize_channels(data: ArrayLike) -> tuple[ChannelQuality, ...]:
    """Describe each input row without dropping, reordering or modifying samples."""
    # Subtract in floating point so signed integer traces cannot wrap around.
    samples = np.asarray(data, dtype=np.float64)
    if samples.ndim != 2 or not samples.size:
        raise ValueError("Expected non-empty data shaped (channels, samples)")

    with np.errstate(invalid="ignore", over="ignore"):
        ranges = np.ptp(samples, axis=1)
    summary = []
    for index, value in enumerate(ranges):
        if not np.isfinite(value):
            summary.append(ChannelQuality(index, None, "non_finite"))
        elif value == 0:
            summary.append(ChannelQuality(index, 0.0, "flat"))
        elif value <= MIN_RANGE_UV:
            summary.append(ChannelQuality(index, float(value), "low_amplitude"))
        elif value >= MAX_RANGE_UV:
            summary.append(ChannelQuality(index, float(value), "high_amplitude"))
        else:
            summary.append(ChannelQuality(index, float(value), "in_range"))
    return tuple(summary)
