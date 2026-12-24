"""Channel diagnostics use synthetic microvolt traces and no acquisition hardware."""

import warnings

import numpy as np
import pytest

from dsp.epoch_extraction import Epoch
from dsp.feature_vector import FeatureExtractor


def test_summary_names_channels_and_preserves_input():
    from dsp.signal_quality import summarize_channels

    data = np.array([[7, 7], [2, 3], [0, 4], [-75, 75], [-120, 120]], dtype=np.int8)
    original = data.copy()
    summary = summarize_channels(data)
    assert [q.index for q in summary] == list(range(5))
    assert [q.peak_to_peak_uv for q in summary] == [0, 1, 4, 150, 240]
    assert [q.status for q in summary] == [
        "flat",
        "low_amplitude",
        "in_range",
        "high_amplitude",
        "high_amplitude",
    ]
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bad_samples_do_not_hide_the_other_channels(bad):
    from dsp.signal_quality import summarize_channels

    bad_channel, good_channel = summarize_channels([[bad, bad], [2, 5]])
    assert bad_channel.status == "non_finite"
    assert bad_channel.peak_to_peak_uv is None
    assert good_channel.status == "in_range"


@pytest.mark.parametrize("shape", [(3,), (0, 8), (2, 0), (1, 2, 3)])
def test_summary_requires_a_nonempty_matrix(shape):
    from dsp.signal_quality import summarize_channels

    with pytest.raises(ValueError, match="channels.*samples"):
        summarize_channels(np.empty(shape))


def test_flat_channels_warn_before_features_without_removing_columns(monkeypatch):
    data = np.zeros((3, 200), dtype=np.float32)
    data[1, ::4] = 0.25  # Variation even though the median absolute deviation is zero.
    data[2] = 42
    extractor = FeatureExtractor(n_channels=3)
    psd = extractor._psd_features

    def check_warning_first(samples):
        assert len(seen) == 1
        return psd(samples)

    monkeypatch.setattr(extractor, "_psd_features", check_warning_first)
    with pytest.warns(RuntimeWarning, match=r"Flat.*0, 2") as seen:
        features = extractor.extract(Epoch(data, 0.0, "p300"))

    assert len(seen) == 1
    assert features.shape == (extractor.feature_dim,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_varying_channels_do_not_warn(synthetic_epoch):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        FeatureExtractor().extract(Epoch(synthetic_epoch, 0.0, "p300"))


def test_pipeline_reports_raw_flat_and_noisy_channels_even_after_cleaning(monkeypatch):
    from acquisition.openbci_board import EEGSample
    from dsp.pipeline import DSPPipeline

    seen = []
    pipeline = DSPPipeline(n_channels=3, on_features=seen.append)
    t = np.arange(200) / pipeline.SAMPLE_RATE
    wave = np.sin(2 * np.pi * 10 * t)
    raw = np.array([3 * wave, np.full_like(t, 7), 120 * wave], dtype=np.float32)
    # Mixing can hide a dead channel. Keep the clean quality score independent.
    clean = np.tile(3 * wave, (3, 1)).astype(np.float32)
    monkeypatch.setattr(pipeline.ica, "remove_artifacts", lambda _: clean)
    for i, channels in enumerate(raw.T[:-1]):
        assert pipeline.process_sample(EEGSample(t[i], channels, i)) is None
    with pytest.warns(RuntimeWarning, match=r"Flat.*1") as caught:
        result = pipeline.process_sample(EEGSample(t[-1], raw[:, -1], len(t) - 1))

    assert len(caught) == 1
    assert result is not None and len(seen) == 1 and seen[0] is result
    assert [q.status for q in result.raw_channel_quality] == [
        "in_range",
        "flat",
        "high_amplitude",
    ]
    assert result.quality_score == 1.0
    assert result.feature_vector.shape == (pipeline.feature_extractor.feature_dim,)
