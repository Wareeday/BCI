"""
tests/test_dsp.py
==================
Unit tests for DSP pipeline components.

Tests:
  - Bandpass filter frequency response
  - Notch filter 50Hz attenuation
  - ICA artifact removal
  - ASR cleaning
  - Epoch extraction
  - Feature vector shape and range
  - DSP latency budget (<10ms)
"""

import time
import pytest
import numpy as np
from scipy.signal import welch


class TestFeatureExtractorChannelValidation:
    def test_channel_mismatch_raises(self):
        from dsp.epoch_extraction import Epoch
        from dsp.feature_vector import FeatureExtractor

        extractor = FeatureExtractor(250, 8)
        epoch = Epoch(data=np.random.randn(2, 200), timestamp=0.0, epoch_type="p300")
        with pytest.raises(ValueError, match="channel mismatch"):
            extractor.extract(epoch)

    def test_empty_and_1d_input_raise(self):
        from dsp.epoch_extraction import Epoch
        from dsp.feature_vector import FeatureExtractor

        extractor = FeatureExtractor(250, 8)
        with pytest.raises(ValueError, match="2D"):
            extractor.extract(Epoch(data=np.zeros(200), timestamp=0.0, epoch_type="p300"))
        with pytest.raises(ValueError, match="empty"):
            extractor.extract(
                Epoch(data=np.zeros((8, 0)), timestamp=0.0, epoch_type="p300")
            )

    def test_normal_case_has_advertised_dim(self):
        from dsp.epoch_extraction import Epoch
        from dsp.feature_vector import FeatureExtractor

        extractor = FeatureExtractor(250, 8)
        epoch = Epoch(data=np.random.randn(8, 200), timestamp=0.0, epoch_type="p300")
        assert len(extractor.extract(epoch)) == extractor.feature_dim


class TestBandpassFilter:
    def test_filter_output_shape(self, synthetic_epoch):
        from dsp.bandpass_filter import BandpassFilter
        f = BandpassFilter(low_hz=1.0, high_hz=40.0, sample_rate=250.0)
        out = f.filter(synthetic_epoch)
        assert out.shape == synthetic_epoch.shape

    def test_filter_attenuates_high_frequency(self):
        from dsp.bandpass_filter import BandpassFilter
        f = BandpassFilter(low_hz=1.0, high_hz=40.0, sample_rate=250.0)
        t = np.linspace(0, 0.8, 200)
        # 60 Hz signal should be attenuated
        data = np.tile(np.sin(2 * np.pi * 60 * t), (8, 1)).astype(np.float32)
        out = f.filter(data)
        assert np.std(out) < np.std(data) * 0.1   # >90% attenuation

    def test_filter_passes_alpha(self):
        from dsp.bandpass_filter import BandpassFilter
        f = BandpassFilter(low_hz=1.0, high_hz=40.0, sample_rate=250.0)
        t = np.linspace(0, 0.8, 200)
        # 10 Hz alpha should pass through
        data = np.tile(np.sin(2 * np.pi * 10 * t), (8, 1)).astype(np.float32) * 15.0
        out = f.filter(data)
        assert np.std(out) > 5.0   # signal preserved

    def test_output_dtype(self, synthetic_epoch):
        from dsp.bandpass_filter import BandpassFilter
        f = BandpassFilter()
        out = f.filter(synthetic_epoch)
        assert out.dtype == np.float32


class TestNotchFilter:
    @pytest.mark.parametrize("name, value", [
        ("sample_rate", 0), ("sample_rate", -1), ("sample_rate", np.inf),
        ("quality_factor", 0), ("quality_factor", -2), ("quality_factor", np.nan),
        ("notch_hz", 0), ("notch_hz", -1), ("notch_hz", 125), ("notch_hz", 200),
        ("notch_hz", np.nan), ("sample_rate", np.nan), ("quality_factor", np.inf),
    ])
    def test_invalid_settings_name_the_parameter(self, name, value):
        from dsp.notch_filter import NotchFilter

        with pytest.raises(ValueError, match=name):
            NotchFilter(**{name: value})

    @pytest.mark.parametrize("frequency", [50, 60])
    def test_valid_coefficients(self, frequency):
        from dsp.notch_filter import NotchFilter
        from scipy.signal import iirnotch, tf2sos

        expected = tf2sos(*iirnotch(frequency, 30, 250))
        np.testing.assert_allclose(NotchFilter(frequency).sos, expected)


    def test_notch_attenuates_50hz(self):
        from dsp.notch_filter import NotchFilter
        nf = NotchFilter(notch_hz=50.0, sample_rate=250.0)
        t = np.linspace(0, 0.8, 200)
        data = np.tile(np.sin(2 * np.pi * 50 * t), (8, 1)).astype(np.float32) * 10.0
        out = nf.filter(data)
        assert np.std(out) < np.std(data) * 0.3

    def test_notch_preserves_alpha(self):
        from dsp.notch_filter import NotchFilter
        nf = NotchFilter(notch_hz=50.0, sample_rate=250.0)
        t = np.linspace(0, 0.8, 200)
        data = np.tile(np.sin(2 * np.pi * 10 * t), (8, 1)).astype(np.float32) * 10.0
        out = nf.filter(data)
        assert np.std(out) > 3.0

    def test_output_shape(self, synthetic_epoch):
        from dsp.notch_filter import NotchFilter
        nf = NotchFilter()
        out = nf.filter(synthetic_epoch)
        assert out.shape == synthetic_epoch.shape


class TestASRCleaning:
    @pytest.mark.parametrize("amplitude", [500.0, -500.0])
    def test_removes_high_amplitude_artifact(self, amplitude):
        from dsp.asr_cleaning import ASRCleaning

        asr = ASRCleaning(cutoff=5.0)
        rng = np.random.default_rng(42)
        data = rng.normal(0, 3, (8, 200)).astype(np.float32)
        data[3, 50:70] += amplitude
        original = data.copy()
        expected = data.copy()
        expected[3, 50:70] = np.interp(
            np.arange(50, 70), [49, 70], data[3, [49, 70]]
        )

        cleaned = asr.clean(data)

        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(cleaned, expected)
        assert asr.artifacts_cleaned == 20

    def test_preserves_offset_flat_and_quantized_channels(self):
        from dsp.asr_cleaning import ASRCleaning

        asr = ASRCleaning()
        data = np.full((3, 200), 100.0, dtype=np.float32)
        data[0] += np.sin(np.arange(200))
        data[2, ::4] += 1.0  # Zero MAD despite small, regular variations.
        np.testing.assert_array_equal(asr.clean(data), data)
        assert asr.artifacts_cleaned == 0

    def test_output_shape(self, synthetic_epoch):
        from dsp.asr_cleaning import ASRCleaning
        asr = ASRCleaning()
        out = asr.clean(synthetic_epoch)
        assert out.shape == synthetic_epoch.shape

    def test_clean_data_unchanged(self):
        from dsp.asr_cleaning import ASRCleaning
        asr = ASRCleaning(cutoff=10.0)
        data = np.random.randn(8, 200).astype(np.float32) * 2.0
        cleaned = asr.clean(data)
        assert np.allclose(data, cleaned, atol=1e-5)


class TestEpochExtraction:
    def test_p300_epoch_shape(self, synthetic_epoch):
        from dsp.epoch_extraction import EpochExtractor
        extractor = EpochExtractor(sample_rate=250.0, epoch_type="p300")
        epoch = extractor.extract(synthetic_epoch, timestamp=0.0)
        assert epoch.data.shape == (8, 200)

    def test_baseline_correction_applied(self, synthetic_epoch):
        from dsp.epoch_extraction import EpochExtractor
        extractor = EpochExtractor(sample_rate=250.0, epoch_type="p300")
        epoch = extractor.extract(synthetic_epoch, timestamp=1.0)
        # Baseline period mean should be near zero after correction
        baseline_mean = np.mean(epoch.data[:, :50])
        assert abs(baseline_mean) < 5.0

    def test_label_preserved(self, synthetic_epoch):
        from dsp.epoch_extraction import EpochExtractor
        extractor = EpochExtractor(sample_rate=250.0, epoch_type="p300")
        epoch = extractor.extract(synthetic_epoch, timestamp=0.0, label=2)
        assert epoch.label == 2


class TestFeatureExtractor:
    @pytest.mark.parametrize("shape", [(200,), (8, 0), (0, 200), (8, 1, 200)])
    def test_rejects_empty_or_non_matrix_data(self, shape):
        from dsp.epoch_extraction import Epoch
        from dsp.feature_vector import FeatureExtractor

        with pytest.raises(ValueError, match="channels.*samples"):
            FeatureExtractor().extract(Epoch(np.empty(shape), 0.0, "p300"))

    @pytest.mark.parametrize("channels", [2, 9])
    def test_mismatch_reports_expected_and_observed_channels(self, channels):
        from dsp.epoch_extraction import Epoch
        from dsp.feature_vector import FeatureExtractor

        epoch = Epoch(np.zeros((channels, 200)), 0.0, "p300")
        with pytest.raises(ValueError, match=rf"8 channels.*{channels}"):
            FeatureExtractor(n_channels=8).extract(epoch)
        matching = FeatureExtractor(n_channels=channels)
        assert matching.extract(epoch).shape == (matching.feature_dim,)


    def test_feature_vector_length(self, synthetic_epoch):
        from dsp.feature_vector import FeatureExtractor
        from dsp.epoch_extraction import Epoch
        extractor = FeatureExtractor(sample_rate=250.0, n_channels=8)
        epoch = Epoch(data=synthetic_epoch, timestamp=0.0, epoch_type="p300")
        features = extractor.extract(epoch)
        assert features.shape == (56,)   # 8ch×4bands PSD + 8ch×3 time = 32+24=56

    def test_feature_dtype(self, synthetic_epoch):
        from dsp.feature_vector import FeatureExtractor
        from dsp.epoch_extraction import Epoch
        extractor = FeatureExtractor(sample_rate=250.0, n_channels=8)
        epoch = Epoch(data=synthetic_epoch, timestamp=0.0, epoch_type="p300")
        features = extractor.extract(epoch)
        assert features.dtype == np.float32

    def test_features_finite(self, synthetic_epoch):
        from dsp.feature_vector import FeatureExtractor
        from dsp.epoch_extraction import Epoch
        extractor = FeatureExtractor(sample_rate=250.0, n_channels=8)
        epoch = Epoch(data=synthetic_epoch, timestamp=0.0, epoch_type="p300")
        features = extractor.extract(epoch)
        assert np.all(np.isfinite(features))


class TestDSPLatencyBudget:
    """Critical: DSP pipeline must complete in <10ms."""

    def test_full_pipeline_under_10ms(self, synthetic_epoch):
        from dsp.bandpass_filter import BandpassFilter
        from dsp.notch_filter import NotchFilter
        from dsp.asr_cleaning import ASRCleaning
        from dsp.feature_vector import FeatureExtractor
        from dsp.epoch_extraction import Epoch

        bp = BandpassFilter()
        nf = NotchFilter()
        asr = ASRCleaning()
        fe = FeatureExtractor(sample_rate=250.0, n_channels=8)

        def run_once():
            filtered = bp.filter(synthetic_epoch)
            notched = nf.filter(filtered)
            cleaned = asr.clean(notched)
            epoch_obj = Epoch(data=cleaned, timestamp=0.0, epoch_type="p300")
            return fe.extract(epoch_obj)

        # Warm up first so imports, filter setup and first-call costs
        # do not land in the measured samples.
        for _ in range(10):
            run_once()

        latencies = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = run_once()
            latencies.append((time.perf_counter() - t0) * 1000)

        median_ms = np.median(latencies)
        p95_ms = np.percentile(latencies, 95)
        # Median, not mean, so one scheduler hiccup on a shared CI
        # runner does not fail the budget. The p95 check still catches
        # a pipeline that is slow most of the time.
        # Allow 6ms for compute (acquisition 4ms is hardware, not measured here)
        assert median_ms < 6.0, f"DSP median={median_ms:.2f}ms exceeds 6ms budget"
        assert p95_ms < 9.0, f"DSP p95={p95_ms:.2f}ms exceeds 9ms budget"


class TestDSPPipelineValidation:
    """Validate DSPPipeline constructor arguments upfront."""

    @pytest.mark.parametrize("bad_epoch_type", ["p30", "motor", "", "unknown"])
    def test_rejects_unknown_epoch_type_with_valid_values(self, bad_epoch_type):
        from dsp.pipeline import DSPPipeline

        with pytest.raises(ValueError) as exc_info:
            DSPPipeline(n_channels=8, epoch_type=bad_epoch_type)

        msg = str(exc_info.value)
        assert "p300" in msg
        assert "motor_imagery" in msg

    @pytest.mark.parametrize("bad_channels", [0, -1, -8, 1.5, True])
    def test_rejects_non_positive_or_non_int_n_channels(self, bad_channels):
        from dsp.pipeline import DSPPipeline

        with pytest.raises(ValueError, match="n_channels"):
            DSPPipeline(n_channels=bad_channels, epoch_type="p300")