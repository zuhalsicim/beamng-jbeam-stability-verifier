"""Tests for the sim-racing Force-Feedback (FFB) and tire telemetry gate."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from beamng_jbeam_verifier.ffb_telemetry_gate import (
    FFBGateConfig,
    FFBTelemetrySeries,
    TelemetryLoadError,
    analyze_ffb_telemetry,
    load_ffb_telemetry_file,
    load_ffb_telemetry_from_dict,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
ADV_DIR = FIXTURES_DIR / "adversarial"


def _make_clean_series(n: int = 800, fs: float = 200.0) -> FFBTelemetrySeries:
    t = np.arange(n, dtype=np.float64) / fs
    torque = 5.0 * np.sin(2.0 * np.pi * 0.5 * t) + 0.3 * np.sin(2.0 * np.pi * 6.0 * t)
    limit = np.full(n, 10.0, dtype=np.float64)
    slip = 0.05 + 0.06 * np.abs(np.sin(2.0 * np.pi * 0.5 * t))
    susp = 3800.0 + 500.0 * np.sin(2.0 * np.pi * 0.5 * t)
    return FFBTelemetrySeries(
        source="<synthetic>",
        time_s=t,
        steering_torque_nm=torque,
        ffb_clip_limit_nm=limit,
        wheel_slip_ratio=slip,
        suspension_force_n=susp,
    )


def test_clean_ffb_lap_fixture_passes_with_zero_findings() -> None:
    series = load_ffb_telemetry_file(FIXTURES_DIR / "clean_ffb_lap.json")
    report = analyze_ffb_telemetry(series)

    assert report.passed is True
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.clipping_ratio == pytest.approx(0.0)
    assert report.max_clipping_streak_samples == 0
    assert report.high_freq_energy_ratio < 0.01
    assert report.impulse_spike_count == 0


def test_faulty_ffb_fixture_catches_clipping_rattle_and_spike() -> None:
    series = load_ffb_telemetry_file(ADV_DIR / "faulty_ffb_clipping_rattle_spike.json")
    report = analyze_ffb_telemetry(series)

    assert report.passed is False
    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    warning_codes = {f.code for f in report.findings if f.severity == "WARNING"}

    assert error_codes == {
        "FFB_CLIPPING_RATIO_EXCEEDED",
        "FFB_SUSTAINED_CLIPPING_STREAK",
        "FFB_HIGH_FREQ_OSCILLATION",
        "FFB_IMPULSE_SPIKE",
    }
    assert "CLIPPING_DURING_HIGH_SLIP" in warning_codes
    assert report.peak_high_freq_hz == pytest.approx(65.0, abs=0.5)
    assert report.clipping_ratio > 0.05
    assert report.max_clipping_streak_s > 0.25


def test_isolated_high_frequency_rattle_only() -> None:
    base = _make_clean_series()
    # Add 55 Hz rattle while keeping amplitude and slew within clip/slew thresholds
    t = base.time_s
    rattle_torque = 1.5 * np.sin(2.0 * np.pi * 0.5 * t) + 1.2 * np.sin(2.0 * np.pi * 55.0 * t)
    series = FFBTelemetrySeries(
        source="<rattle>",
        time_s=t,
        steering_torque_nm=rattle_torque,
        ffb_clip_limit_nm=base.ffb_clip_limit_nm,
        wheel_slip_ratio=base.wheel_slip_ratio,
        suspension_force_n=base.suspension_force_n,
    )
    report = analyze_ffb_telemetry(series, FFBGateConfig(max_torque_slew_nm_per_s=1000.0))
    assert report.passed is False
    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert error_codes == {"FFB_HIGH_FREQ_OSCILLATION"}
    assert report.peak_high_freq_hz == pytest.approx(55.0, abs=0.5)


def test_isolated_single_tick_impulse_spike_only() -> None:
    base = _make_clean_series()
    torque = base.steering_torque_nm.copy()
    torque[400] += 6.0  # +6 Nm in 5 ms => 1200 Nm/s spike without hitting 10 Nm clip
    series = FFBTelemetrySeries(
        source="<spike>",
        time_s=base.time_s,
        steering_torque_nm=torque,
        ffb_clip_limit_nm=base.ffb_clip_limit_nm,
        wheel_slip_ratio=base.wheel_slip_ratio,
        suspension_force_n=base.suspension_force_n,
    )
    report = analyze_ffb_telemetry(series)
    assert report.passed is False
    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert error_codes == {"FFB_IMPULSE_SPIKE"}
    assert report.impulse_spike_count >= 1
    assert report.worst_spike_time_s is not None


def test_csv_and_record_list_loaders(tmp_path: Path) -> None:
    base = _make_clean_series(n=40, fs=200.0)
    csv_path = tmp_path / "lap.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "time_s",
                "steering_torque_nm",
                "ffb_clip_limit_nm",
                "wheel_slip_ratio",
                "suspension_force_n",
            ],
        )
        writer.writeheader()
        for i in range(40):
            writer.writerow(
                {
                    "time_s": base.time_s[i],
                    "steering_torque_nm": base.steering_torque_nm[i],
                    "ffb_clip_limit_nm": base.ffb_clip_limit_nm[i],
                    "wheel_slip_ratio": base.wheel_slip_ratio[i],
                    "suspension_force_n": base.suspension_force_n[i],
                }
            )

    loaded = load_ffb_telemetry_file(csv_path)
    report = analyze_ffb_telemetry(loaded)
    assert report.passed is True
    assert report.sample_count == 40

    # Scalar clip limit in columnar dict
    col = load_ffb_telemetry_from_dict(
        {
            "time_s": base.time_s.tolist(),
            "steering_torque_nm": base.steering_torque_nm.tolist(),
            "ffb_clip_limit_nm": 10.0,
            "wheel_slip_ratio": base.wheel_slip_ratio.tolist(),
            "suspension_force_n": base.suspension_force_n.tolist(),
        }
    )
    assert analyze_ffb_telemetry(col).passed is True


def test_invalid_telemetry_guards() -> None:
    base = _make_clean_series(n=20, fs=200.0)

    # Non-finite value
    bad_torque = base.steering_torque_nm.copy()
    bad_torque[5] = float("nan")
    nan_report = analyze_ffb_telemetry(
        FFBTelemetrySeries(
            source="<nan>",
            time_s=base.time_s,
            steering_torque_nm=bad_torque,
            ffb_clip_limit_nm=base.ffb_clip_limit_nm,
            wheel_slip_ratio=base.wheel_slip_ratio,
            suspension_force_n=base.suspension_force_n,
        )
    )
    assert nan_report.passed is False
    assert any(f.code == "NON_FINITE_TELEMETRY" for f in nan_report.findings)

    # Non-monotonic timestamps
    bad_time = base.time_s.copy()
    bad_time[10] = bad_time[9]
    mono_report = analyze_ffb_telemetry(
        FFBTelemetrySeries(
            source="<nonmono>",
            time_s=bad_time,
            steering_torque_nm=base.steering_torque_nm,
            ffb_clip_limit_nm=base.ffb_clip_limit_nm,
            wheel_slip_ratio=base.wheel_slip_ratio,
            suspension_force_n=base.suspension_force_n,
        )
    )
    assert mono_report.passed is False
    assert any(f.code == "NON_MONOTONIC_TIME" for f in mono_report.findings)

    # Insufficient samples
    short_report = analyze_ffb_telemetry(
        FFBTelemetrySeries(
            source="<short>",
            time_s=base.time_s[:4],
            steering_torque_nm=base.steering_torque_nm[:4],
            ffb_clip_limit_nm=base.ffb_clip_limit_nm[:4],
            wheel_slip_ratio=base.wheel_slip_ratio[:4],
            suspension_force_n=base.suspension_force_n[:4],
        )
    )
    assert short_report.passed is False
    assert any(f.code == "INSUFFICIENT_SAMPLES" for f in short_report.findings)

    # Missing required field raises TelemetryLoadError
    with pytest.raises(TelemetryLoadError, match="missing required"):
        load_ffb_telemetry_from_dict({"time_s": [0.0, 0.01]})
