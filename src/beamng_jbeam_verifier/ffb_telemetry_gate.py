"""Sim-racing Force-Feedback (FFB) and tire telemetry diagnostic analyzer.

Evaluates steering torque, tire slip, and suspension load time-series (aligned with
BeamNGpy's ``Electrics``, ``AdvancedIMU``, and ``Mesh`` physics-stepped telemetry
conventions) for:

1. FFB saturation / clipping ratio (``|torque| >= 0.98 * limit``)
2. Sustained contiguous clipping streaks (loss of mid-corner self-aligning torque detail)
3. High-frequency oscillation energy ratio above a configurable Hz cutoff via Hann-windowed
   FFT (wheel rattle, curb chatter, or solver jitter)
4. Non-physical single-tick impulse spikes via ``|d(torque)/dt|``
5. Tire-slip and suspension-force context alongside clipping diagnostics
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Severity = Literal["ERROR", "WARNING", "INFO"]

REQUIRED_TELEMETRY_FIELDS: tuple[str, ...] = (
    "time_s",
    "steering_torque_nm",
    "ffb_clip_limit_nm",
    "wheel_slip_ratio",
    "suspension_force_n",
)


class TelemetryLoadError(ValueError):
    """Raised when telemetry JSON/CSV input cannot be parsed into valid numeric series."""


@dataclass(frozen=True)
class FFBTelemetrySeries:
    """Typed columnar time-series container for FFB and tire telemetry."""

    source: str
    time_s: NDArray[np.float64]
    steering_torque_nm: NDArray[np.float64]
    ffb_clip_limit_nm: NDArray[np.float64]
    wheel_slip_ratio: NDArray[np.float64]
    suspension_force_n: NDArray[np.float64]


@dataclass(frozen=True)
class FFBGateConfig:
    """Diagnostic thresholds for the FFB telemetry gate."""

    clip_threshold_ratio: float = 0.98
    max_clipping_ratio: float = 0.05
    max_clipping_streak_s: float = 0.25
    hf_cutoff_hz: float = 35.0
    max_hf_energy_ratio: float = 0.20
    max_torque_slew_nm_per_s: float = 500.0
    high_slip_threshold: float = 0.20


@dataclass(frozen=True)
class FFBDiagnosticFinding:
    """A single diagnostic finding from FFB telemetry inspection."""

    code: str
    severity: Severity
    message: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert finding to a JSON-serializable dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class FFBReport:
    """Complete Force-Feedback and tire telemetry audit report."""

    source: str
    passed: bool
    sample_count: int
    duration_s: float
    sample_rate_hz: float
    clipping_ratio: float
    clipped_sample_count: int
    max_clipping_streak_samples: int
    max_clipping_streak_s: float
    hf_cutoff_hz: float
    high_freq_energy_ratio: float
    peak_high_freq_hz: float | None
    max_torque_slew_nm_per_s: float
    impulse_spike_count: int
    worst_spike_time_s: float | None
    peak_abs_torque_nm: float
    peak_abs_slip_ratio: float
    clipping_during_high_slip_ratio: float
    peak_abs_suspension_force_n: float
    findings: tuple[FFBDiagnosticFinding, ...]

    @property
    def error_count(self) -> int:
        """Number of ERROR-severity findings."""
        return sum(1 for item in self.findings if item.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        """Number of WARNING-severity findings."""
        return sum(1 for item in self.findings if item.severity == "WARNING")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the FFB audit report into a JSON-ready dictionary."""
        return {
            "gate": "ffb_telemetry",
            "source": self.source,
            "status": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "summary": {
                "sample_count": self.sample_count,
                "duration_s": self.duration_s,
                "sample_rate_hz": self.sample_rate_hz,
                "error_count": self.error_count,
                "warning_count": self.warning_count,
                "clipping_ratio": self.clipping_ratio,
                "clipped_sample_count": self.clipped_sample_count,
                "max_clipping_streak_samples": self.max_clipping_streak_samples,
                "max_clipping_streak_s": self.max_clipping_streak_s,
                "hf_cutoff_hz": self.hf_cutoff_hz,
                "high_freq_energy_ratio": self.high_freq_energy_ratio,
                "peak_high_freq_hz": self.peak_high_freq_hz,
                "max_torque_slew_nm_per_s": self.max_torque_slew_nm_per_s,
                "impulse_spike_count": self.impulse_spike_count,
                "worst_spike_time_s": self.worst_spike_time_s,
                "peak_abs_torque_nm": self.peak_abs_torque_nm,
                "peak_abs_slip_ratio": self.peak_abs_slip_ratio,
                "clipping_during_high_slip_ratio": self.clipping_during_high_slip_ratio,
                "peak_abs_suspension_force_n": self.peak_abs_suspension_force_n,
            },
            "findings": [item.to_dict() for item in self.findings],
        }

    def to_markdown(self) -> str:
        """Render a concise Markdown diagnostic report."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"# FFB and Tire Telemetry Audit: {status}",
            "",
            f"- Source: `{self.source}`",
            (
                f"- Samples: `{self.sample_count}` over `{self.duration_s:.3f} s` "
                f"(`{self.sample_rate_hz:.1f} Hz`)"
            ),
            f"- Findings: `{self.error_count}` errors, `{self.warning_count}` warnings",
            "",
            "## Telemetry Metrics",
            "",
            "| Metric | Observed |",
            "| :--- | ---: |",
            (
                f"| FFB clipping ratio | `{self.clipping_ratio * 100.0:.2f}%` "
                f"({self.clipped_sample_count} samples) |"
            ),
            (
                f"| Longest clipping streak | `{self.max_clipping_streak_s:.4f} s` "
                f"({self.max_clipping_streak_samples} samples) |"
            ),
            (
                f"| High-frequency energy ratio (> {self.hf_cutoff_hz:.1f} Hz) | "
                f"`{self.high_freq_energy_ratio * 100.0:.2f}%` |"
            ),
            (
                f"| Peak steering torque slew (`|dT/dt|`) | "
                f"`{self.max_torque_slew_nm_per_s:.1f} Nm/s` ({self.impulse_spike_count} spikes) |"
            ),
            f"| Peak absolute steering torque | `{self.peak_abs_torque_nm:.2f} Nm` |",
            f"| Peak absolute wheel slip ratio | `{self.peak_abs_slip_ratio:.3f}` |",
            f"| Peak absolute suspension force | `{self.peak_abs_suspension_force_n:.1f} N` |",
        ]
        if self.peak_high_freq_hz is not None:
            lines.append(f"| Dominant high-frequency peak | `{self.peak_high_freq_hz:.1f} Hz` |")

        if self.findings:
            lines.extend(["", "## Findings", ""])
            for finding in self.findings:
                lines.append(f"- **[{finding.severity}] `{finding.code}`**: {finding.message}")
        else:
            lines.extend(
                ["", "## Findings", "", "- No FFB clipping, rattle, or impulse anomalies detected."]
            )

        return "\n".join(lines) + "\n"


def _to_float_array(
    values: Any, *, field_name: str, expected_len: int | None = None
) -> NDArray[np.float64]:
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        if expected_len is None:
            raise TelemetryLoadError(f"Scalar field '{field_name}' requires a known series length")
        return np.full(expected_len, float(values), dtype=np.float64)
    if not isinstance(values, list):
        raise TelemetryLoadError(f"Field '{field_name}' must be a list of numbers")
    try:
        arr = np.array([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TelemetryLoadError(f"Non-numeric entry in telemetry field '{field_name}'") from exc
    if expected_len is not None and arr.shape[0] != expected_len:
        raise TelemetryLoadError(
            f"Telemetry field '{field_name}' has length {arr.shape[0]}, expected {expected_len}"
        )
    return arr


def load_ffb_telemetry_from_dict(payload: Any, *, source: str = "<memory>") -> FFBTelemetrySeries:
    """Parse FFB telemetry from a list of sample dicts or a columnar dict."""
    if isinstance(payload, list):
        if not payload:
            raise TelemetryLoadError("Telemetry sample list is empty")
        columns: dict[str, list[Any]] = {name: [] for name in REQUIRED_TELEMETRY_FIELDS}
        for idx, row in enumerate(payload):
            if not isinstance(row, dict):
                raise TelemetryLoadError(f"Telemetry row {idx} must be a JSON object")
            for name in REQUIRED_TELEMETRY_FIELDS:
                if name not in row:
                    raise TelemetryLoadError(f"Telemetry row {idx} missing required key '{name}'")
                columns[name].append(row[name])
        n = len(payload)
        return FFBTelemetrySeries(
            source=source,
            time_s=_to_float_array(columns["time_s"], field_name="time_s", expected_len=n),
            steering_torque_nm=_to_float_array(
                columns["steering_torque_nm"], field_name="steering_torque_nm", expected_len=n
            ),
            ffb_clip_limit_nm=_to_float_array(
                columns["ffb_clip_limit_nm"], field_name="ffb_clip_limit_nm", expected_len=n
            ),
            wheel_slip_ratio=_to_float_array(
                columns["wheel_slip_ratio"], field_name="wheel_slip_ratio", expected_len=n
            ),
            suspension_force_n=_to_float_array(
                columns["suspension_force_n"], field_name="suspension_force_n", expected_len=n
            ),
        )

    if isinstance(payload, dict):
        if "samples" in payload and isinstance(payload["samples"], list):
            return load_ffb_telemetry_from_dict(payload["samples"], source=source)
        for name in REQUIRED_TELEMETRY_FIELDS:
            if name not in payload:
                raise TelemetryLoadError(f"Columnar telemetry missing required field '{name}'")
        time_arr = _to_float_array(payload["time_s"], field_name="time_s")
        n = int(time_arr.shape[0])
        return FFBTelemetrySeries(
            source=source,
            time_s=time_arr,
            steering_torque_nm=_to_float_array(
                payload["steering_torque_nm"], field_name="steering_torque_nm", expected_len=n
            ),
            ffb_clip_limit_nm=_to_float_array(
                payload["ffb_clip_limit_nm"], field_name="ffb_clip_limit_nm", expected_len=n
            ),
            wheel_slip_ratio=_to_float_array(
                payload["wheel_slip_ratio"], field_name="wheel_slip_ratio", expected_len=n
            ),
            suspension_force_n=_to_float_array(
                payload["suspension_force_n"], field_name="suspension_force_n", expected_len=n
            ),
        )

    raise TelemetryLoadError("Telemetry JSON must be a list of records or a columnar dict")


def load_ffb_telemetry_file(path: str | Path) -> FFBTelemetrySeries:
    """Load FFB telemetry from a ``.json`` or ``.csv`` file."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise TelemetryLoadError(f"CSV file '{file_path}' has no header row")
            missing = [f for f in REQUIRED_TELEMETRY_FIELDS if f not in reader.fieldnames]
            if missing:
                raise TelemetryLoadError(
                    f"CSV file '{file_path}' missing required columns: {', '.join(missing)}"
                )
            rows = list(reader)
        return load_ffb_telemetry_from_dict(rows, source=str(file_path))

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TelemetryLoadError(f"Invalid telemetry JSON in '{file_path}': {exc.msg}") from exc
    return load_ffb_telemetry_from_dict(payload, source=str(file_path))


def _longest_true_streak(
    mask: NDArray[np.bool_], time_s: NDArray[np.float64], median_dt: float
) -> tuple[int, float]:
    max_len = 0
    max_dur = 0.0
    start: int | None = None
    n = int(mask.shape[0])

    for i in range(n):
        if bool(mask[i]):
            if start is None:
                start = i
        elif start is not None:
            length = i - start
            dur = float(time_s[i - 1] - time_s[start]) + median_dt if length > 1 else median_dt
            if length > max_len:
                max_len = length
            if dur > max_dur:
                max_dur = dur
            start = None

    if start is not None:
        length = n - start
        dur = float(time_s[n - 1] - time_s[start]) + median_dt if length > 1 else median_dt
        if length > max_len:
            max_len = length
        if dur > max_dur:
            max_dur = dur

    return max_len, max_dur


def analyze_ffb_telemetry(
    series: FFBTelemetrySeries,
    config: FFBGateConfig | None = None,
) -> FFBReport:
    """Analyze sim-racing FFB and tire telemetry for clipping, rattle, and impulse spikes."""
    cfg = config or FFBGateConfig()
    findings: list[FFBDiagnosticFinding] = []

    n = int(series.time_s.shape[0])
    if n < 8:
        findings.append(
            FFBDiagnosticFinding(
                code="INSUFFICIENT_SAMPLES",
                severity="ERROR",
                message=(
                    f"Telemetry series has {n} samples; "
                    "at least 8 samples are required for spectral analysis."
                ),
            )
        )
        return FFBReport(
            source=series.source,
            passed=False,
            sample_count=n,
            duration_s=0.0,
            sample_rate_hz=0.0,
            clipping_ratio=0.0,
            clipped_sample_count=0,
            max_clipping_streak_samples=0,
            max_clipping_streak_s=0.0,
            hf_cutoff_hz=cfg.hf_cutoff_hz,
            high_freq_energy_ratio=0.0,
            peak_high_freq_hz=None,
            max_torque_slew_nm_per_s=0.0,
            impulse_spike_count=0,
            worst_spike_time_s=None,
            peak_abs_torque_nm=0.0,
            peak_abs_slip_ratio=0.0,
            clipping_during_high_slip_ratio=0.0,
            peak_abs_suspension_force_n=0.0,
            findings=tuple(findings),
        )

    channels: dict[str, NDArray[np.float64]] = {
        "time_s": series.time_s,
        "steering_torque_nm": series.steering_torque_nm,
        "ffb_clip_limit_nm": series.ffb_clip_limit_nm,
        "wheel_slip_ratio": series.wheel_slip_ratio,
        "suspension_force_n": series.suspension_force_n,
    }
    for name, arr in channels.items():
        if not bool(np.all(np.isfinite(arr))):
            bad_count = int(np.sum(~np.isfinite(arr)))
            findings.append(
                FFBDiagnosticFinding(
                    code="NON_FINITE_TELEMETRY",
                    severity="ERROR",
                    message=f"Channel '{name}' contains {bad_count} non-finite (NaN/Inf) value(s).",
                    metrics={"non_finite_count": float(bad_count)},
                )
            )

    if findings:
        return FFBReport(
            source=series.source,
            passed=False,
            sample_count=n,
            duration_s=0.0,
            sample_rate_hz=0.0,
            clipping_ratio=0.0,
            clipped_sample_count=0,
            max_clipping_streak_samples=0,
            max_clipping_streak_s=0.0,
            hf_cutoff_hz=cfg.hf_cutoff_hz,
            high_freq_energy_ratio=0.0,
            peak_high_freq_hz=None,
            max_torque_slew_nm_per_s=0.0,
            impulse_spike_count=0,
            worst_spike_time_s=None,
            peak_abs_torque_nm=0.0,
            peak_abs_slip_ratio=0.0,
            clipping_during_high_slip_ratio=0.0,
            peak_abs_suspension_force_n=0.0,
            findings=tuple(findings),
        )

    dts = np.diff(series.time_s)
    if bool(np.any(dts <= 0.0)):
        findings.append(
            FFBDiagnosticFinding(
                code="NON_MONOTONIC_TIME",
                severity="ERROR",
                message="Timestamps in 'time_s' must be strictly increasing.",
            )
        )
        return FFBReport(
            source=series.source,
            passed=False,
            sample_count=n,
            duration_s=float(series.time_s[-1] - series.time_s[0]),
            sample_rate_hz=0.0,
            clipping_ratio=0.0,
            clipped_sample_count=0,
            max_clipping_streak_samples=0,
            max_clipping_streak_s=0.0,
            hf_cutoff_hz=cfg.hf_cutoff_hz,
            high_freq_energy_ratio=0.0,
            peak_high_freq_hz=None,
            max_torque_slew_nm_per_s=0.0,
            impulse_spike_count=0,
            worst_spike_time_s=None,
            peak_abs_torque_nm=float(np.max(np.abs(series.steering_torque_nm))),
            peak_abs_slip_ratio=float(np.max(np.abs(series.wheel_slip_ratio))),
            clipping_during_high_slip_ratio=0.0,
            peak_abs_suspension_force_n=float(np.max(np.abs(series.suspension_force_n))),
            findings=tuple(findings),
        )

    if bool(np.any(series.ffb_clip_limit_nm <= 0.0)):
        findings.append(
            FFBDiagnosticFinding(
                code="INVALID_CLIP_LIMIT",
                severity="ERROR",
                message="Channel 'ffb_clip_limit_nm' must be strictly positive at every sample.",
            )
        )

    median_dt = float(np.median(dts))
    sample_rate_hz = 1.0 / median_dt
    duration_s = float(series.time_s[-1] - series.time_s[0])

    abs_torque = np.abs(series.steering_torque_nm)
    peak_abs_torque = float(np.max(abs_torque))
    peak_abs_slip = float(np.max(np.abs(series.wheel_slip_ratio)))
    peak_abs_susp = float(np.max(np.abs(series.suspension_force_n)))

    # 1. Clipping ratio and sustained clipping streaks
    safe_limit = np.maximum(series.ffb_clip_limit_nm, 1e-12)
    clipped_mask = abs_torque >= (cfg.clip_threshold_ratio * safe_limit)
    clipped_count = int(np.sum(clipped_mask))
    clipping_ratio = clipped_count / float(n)
    max_streak_samples, max_streak_s = _longest_true_streak(clipped_mask, series.time_s, median_dt)

    if clipping_ratio > cfg.max_clipping_ratio:
        findings.append(
            FFBDiagnosticFinding(
                code="FFB_CLIPPING_RATIO_EXCEEDED",
                severity="ERROR",
                message=(
                    f"Steering torque saturates >= {cfg.clip_threshold_ratio * 100.0:.0f}% "
                    f"of clip limit for {clipping_ratio * 100.0:.2f}% of samples "
                    f"(limit <= {cfg.max_clipping_ratio * 100.0:.1f}%)."
                ),
                metrics={
                    "clipping_ratio": clipping_ratio,
                    "clipped_sample_count": float(clipped_count),
                },
            )
        )

    if max_streak_s > cfg.max_clipping_streak_s:
        findings.append(
            FFBDiagnosticFinding(
                code="FFB_SUSTAINED_CLIPPING_STREAK",
                severity="ERROR",
                message=(
                    f"Sustained FFB clipping lasted {max_streak_s:.3f} s "
                    f"({max_streak_samples} samples), "
                    f"exceeding {cfg.max_clipping_streak_s:.3f} s limit."
                ),
                metrics={
                    "max_clipping_streak_s": max_streak_s,
                    "max_clipping_streak_samples": float(max_streak_samples),
                },
            )
        )

    # Contextual check: clipping during high tire slip
    high_slip_mask = np.abs(series.wheel_slip_ratio) >= cfg.high_slip_threshold
    high_slip_count = int(np.sum(high_slip_mask))
    clipping_during_high_slip = (
        float(np.sum(clipped_mask & high_slip_mask)) / float(high_slip_count)
        if high_slip_count > 0
        else 0.0
    )
    if clipping_during_high_slip > cfg.max_clipping_ratio and high_slip_count > 0:
        findings.append(
            FFBDiagnosticFinding(
                code="CLIPPING_DURING_HIGH_SLIP",
                severity="WARNING",
                message=(
                    f"FFB is clipped during {clipping_during_high_slip * 100.0:.1f}% of high-slip "
                    f"(|slip| >= {cfg.high_slip_threshold:.2f}) samples, "
                    "masking tire saturation drop-off."
                ),
                metrics={"clipping_during_high_slip_ratio": clipping_during_high_slip},
            )
        )

    # 2. High-frequency oscillation energy ratio (wheel rattle / solver jitter)
    centered = series.steering_torque_nm - float(np.mean(series.steering_torque_nm))
    window = np.hanning(n)
    spectrum = np.fft.rfft(centered * window)
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(n, d=median_dt)

    nyquist_hz = 0.5 * sample_rate_hz
    non_dc_mask = freqs > 0.0
    total_dynamic_power = float(np.sum(power[non_dc_mask]))
    hf_energy_ratio = 0.0
    peak_hf_hz: float | None = None

    if nyquist_hz <= cfg.hf_cutoff_hz:
        findings.append(
            FFBDiagnosticFinding(
                code="LOW_SAMPLE_RATE_FOR_HF_CHECK",
                severity="WARNING",
                message=(
                    f"Telemetry Nyquist frequency ({nyquist_hz:.1f} Hz) is at or below "
                    f"hf_cutoff_hz ({cfg.hf_cutoff_hz:.1f} Hz); "
                    "high-frequency rattle band cannot be resolved."
                ),
                metrics={"sample_rate_hz": sample_rate_hz, "nyquist_hz": nyquist_hz},
            )
        )
    elif total_dynamic_power > 0.0:
        hf_mask = freqs > cfg.hf_cutoff_hz
        hf_power = power[hf_mask]
        hf_freqs = freqs[hf_mask]
        if hf_power.size > 0:
            hf_energy_ratio = float(np.sum(hf_power)) / total_dynamic_power
            peak_idx = int(np.argmax(hf_power))
            if float(hf_power[peak_idx]) > 0.0:
                peak_hf_hz = float(hf_freqs[peak_idx])

    if hf_energy_ratio > cfg.max_hf_energy_ratio:
        peak_note = f" (peak at {peak_hf_hz:.1f} Hz)" if peak_hf_hz is not None else ""
        findings.append(
            FFBDiagnosticFinding(
                code="FFB_HIGH_FREQ_OSCILLATION",
                severity="ERROR",
                message=(
                    f"High-frequency steering torque energy above {cfg.hf_cutoff_hz:.1f} Hz is "
                    f"{hf_energy_ratio * 100.0:.2f}%{peak_note}, "
                    f"exceeding {cfg.max_hf_energy_ratio * 100.0:.1f}% limit."
                ),
                metrics={
                    "high_freq_energy_ratio": hf_energy_ratio,
                    "hf_cutoff_hz": cfg.hf_cutoff_hz,
                    **({"peak_high_freq_hz": peak_hf_hz} if peak_hf_hz is not None else {}),
                },
            )
        )

    # 3. Non-physical single-tick impulse spikes (|d(torque)/dt|)
    torque_slew = np.abs(np.diff(series.steering_torque_nm) / dts)
    max_slew = float(np.max(torque_slew))
    spike_indices = np.flatnonzero(torque_slew > cfg.max_torque_slew_nm_per_s)
    spike_count = int(spike_indices.size)
    worst_spike_time: float | None = None
    if spike_count > 0:
        worst_idx = int(np.argmax(torque_slew))
        worst_spike_time = float(series.time_s[worst_idx + 1])
        findings.append(
            FFBDiagnosticFinding(
                code="FFB_IMPULSE_SPIKE",
                severity="ERROR",
                message=(
                    f"Detected {spike_count} non-physical steering torque impulse spike(s) "
                    f"exceeding {cfg.max_torque_slew_nm_per_s:.1f} Nm/s; "
                    f"peak |dT/dt|={max_slew:.1f} Nm/s at t={worst_spike_time:.4f} s."
                ),
                metrics={
                    "max_torque_slew_nm_per_s": max_slew,
                    "impulse_spike_count": float(spike_count),
                    "worst_spike_time_s": worst_spike_time,
                },
            )
        )

    passed = not any(item.severity == "ERROR" for item in findings)
    return FFBReport(
        source=series.source,
        passed=passed,
        sample_count=n,
        duration_s=duration_s,
        sample_rate_hz=sample_rate_hz,
        clipping_ratio=clipping_ratio,
        clipped_sample_count=clipped_count,
        max_clipping_streak_samples=max_streak_samples,
        max_clipping_streak_s=max_streak_s,
        hf_cutoff_hz=cfg.hf_cutoff_hz,
        high_freq_energy_ratio=hf_energy_ratio,
        peak_high_freq_hz=peak_hf_hz,
        max_torque_slew_nm_per_s=max_slew,
        impulse_spike_count=spike_count,
        worst_spike_time_s=worst_spike_time,
        peak_abs_torque_nm=peak_abs_torque,
        peak_abs_slip_ratio=peak_abs_slip,
        clipping_during_high_slip_ratio=clipping_during_high_slip,
        peak_abs_suspension_force_n=peak_abs_susp,
        findings=tuple(findings),
    )
