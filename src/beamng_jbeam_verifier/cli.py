"""Command-line interface (``jbeam-verify``) for JBeam stability and FFB telemetry audits."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .ffb_telemetry_gate import (
    FFBGateConfig,
    TelemetryLoadError,
    analyze_ffb_telemetry,
    load_ffb_telemetry_file,
)
from .jbeam_parser import JBeamParseError, parse_jbeam_file, parse_jbeam_files
from .stability_gate import BEAMNG_PHYSICS_HZ, StabilityConfig, analyze_jbeam_stability


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Report format printed to stdout (default: markdown).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write the structured JSON report.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional file path to write the Markdown report.",
    )


def _add_jbeam_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--physics-hz",
        type=float,
        default=BEAMNG_PHYSICS_HZ,
        help="Physics integration frequency in Hz (default: 2000.0).",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=0.85,
        help="Target safety fraction of exact stability boundary for ceilings (default: 0.85).",
    )
    parser.add_argument(
        "--strict-optional",
        action="store_true",
        help="Treat missing node references on optional:true beams as errors.",
    )
    parser.add_argument(
        "--no-modal-3d",
        action="store_true",
        help="Skip exact 3D stiffness matrix eigenproblem check.",
    )


def _add_ffb_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--clip-threshold",
        type=float,
        default=0.98,
        help="Fraction of ffb_clip_limit_nm counted as clipping (default: 0.98).",
    )
    parser.add_argument(
        "--max-clip-ratio",
        type=float,
        default=0.05,
        help="Maximum allowed fraction of clipped samples (default: 0.05).",
    )
    parser.add_argument(
        "--max-clip-streak",
        type=float,
        default=0.25,
        help="Maximum allowed sustained clipping duration in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--hf-cutoff-hz",
        type=float,
        default=35.0,
        help="Frequency cutoff in Hz for wheel rattle / oscillation energy (default: 35.0).",
    )
    parser.add_argument(
        "--max-hf-ratio",
        type=float,
        default=0.20,
        help=(
            "Maximum allowed fraction of steering torque energy above hf-cutoff-hz (default: 0.20)."
        ),
    )
    parser.add_argument(
        "--max-slew",
        type=float,
        default=500.0,
        help="Maximum allowed steering torque slew rate |dT/dt| in Nm/s (default: 500.0).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the ``jbeam-verify`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="jbeam-verify",
        description=(
            "Verify BeamNG JBeam 2000 Hz explicit spring-damper stability and FFB telemetry."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    jbeam_cmd = subparsers.add_parser(
        "jbeam",
        help="Audit one or more JBeam files for 2000 Hz explicit spring-damper stability.",
    )
    jbeam_cmd.add_argument("files", nargs="+", type=Path, help="Path(s) to .jbeam file(s).")
    _add_jbeam_config_args(jbeam_cmd)
    _add_output_args(jbeam_cmd)

    ffb_cmd = subparsers.add_parser(
        "ffb",
        help=(
            "Audit steering FFB and tire telemetry (.json or .csv) for clipping, rattle, "
            "and spikes."
        ),
    )
    ffb_cmd.add_argument("file", type=Path, help="Path to telemetry .json or .csv file.")
    _add_ffb_config_args(ffb_cmd)
    _add_output_args(ffb_cmd)

    audit_cmd = subparsers.add_parser(
        "audit",
        help="Run both JBeam stability and FFB telemetry gates and emit a combined report.",
    )
    audit_cmd.add_argument(
        "--jbeam",
        nargs="+",
        type=Path,
        required=True,
        help="Path(s) to .jbeam file(s).",
    )
    audit_cmd.add_argument(
        "--ffb",
        type=Path,
        required=True,
        help="Path to FFB telemetry .json or .csv file.",
    )
    _add_jbeam_config_args(audit_cmd)
    _add_ffb_config_args(audit_cmd)
    _add_output_args(audit_cmd)

    return parser


def _emit_reports(
    *,
    payload: dict[str, Any],
    markdown: str,
    fmt: str,
    json_out: Path | None,
    md_out: Path | None,
) -> None:
    json_text = json.dumps(payload, indent=2) + "\n"
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json_text, encoding="utf-8", newline="\n")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(markdown, encoding="utf-8", newline="\n")

    if fmt == "json":
        sys.stdout.write(json_text)
    elif fmt == "markdown":
        sys.stdout.write(markdown)
    else:
        sys.stdout.write(markdown)
        sys.stdout.write("\n```json\n")
        sys.stdout.write(json_text)
        sys.stdout.write("```\n")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning ``0`` on PASS and ``1`` on FAIL or input error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "jbeam":
            doc = (
                parse_jbeam_file(args.files[0])
                if len(args.files) == 1
                else parse_jbeam_files(args.files)
            )
            cfg = StabilityConfig(
                physics_hz=args.physics_hz,
                safety_factor=args.safety_factor,
                strict_optional_beams=args.strict_optional,
                enable_3d_modal_check=not args.no_modal_3d,
            )
            report = analyze_jbeam_stability(doc, cfg)
            _emit_reports(
                payload=report.to_dict(),
                markdown=report.to_markdown(),
                fmt=args.format,
                json_out=args.json_out,
                md_out=args.md_out,
            )
            return 0 if report.passed else 1

        if args.command == "ffb":
            series = load_ffb_telemetry_file(args.file)
            ffb_cfg = FFBGateConfig(
                clip_threshold_ratio=args.clip_threshold,
                max_clipping_ratio=args.max_clip_ratio,
                max_clipping_streak_s=args.max_clip_streak,
                hf_cutoff_hz=args.hf_cutoff_hz,
                max_hf_energy_ratio=args.max_hf_ratio,
                max_torque_slew_nm_per_s=args.max_slew,
            )
            ffb_report = analyze_ffb_telemetry(series, ffb_cfg)
            _emit_reports(
                payload=ffb_report.to_dict(),
                markdown=ffb_report.to_markdown(),
                fmt=args.format,
                json_out=args.json_out,
                md_out=args.md_out,
            )
            return 0 if ffb_report.passed else 1

        if args.command == "audit":
            doc = (
                parse_jbeam_file(args.jbeam[0])
                if len(args.jbeam) == 1
                else parse_jbeam_files(args.jbeam)
            )
            stab_cfg = StabilityConfig(
                physics_hz=args.physics_hz,
                safety_factor=args.safety_factor,
                strict_optional_beams=args.strict_optional,
                enable_3d_modal_check=not args.no_modal_3d,
            )
            stab_report = analyze_jbeam_stability(doc, stab_cfg)

            series = load_ffb_telemetry_file(args.ffb)
            ffb_cfg = FFBGateConfig(
                clip_threshold_ratio=args.clip_threshold,
                max_clipping_ratio=args.max_clip_ratio,
                max_clipping_streak_s=args.max_clip_streak,
                hf_cutoff_hz=args.hf_cutoff_hz,
                max_hf_energy_ratio=args.max_hf_ratio,
                max_torque_slew_nm_per_s=args.max_slew,
            )
            ffb_report = analyze_ffb_telemetry(series, ffb_cfg)

            overall_passed = stab_report.passed and ffb_report.passed
            combined_payload: dict[str, Any] = {
                "gate": "combined_audit",
                "status": "PASS" if overall_passed else "FAIL",
                "passed": overall_passed,
                "jbeam_stability": stab_report.to_dict(),
                "ffb_telemetry": ffb_report.to_dict(),
            }
            status_label = "PASS" if overall_passed else "FAIL"
            combined_md = (
                f"# BeamNG Combined Stability and Telemetry Audit: {status_label}\n\n"
                f"{stab_report.to_markdown()}\n---\n\n{ffb_report.to_markdown()}"
            )
            _emit_reports(
                payload=combined_payload,
                markdown=combined_md,
                fmt=args.format,
                json_out=args.json_out,
                md_out=args.md_out,
            )
            return 0 if overall_passed else 1
    except (OSError, ValueError, JBeamParseError, TelemetryLoadError) as exc:
        sys.stderr.write(f"jbeam-verify error: {exc}\n")
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
