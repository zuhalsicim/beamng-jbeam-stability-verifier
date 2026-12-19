"""End-to-end tests for the ``jbeam-verify`` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from beamng_jbeam_verifier.cli import main

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
ADV_DIR = FIXTURES_DIR / "adversarial"


def test_cli_jbeam_pass_and_report_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_out = tmp_path / "jbeam_report.json"
    md_out = tmp_path / "jbeam_report.md"

    rc = main(
        [
            "jbeam",
            str(FIXTURES_DIR / "valid_double_wishbone_front.jbeam"),
            "--format",
            "json",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["status"] == "PASS"
    assert stdout_payload["summary"]["error_count"] == 0
    assert json.loads(json_out.read_text(encoding="utf-8"))["passed"] is True
    assert "JBeam 2000 Hz Stability Audit: PASS" in md_out.read_text(encoding="utf-8")


def test_cli_jbeam_fail_returns_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "jbeam",
            str(ADV_DIR / "unstable_hub_gershgorin.jbeam"),
            "--format",
            "json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "FAIL"
    codes = {f["code"] for f in payload["findings"] if f["severity"] == "ERROR"}
    assert "NODAL_GERSHGORIN_UNSTABLE" in codes


def test_cli_ffb_pass_and_fail(capsys: pytest.CaptureFixture[str]) -> None:
    rc_ok = main(["ffb", str(FIXTURES_DIR / "clean_ffb_lap.json"), "--format", "markdown"])
    assert rc_ok == 0
    assert "FFB and Tire Telemetry Audit: PASS" in capsys.readouterr().out

    rc_bad = main(
        [
            "ffb",
            str(ADV_DIR / "faulty_ffb_clipping_rattle_spike.json"),
            "--format",
            "both",
        ]
    )
    assert rc_bad == 1
    out = capsys.readouterr().out
    assert "FFB and Tire Telemetry Audit: FAIL" in out
    assert "FFB_HIGH_FREQ_OSCILLATION" in out


def test_cli_combined_audit_pass_and_fail(capsys: pytest.CaptureFixture[str]) -> None:
    rc_pass = main(
        [
            "audit",
            "--jbeam",
            str(FIXTURES_DIR / "valid_double_wishbone_front.jbeam"),
            "--ffb",
            str(FIXTURES_DIR / "clean_ffb_lap.json"),
            "--format",
            "json",
        ]
    )
    assert rc_pass == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASS"
    assert payload["jbeam_stability"]["passed"] is True
    assert payload["ffb_telemetry"]["passed"] is True

    rc_fail = main(
        [
            "audit",
            "--jbeam",
            str(ADV_DIR / "unstable_stiff_beam.jbeam"),
            "--ffb",
            str(FIXTURES_DIR / "clean_ffb_lap.json"),
            "--format",
            "json",
        ]
    )
    assert rc_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["status"] == "FAIL"
    assert fail_payload["jbeam_stability"]["passed"] is False
    assert fail_payload["ffb_telemetry"]["passed"] is True


def test_cli_missing_file_returns_exit_one(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["jbeam", "does_not_exist.jbeam"])
    assert rc == 1
    assert "jbeam-verify error:" in capsys.readouterr().err
