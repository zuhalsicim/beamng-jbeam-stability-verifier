"""Tests for the 2000 Hz explicit spring-damper numerical stability gate."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from beamng_jbeam_verifier.jbeam_parser import parse_jbeam_file, parse_jbeam_text
from beamng_jbeam_verifier.stability_gate import (
    BEAMNG_DT_S,
    StabilityConfig,
    analyze_jbeam_stability,
    compute_discrete_spectral_radius,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
ADV_DIR = FIXTURES_DIR / "adversarial"


def _simulate_semi_implicit_oscillator(
    *,
    mass: float,
    spring: float,
    damp: float,
    dt: float = BEAMNG_DT_S,
    steps: int = 400,
) -> float:
    """Run an explicit semi-implicit Euler 1-DOF oscillator and return max |x|."""
    x = 1.0
    v = 0.0
    peak = abs(x)
    for _ in range(steps):
        accel = -(spring * x + damp * v) / mass
        v = v + dt * accel
        x = x + dt * v
        peak = max(peak, abs(x))
        if peak > 1e6:
            break
    return peak


def test_valid_double_wishbone_fixture_passes_cleanly() -> None:
    doc = parse_jbeam_file(FIXTURES_DIR / "valid_double_wishbone_front.jbeam")
    report = analyze_jbeam_stability(doc)

    assert report.passed is True
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.max_pairwise_verlet_number < 1.0
    assert report.max_pairwise_damping_number < 0.5
    assert report.max_coupled_jury_value < 2.0
    assert report.max_gershgorin_verlet_number < 2.0
    assert report.modal_3d_verlet_number is not None
    assert report.modal_3d_verlet_number < 2.0
    # Optional wheel axle beams produce INFO findings by default
    info_codes = [f.code for f in report.findings if f.severity == "INFO"]
    assert info_codes == ["DANGLING_NODE_REFERENCE", "DANGLING_NODE_REFERENCE"]

    # Strict optional mode upgrades missing optional targets to ERROR
    strict_report = analyze_jbeam_stability(doc, StabilityConfig(strict_optional_beams=True))
    assert strict_report.passed is False
    assert strict_report.error_count == 2


def test_adversarial_stiff_beam_caught_and_recommendation_fixes_it() -> None:
    doc = parse_jbeam_file(ADV_DIR / "unstable_stiff_beam.jbeam")
    report = analyze_jbeam_stability(doc)

    assert report.passed is False
    codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert "PAIRWISE_VERLET_UNSTABLE" in codes

    verlet_finding = next(f for f in report.findings if f.code == "PAIRWISE_VERLET_UNSTABLE")
    assert verlet_finding.node_ids == ("f_base", "b_light")
    assert verlet_finding.metrics["verlet_number"] > 2.0
    assert verlet_finding.metrics["spectral_radius"] > 1.0
    safe_spring = verlet_finding.recommendations["max_safe_beam_spring_n_per_m"]
    assert safe_spring > 0.0

    # Applying the recommended safe spring ceiling makes the beam pass cleanly
    fixed_text = f"""
    {{
      "fixed_stiff_beam": {{
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {{"nodeWeight": 8.0}},
          ["f_base", 0.0, 0.0, 0.0],
          {{"nodeWeight": 0.4}},
          ["b_light", 0.35, 0.0, 0.0]
        ],
        "beams": [
          ["id1:", "id2:"],
          {{"beamSpring": {safe_spring * 0.5:.1f}, "beamDamp": 50}},
          ["f_base", "b_light"]
        ]
      }}
    }}
    """
    fixed_report = analyze_jbeam_stability(parse_jbeam_text(fixed_text))
    assert fixed_report.passed is True


def test_adversarial_overdamped_beam_caught_and_recommendation_fixes_it() -> None:
    doc = parse_jbeam_file(ADV_DIR / "unstable_overdamped_beam.jbeam")
    report = analyze_jbeam_stability(doc)

    assert report.passed is False
    codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert "PAIRWISE_DAMPING_UNSTABLE" in codes
    assert "PAIRWISE_VERLET_UNSTABLE" not in codes

    damp_finding = next(f for f in report.findings if f.code == "PAIRWISE_DAMPING_UNSTABLE")
    assert damp_finding.node_ids == ("d1", "d2")
    assert damp_finding.metrics["damping_number"] == pytest.approx(2.4)
    assert damp_finding.metrics["spectral_radius"] > 1.0
    safe_damp = damp_finding.recommendations["max_safe_beam_damp_n_s_per_m"]
    assert safe_damp < 4000.0

    fixed_text = f"""
    {{
      "fixed_damp_beam": {{
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {{"nodeWeight": 2.0}},
          ["d1", 0.0, 0.0, 0.0],
          ["d2", 0.4, 0.0, 0.0]
        ],
        "beams": [
          ["id1:", "id2:"],
          {{"beamSpring": 500000, "beamDamp": {safe_damp * 0.5:.1f}}},
          ["d1", "d2"]
        ]
      }}
    }}
    """
    fixed_report = analyze_jbeam_stability(parse_jbeam_text(fixed_text))
    assert fixed_report.passed is True


def test_coupled_spring_damper_jury_instability_caught() -> None:
    # m_eff = 1.0 kg, dt = 0.0005 s:
    # k = 9,000,000 => omega_n = 3000 => s_k = 1.5 (< 2.0)
    # c = 2,000     => s_c = 1.0 (< 2.0)
    # Coupled Jury: s_k^2 + 2*s_c = 2.25 + 2.0 = 4.25 >= 4.0 -> unstable!
    text = """
    {
      "coupled_unstable": {
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {"nodeWeight": 2.0},
          ["c1", 0.0, 0.0, 0.0],
          ["c2", 0.5, 0.0, 0.0]
        ],
        "beams": [
          ["id1:", "id2:"],
          {"beamSpring": 9000000, "beamDamp": 2000},
          ["c1", "c2"]
        ]
      }
    }
    """
    report = analyze_jbeam_stability(parse_jbeam_text(text))
    assert report.passed is False
    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert "COUPLED_SPRING_DAMPER_UNSTABLE" in error_codes
    assert "PAIRWISE_VERLET_UNSTABLE" not in error_codes
    assert "PAIRWISE_DAMPING_UNSTABLE" not in error_codes
    assert compute_discrete_spectral_radius(1.5, 1.0) == pytest.approx(1.25)


def test_adversarial_hub_gershgorin_overload_caught_despite_safe_pairwise_beams() -> None:
    doc = parse_jbeam_file(ADV_DIR / "unstable_hub_gershgorin.jbeam")
    report = analyze_jbeam_stability(doc)

    assert report.passed is False
    # Every individual beam looks safe pairwise
    assert report.max_pairwise_verlet_number < 1.0
    assert report.max_pairwise_damping_number < 0.1

    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert "NODAL_GERSHGORIN_UNSTABLE" in error_codes
    assert "MODAL_3D_UNSTABLE" in error_codes

    hub_finding = next(f for f in report.findings if f.code == "NODAL_GERSHGORIN_UNSTABLE")
    assert hub_finding.node_ids == ("hub0",)
    assert hub_finding.metrics["valence"] == pytest.approx(8.0)
    assert hub_finding.metrics["gershgorin_verlet_number"] == pytest.approx(3.0)
    min_safe_mass = hub_finding.recommendations["min_safe_node_weight_kg"]
    assert min_safe_mass > 5.0

    # Raising hub0 weight to recommended min_safe_mass restores stability
    updated_text = (
        (ADV_DIR / "unstable_hub_gershgorin.jbeam")
        .read_text(encoding="utf-8")
        .replace(
            '{"nodeWeight": 2.0}',
            f'{{"nodeWeight": {min_safe_mass:.2f}}}',
        )
    )
    repaired = analyze_jbeam_stability(parse_jbeam_text(updated_text))
    assert repaired.passed is True


def test_adversarial_broken_graph_integrity_catches_all_five_defects() -> None:
    doc = parse_jbeam_file(ADV_DIR / "broken_graph_integrity.jbeam")
    report = analyze_jbeam_stability(doc)

    assert report.passed is False
    error_codes = {f.code for f in report.findings if f.severity == "ERROR"}
    assert {
        "INVALID_NODE_WEIGHT",
        "DANGLING_NODE_REFERENCE",
        "DUPLICATE_BEAM",
        "ZERO_LENGTH_BEAM",
        "SELF_LOOP_BEAM",
    }.issubset(error_codes)


def test_bounded_limit_spring_and_fixed_node_effective_mass() -> None:
    # One fixed node and one 1.0 kg free node => m_eff = 1.0 kg.
    # Bounded beam has beamSpring=0 but beamLimitSpring=20,000,000 => omega_n*dt = 2.236 >= 2.0!
    text = """
    {
      "bounded_test": {
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {"nodeWeight": 1.0},
          ["anchor", 0.0, 0.0, 0.0, {"fixed": true}],
          ["tip", 0.3, 0.0, 0.0]
        ],
        "beams": [
          ["id1:", "id2:"],
          {"beamType": "|BOUNDED", "beamSpring": 0, "beamDamp": 0,
           "beamLimitSpring": 20000000, "beamLimitDamp": 100},
          ["anchor", "tip"]
        ]
      }
    }
    """
    report = analyze_jbeam_stability(parse_jbeam_text(text))
    assert report.passed is False
    assert report.beam_metrics[0].effective_mass_kg == pytest.approx(1.0)
    assert report.beam_metrics[0].verlet_number == pytest.approx(
        math.sqrt(20_000_000.0) * BEAMNG_DT_S
    )
    assert any(f.code == "PAIRWISE_VERLET_UNSTABLE" for f in report.findings)


def test_analytical_stability_gate_matches_explicit_time_integration() -> None:
    # Stable case: s_k = 0.8, s_c = 0.2 -> bounded decay
    stable_peak = _simulate_semi_implicit_oscillator(mass=1.0, spring=2_560_000.0, damp=400.0)
    assert stable_peak <= 1.05

    # Verlet-unstable case: s_k = 2.1, s_c = 0.0 -> blows up
    verlet_blowup = _simulate_semi_implicit_oscillator(mass=1.0, spring=17_640_000.0, damp=0.0)
    assert verlet_blowup > 1e5

    # Damping-unstable case: s_k = 0.4, s_c = 2.2 -> blows up
    damp_blowup = _simulate_semi_implicit_oscillator(mass=1.0, spring=640_000.0, damp=4400.0)
    assert damp_blowup > 1e5

    # Coupled Jury-unstable case: s_k = 1.5, s_c = 1.0 -> blows up despite s_k<2 and s_c<2
    coupled_blowup = _simulate_semi_implicit_oscillator(mass=1.0, spring=9_000_000.0, damp=2000.0)
    assert coupled_blowup > 1e5
