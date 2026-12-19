"""2000 Hz explicit spring-damper numerical stability gate for BeamNG JBeam meshes.

Evaluates both graph integrity and explicit time-integration stability at BeamNG's
standard 2000 Hz physics sub-stepping rate (``dt = 0.0005 s``):

1. Structural / graph checks:
   - Non-positive or missing ``nodeWeight`` on free nodes
   - Duplicate node IDs
   - Dangling node references on beams (distinguishing ``optional: true`` cross-part beams)
   - Self-loop beams, zero-length beams, and duplicate beams
   - Negative spring/damping/deform/strength parameters
2. Pairwise spring-damper stability checks:
   - Effective (reduced) mass ``m_eff = (m1 * m2) / (m1 + m2)``
   - Natural angular frequency ``omega_n = sqrt(k / m_eff)``
   - Explicit Verlet stiffness bound ``s_k = omega_n * dt < 2``
   - Explicit damping stability bound ``s_c = dt * c / m_eff < 2``
   - Coupled semi-implicit Euler Jury stability bound ``s_k^2 + 2 * s_c < 4``
3. Multi-beam nodal & 3D modal stability checks:
   - Nodal Gershgorin upper bound ``lambda_max <= max_i (2 * sum_j k_ij / m_i)``
     catching high-valence hub nodes whose beams look safe pairwise
   - Exact 3D assembled mass-normalized stiffness eigenproblem
     ``M^(-1/2) K_3D M^(-1/2)`` via ``numpy.linalg.eigvalsh``
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .jbeam_parser import JBeamBeam, JBeamDocument, JBeamNode

BEAMNG_PHYSICS_HZ: float = 2000.0
BEAMNG_DT_S: float = 1.0 / BEAMNG_PHYSICS_HZ
VERLET_STABILITY_LIMIT: float = 2.0
DAMPING_STABILITY_LIMIT: float = 2.0
COUPLED_JURY_LIMIT: float = 4.0

Severity = Literal["ERROR", "WARNING", "INFO"]


@dataclass(frozen=True)
class StabilityConfig:
    """Thresholds and toggles for the JBeam stability gate."""

    physics_hz: float = BEAMNG_PHYSICS_HZ
    safety_factor: float = 0.85
    min_beam_length_m: float = 1e-6
    strict_optional_beams: bool = False
    enable_3d_modal_check: bool = True
    max_modal_nodes: int = 500

    @property
    def dt_s(self) -> float:
        """Physics timestep in seconds."""
        if self.physics_hz <= 0.0 or not math.isfinite(self.physics_hz):
            raise ValueError(f"physics_hz must be finite and positive, got {self.physics_hz}")
        return 1.0 / self.physics_hz


@dataclass(frozen=True)
class StabilityFinding:
    """A single diagnostic finding produced by the stability gate."""

    code: str
    severity: Severity
    message: str
    node_ids: tuple[str, ...] = ()
    beam_index: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    recommendations: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert finding to a JSON-serializable dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "node_ids": list(self.node_ids),
            "beam_index": self.beam_index,
            "metrics": dict(self.metrics),
            "recommendations": dict(self.recommendations),
        }


@dataclass(frozen=True)
class BeamStabilityMetrics:
    """Computed pairwise numerical stability metrics for one beam."""

    beam_index: int
    part_name: str
    id1: str
    id2: str
    beam_type: str
    length_m: float
    effective_mass_kg: float
    effective_spring_n_per_m: float
    effective_damp_n_s_per_m: float
    omega_n_rad_s: float
    verlet_number: float
    damping_ratio: float
    damping_number: float
    coupled_jury_value: float
    spectral_radius: float
    recommended_max_spring_n_per_m: float
    recommended_max_damp_n_s_per_m: float

    def to_dict(self) -> dict[str, Any]:
        """Convert beam metrics to a JSON-serializable dictionary."""
        return {
            "beam_index": self.beam_index,
            "part_name": self.part_name,
            "id1": self.id1,
            "id2": self.id2,
            "beam_type": self.beam_type,
            "length_m": self.length_m,
            "effective_mass_kg": self.effective_mass_kg,
            "effective_spring_n_per_m": self.effective_spring_n_per_m,
            "effective_damp_n_s_per_m": self.effective_damp_n_s_per_m,
            "omega_n_rad_s": self.omega_n_rad_s,
            "verlet_number": self.verlet_number,
            "damping_ratio": self.damping_ratio,
            "damping_number": self.damping_number,
            "coupled_jury_value": self.coupled_jury_value,
            "spectral_radius": self.spectral_radius,
            "recommended_max_spring_n_per_m": self.recommended_max_spring_n_per_m,
            "recommended_max_damp_n_s_per_m": self.recommended_max_damp_n_s_per_m,
        }


@dataclass(frozen=True)
class NodeStabilityMetrics:
    """Computed multi-beam nodal Gershgorin metrics for one free node."""

    node_id: str
    part_name: str
    node_weight_kg: float
    valence: int
    nodal_stiffness_sum_n_per_m: float
    nodal_damping_sum_n_s_per_m: float
    gershgorin_omega_rad_s: float
    gershgorin_verlet_number: float
    gershgorin_damping_number: float
    recommended_min_node_weight_kg: float
    recommended_max_mean_beam_spring_n_per_m: float

    def to_dict(self) -> dict[str, Any]:
        """Convert node metrics to a JSON-serializable dictionary."""
        return {
            "node_id": self.node_id,
            "part_name": self.part_name,
            "node_weight_kg": self.node_weight_kg,
            "valence": self.valence,
            "nodal_stiffness_sum_n_per_m": self.nodal_stiffness_sum_n_per_m,
            "nodal_damping_sum_n_s_per_m": self.nodal_damping_sum_n_s_per_m,
            "gershgorin_omega_rad_s": self.gershgorin_omega_rad_s,
            "gershgorin_verlet_number": self.gershgorin_verlet_number,
            "gershgorin_damping_number": self.gershgorin_damping_number,
            "recommended_min_node_weight_kg": self.recommended_min_node_weight_kg,
            "recommended_max_mean_beam_spring_n_per_m": (
                self.recommended_max_mean_beam_spring_n_per_m
            ),
        }


@dataclass(frozen=True)
class StabilityReport:
    """Complete JBeam stability audit report."""

    source: str
    passed: bool
    physics_hz: float
    dt_s: float
    node_count: int
    beam_count: int
    evaluated_beam_count: int
    max_pairwise_verlet_number: float
    max_pairwise_damping_number: float
    max_coupled_jury_value: float
    max_gershgorin_verlet_number: float
    modal_3d_max_omega_rad_s: float | None
    modal_3d_verlet_number: float | None
    findings: tuple[StabilityFinding, ...]
    beam_metrics: tuple[BeamStabilityMetrics, ...]
    node_metrics: tuple[NodeStabilityMetrics, ...]

    @property
    def error_count(self) -> int:
        """Number of ERROR-severity findings."""
        return sum(1 for item in self.findings if item.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        """Number of WARNING-severity findings."""
        return sum(1 for item in self.findings if item.severity == "WARNING")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full stability report into a JSON-ready dict."""
        return {
            "gate": "jbeam_stability",
            "source": self.source,
            "status": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "physics_hz": self.physics_hz,
            "dt_s": self.dt_s,
            "summary": {
                "node_count": self.node_count,
                "beam_count": self.beam_count,
                "evaluated_beam_count": self.evaluated_beam_count,
                "error_count": self.error_count,
                "warning_count": self.warning_count,
                "max_pairwise_verlet_number": self.max_pairwise_verlet_number,
                "max_pairwise_damping_number": self.max_pairwise_damping_number,
                "max_coupled_jury_value": self.max_coupled_jury_value,
                "max_gershgorin_verlet_number": self.max_gershgorin_verlet_number,
                "modal_3d_max_omega_rad_s": self.modal_3d_max_omega_rad_s,
                "modal_3d_verlet_number": self.modal_3d_verlet_number,
            },
            "findings": [item.to_dict() for item in self.findings],
            "beam_metrics": [item.to_dict() for item in self.beam_metrics],
            "node_metrics": [item.to_dict() for item in self.node_metrics],
        }

    def to_markdown(self) -> str:
        """Render a concise Markdown audit report."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"# JBeam 2000 Hz Stability Audit: {status}",
            "",
            f"- Source: `{self.source}`",
            f"- Physics step: `{self.physics_hz:.1f} Hz` (`dt = {self.dt_s:.6f} s`)",
            (
                f"- Mesh size: `{self.node_count}` nodes, `{self.beam_count}` beams "
                f"(`{self.evaluated_beam_count}` dynamically evaluated)"
            ),
            f"- Findings: `{self.error_count}` errors, `{self.warning_count}` warnings",
            "",
            "## Stability Summary",
            "",
            "| Metric | Observed | Stability Limit |",
            "| :--- | ---: | ---: |",
            (
                "| Max pairwise Verlet number (`omega_n * dt`) | "
                f"`{self.max_pairwise_verlet_number:.4f}` | `< 2.0000` |"
            ),
            (
                "| Max pairwise damping number (`dt * c / m_eff`) | "
                f"`{self.max_pairwise_damping_number:.4f}` | `< 2.0000` |"
            ),
            (
                "| Max coupled Jury metric (`s_k^2 + 2*s_c`) | "
                f"`{self.max_coupled_jury_value:.4f}` | `< 4.0000` |"
            ),
            (
                "| Max nodal Gershgorin bound (`dt * sqrt(2*K_i/m_i)`) | "
                f"`{self.max_gershgorin_verlet_number:.4f}` | `< 2.0000` |"
            ),
        ]
        if self.modal_3d_verlet_number is not None:
            lines.append(
                "| Exact 3D modal Verlet number (`omega_max_3d * dt`) | "
                f"`{self.modal_3d_verlet_number:.4f}` | `< 2.0000` |"
            )

        if self.findings:
            lines.extend(["", "## Findings", ""])
            for finding in self.findings:
                scope = ""
                if finding.beam_index is not None:
                    scope = f" (beam #{finding.beam_index}, nodes {', '.join(finding.node_ids)})"
                elif finding.node_ids:
                    scope = f" (nodes {', '.join(finding.node_ids)})"
                rec_str = ""
                if finding.recommendations:
                    rec_parts = [f"{k}={v:.3g}" for k, v in finding.recommendations.items()]
                    rec_str = f" Recommended ceilings: {', '.join(rec_parts)}."
                lines.append(
                    f"- **[{finding.severity}] `{finding.code}`**{scope}: "
                    f"{finding.message}{rec_str}"
                )
        else:
            lines.extend(
                ["", "## Findings", "", "- No stability or graph integrity issues detected."]
            )

        return "\n".join(lines) + "\n"


def compute_discrete_spectral_radius(verlet_number: float, damping_number: float) -> float:
    """Compute exact spectral radius of semi-implicit Euler for a damped harmonic oscillator.

    Characteristic polynomial: ``r^2 - (2 - s_k^2 - s_c) * r + (1 - s_c) = 0``.
    """
    b = 2.0 - (verlet_number * verlet_number) - damping_number
    d = 1.0 - damping_number
    disc = b * b - 4.0 * d
    if disc >= 0.0:
        root_disc = math.sqrt(disc)
        r1 = 0.5 * (b + root_disc)
        r2 = 0.5 * (b - root_disc)
        return max(abs(r1), abs(r2))
    return math.sqrt(max(0.0, d))


def _effective_beam_spring_damp(beam: JBeamBeam) -> tuple[float, float]:
    spring = 0.0 if beam.beam_spring is None else beam.beam_spring
    damp = 0.0 if beam.beam_damp is None else beam.beam_damp
    if beam.beam_limit_spring is not None and beam.beam_limit_spring > spring:
        spring = beam.beam_limit_spring
    if beam.beam_limit_damp is not None and beam.beam_limit_damp > damp:
        damp = beam.beam_limit_damp
    return spring, damp


def _effective_mass(n1: JBeamNode, n2: JBeamNode) -> float | None:
    if n1.fixed and n2.fixed:
        return None
    if n1.fixed:
        return n2.node_weight
    if n2.fixed:
        return n1.node_weight
    if n1.node_weight is None or n2.node_weight is None:
        return None
    return (n1.node_weight * n2.node_weight) / (n1.node_weight + n2.node_weight)


def _beam_length(n1: JBeamNode, n2: JBeamNode) -> float:
    dx = n2.pos[0] - n1.pos[0]
    dy = n2.pos[1] - n1.pos[1]
    dz = n2.pos[2] - n1.pos[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _compute_3d_modal_max_omega(
    free_nodes: list[tuple[JBeamNode, float]],
    active_beams: list[tuple[JBeamNode, JBeamNode, float]],
) -> float:
    """Assemble ``M^(-1/2) K_3D M^(-1/2)`` and return ``sqrt(lambda_max)``."""
    num_free = len(free_nodes)
    if num_free == 0 or not active_beams:
        return 0.0

    idx_map = {node.node_id: idx for idx, (node, _mass) in enumerate(free_nodes)}
    inv_sqrt_m = np.array(
        [1.0 / math.sqrt(mass) for _node, mass in free_nodes],
        dtype=np.float64,
    )
    dim = 3 * num_free
    mat = np.zeros((dim, dim), dtype=np.float64)

    for n1, n2, k in active_beams:
        if k <= 0.0:
            continue
        vec = np.array(
            [n2.pos[0] - n1.pos[0], n2.pos[1] - n1.pos[1], n2.pos[2] - n1.pos[2]],
            dtype=np.float64,
        )
        length = float(np.linalg.norm(vec))
        if length <= 0.0:
            continue
        unit = vec / length
        outer = k * np.outer(unit, unit)

        i1 = idx_map.get(n1.node_id)
        i2 = idx_map.get(n2.node_id)

        if i1 is not None:
            s1 = slice(3 * i1, 3 * i1 + 3)
            mat[s1, s1] += outer * (inv_sqrt_m[i1] * inv_sqrt_m[i1])
        if i2 is not None:
            s2 = slice(3 * i2, 3 * i2 + 3)
            mat[s2, s2] += outer * (inv_sqrt_m[i2] * inv_sqrt_m[i2])
        if i1 is not None and i2 is not None:
            s1 = slice(3 * i1, 3 * i1 + 3)
            s2 = slice(3 * i2, 3 * i2 + 3)
            cross = outer * (inv_sqrt_m[i1] * inv_sqrt_m[i2])
            mat[s1, s2] -= cross
            mat[s2, s1] -= cross

    eigvals = np.linalg.eigvalsh(mat)
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    return math.sqrt(max(0.0, max_eig))


def analyze_jbeam_stability(
    doc: JBeamDocument,
    config: StabilityConfig | None = None,
) -> StabilityReport:
    """Run all graph integrity and 2000 Hz explicit spring-damper checks on ``doc``."""
    cfg = config or StabilityConfig()
    dt = cfg.dt_s
    alpha = cfg.safety_factor
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"safety_factor must be in (0, 1], got {alpha}")

    findings: list[StabilityFinding] = []
    all_nodes = doc.all_nodes
    all_beams = doc.all_beams
    node_map = doc.node_map

    for dup_id in doc.duplicate_node_ids:
        findings.append(
            StabilityFinding(
                code="DUPLICATE_NODE_ID",
                severity="ERROR",
                message=f"Node ID '{dup_id}' is declared multiple times in the document.",
                node_ids=(dup_id,),
            )
        )

    valid_free_nodes: dict[str, tuple[JBeamNode, float]] = {}
    for node in all_nodes:
        if node.fixed:
            continue
        if (
            node.node_weight is None
            or not math.isfinite(node.node_weight)
            or node.node_weight <= 0.0
        ):
            findings.append(
                StabilityFinding(
                    code="INVALID_NODE_WEIGHT",
                    severity="ERROR",
                    message=(
                        f"Node '{node.node_id}' has invalid nodeWeight={node.node_weight!r}; "
                        "free nodes require finite positive mass in kg."
                    ),
                    node_ids=(node.node_id,),
                )
            )
        else:
            valid_free_nodes[node.node_id] = (node, node.node_weight)

    nodal_stiffness_sum: dict[str, float] = {nid: 0.0 for nid in valid_free_nodes}
    nodal_gershgorin_stiffness: dict[str, float] = {nid: 0.0 for nid in valid_free_nodes}
    nodal_damping_sum: dict[str, float] = {nid: 0.0 for nid in valid_free_nodes}
    nodal_gershgorin_damping: dict[str, float] = {nid: 0.0 for nid in valid_free_nodes}
    nodal_valence: dict[str, int] = {nid: 0 for nid in valid_free_nodes}

    seen_beam_pairs: dict[tuple[str, str, str], int] = {}
    beam_metrics_list: list[BeamStabilityMetrics] = []
    active_3d_beams: list[tuple[JBeamNode, JBeamNode, float]] = []

    for beam in all_beams:
        if beam.id1 == beam.id2:
            findings.append(
                StabilityFinding(
                    code="SELF_LOOP_BEAM",
                    severity="ERROR",
                    message=f"Beam connects node '{beam.id1}' to itself.",
                    node_ids=(beam.id1,),
                    beam_index=beam.index,
                )
            )
            continue

        missing = [nid for nid in (beam.id1, beam.id2) if nid not in node_map]
        if missing:
            severity: Severity = (
                "ERROR" if (not beam.optional or cfg.strict_optional_beams) else "INFO"
            )
            findings.append(
                StabilityFinding(
                    code="DANGLING_NODE_REFERENCE",
                    severity=severity,
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) references undefined node(s): "
                        f"{', '.join(missing)}" + (" (marked optional)" if beam.optional else ".")
                    ),
                    node_ids=tuple(missing),
                    beam_index=beam.index,
                )
            )
            continue

        pair_key = (min(beam.id1, beam.id2), max(beam.id1, beam.id2), beam.beam_type)
        if pair_key in seen_beam_pairs:
            findings.append(
                StabilityFinding(
                    code="DUPLICATE_BEAM",
                    severity="ERROR",
                    message=(
                        f"Duplicate {beam.beam_type} beam between '{beam.id1}' and '{beam.id2}' "
                        f"(first declared at beam #{seen_beam_pairs[pair_key]})."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                )
            )
        else:
            seen_beam_pairs[pair_key] = beam.index

        n1 = node_map[beam.id1]
        n2 = node_map[beam.id2]
        length_m = _beam_length(n1, n2)
        if length_m < cfg.min_beam_length_m:
            findings.append(
                StabilityFinding(
                    code="ZERO_LENGTH_BEAM",
                    severity="ERROR",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) has degenerate rest length "
                        f"{length_m:.3e} m (< {cfg.min_beam_length_m:.1e} m)."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                    metrics={"length_m": length_m},
                )
            )
            continue

        param_checks = (
            ("beamSpring", beam.beam_spring),
            ("beamDamp", beam.beam_damp),
            ("beamLimitSpring", beam.beam_limit_spring),
            ("beamLimitDamp", beam.beam_limit_damp),
            ("beamDeform", beam.beam_deform),
            ("beamStrength", beam.beam_strength),
        )
        invalid_param = False
        for param_name, param_val in param_checks:
            if param_val is None:
                continue
            if math.isnan(param_val) or param_val < 0.0:
                invalid_param = True
                findings.append(
                    StabilityFinding(
                        code="INVALID_BEAM_PARAMETER",
                        severity="ERROR",
                        message=(
                            f"Beam ({beam.id1}, {beam.id2}) has invalid {param_name}={param_val!r}."
                        ),
                        node_ids=(beam.id1, beam.id2),
                        beam_index=beam.index,
                    )
                )
        if invalid_param:
            continue

        # Skip dynamic checks if either free endpoint lacked valid mass or both endpoints are fixed.
        if (not n1.fixed and n1.node_id not in valid_free_nodes) or (
            not n2.fixed and n2.node_id not in valid_free_nodes
        ):
            continue

        m_eff = _effective_mass(n1, n2)
        if m_eff is None or m_eff <= 0.0:
            continue

        k_eff, c_eff = _effective_beam_spring_damp(beam)
        if not math.isfinite(k_eff) or not math.isfinite(c_eff):
            findings.append(
                StabilityFinding(
                    code="INVALID_BEAM_PARAMETER",
                    severity="ERROR",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) requires finite spring/damping values, "
                        f"got k={k_eff}, c={c_eff}."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                )
            )
            continue

        omega_n = math.sqrt(k_eff / m_eff) if k_eff > 0.0 else 0.0
        verlet_num = omega_n * dt
        damping_ratio = c_eff / (2.0 * math.sqrt(k_eff * m_eff)) if k_eff > 0.0 else 0.0
        damping_num = (dt * c_eff) / m_eff
        coupled_jury = (verlet_num * verlet_num) + (2.0 * damping_num)
        spec_radius = compute_discrete_spectral_radius(verlet_num, damping_num)

        rec_max_spring = m_eff * ((VERLET_STABILITY_LIMIT * alpha) / dt) ** 2
        rec_max_damp = (DAMPING_STABILITY_LIMIT * alpha * m_eff) / dt

        metrics = BeamStabilityMetrics(
            beam_index=beam.index,
            part_name=beam.part_name,
            id1=beam.id1,
            id2=beam.id2,
            beam_type=beam.beam_type,
            length_m=length_m,
            effective_mass_kg=m_eff,
            effective_spring_n_per_m=k_eff,
            effective_damp_n_s_per_m=c_eff,
            omega_n_rad_s=omega_n,
            verlet_number=verlet_num,
            damping_ratio=damping_ratio,
            damping_number=damping_num,
            coupled_jury_value=coupled_jury,
            spectral_radius=spec_radius,
            recommended_max_spring_n_per_m=rec_max_spring,
            recommended_max_damp_n_s_per_m=rec_max_damp,
        )
        beam_metrics_list.append(metrics)
        active_3d_beams.append((n1, n2, k_eff))

        # Accumulate nodal valence and Gershgorin stiffness/damping bounds.
        both_free = (not n1.fixed) and (not n2.fixed)
        gersh_factor = 2.0 if both_free else 1.0
        if not n1.fixed:
            nodal_valence[n1.node_id] += 1
            nodal_stiffness_sum[n1.node_id] += k_eff
            nodal_gershgorin_stiffness[n1.node_id] += gersh_factor * k_eff
            nodal_damping_sum[n1.node_id] += c_eff
            nodal_gershgorin_damping[n1.node_id] += gersh_factor * c_eff
        if not n2.fixed:
            nodal_valence[n2.node_id] += 1
            nodal_stiffness_sum[n2.node_id] += k_eff
            nodal_gershgorin_stiffness[n2.node_id] += gersh_factor * k_eff
            nodal_damping_sum[n2.node_id] += c_eff
            nodal_gershgorin_damping[n2.node_id] += gersh_factor * c_eff

        if verlet_num >= VERLET_STABILITY_LIMIT:
            findings.append(
                StabilityFinding(
                    code="PAIRWISE_VERLET_UNSTABLE",
                    severity="ERROR",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) exceeds 2000 Hz explicit Verlet "
                        f"stiffness limit: omega_n*dt={verlet_num:.4f} >= "
                        f"{VERLET_STABILITY_LIMIT:.1f} "
                        f"(k={k_eff:.0f} N/m, m_eff={m_eff:.3f} kg, rho={spec_radius:.4f})."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                    metrics={
                        "verlet_number": verlet_num,
                        "omega_n_rad_s": omega_n,
                        "effective_mass_kg": m_eff,
                        "spectral_radius": spec_radius,
                    },
                    recommendations={
                        "max_safe_beam_spring_n_per_m": rec_max_spring,
                    },
                )
            )
        elif verlet_num >= VERLET_STABILITY_LIMIT * alpha:
            findings.append(
                StabilityFinding(
                    code="PAIRWISE_VERLET_LOW_MARGIN",
                    severity="WARNING",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) is near the explicit Verlet "
                        f"stiffness limit: omega_n*dt={verlet_num:.4f} "
                        f"(safety target < {VERLET_STABILITY_LIMIT * alpha:.2f})."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                    metrics={"verlet_number": verlet_num},
                    recommendations={"max_safe_beam_spring_n_per_m": rec_max_spring},
                )
            )

        if damping_num >= DAMPING_STABILITY_LIMIT:
            findings.append(
                StabilityFinding(
                    code="PAIRWISE_DAMPING_UNSTABLE",
                    severity="ERROR",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) exceeds explicit damping stability limit: "
                        f"dt*c/m_eff={damping_num:.4f} >= {DAMPING_STABILITY_LIMIT:.1f} "
                        f"(c={c_eff:.0f} N*s/m, m_eff={m_eff:.3f} kg, "
                        f"zeta={damping_ratio:.3f}, rho={spec_radius:.4f})."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                    metrics={
                        "damping_number": damping_num,
                        "damping_ratio": damping_ratio,
                        "effective_mass_kg": m_eff,
                        "spectral_radius": spec_radius,
                    },
                    recommendations={
                        "max_safe_beam_damp_n_s_per_m": rec_max_damp,
                    },
                )
            )
        elif coupled_jury >= COUPLED_JURY_LIMIT and verlet_num < VERLET_STABILITY_LIMIT:
            findings.append(
                StabilityFinding(
                    code="COUPLED_SPRING_DAMPER_UNSTABLE",
                    severity="ERROR",
                    message=(
                        f"Beam ({beam.id1}, {beam.id2}) violates coupled explicit "
                        f"spring-damper Jury bound: s_k^2 + 2*s_c={coupled_jury:.4f} >= "
                        f"{COUPLED_JURY_LIMIT:.1f} "
                        f"(s_k={verlet_num:.4f}, s_c={damping_num:.4f}, rho={spec_radius:.4f})."
                    ),
                    node_ids=(beam.id1, beam.id2),
                    beam_index=beam.index,
                    metrics={
                        "verlet_number": verlet_num,
                        "damping_number": damping_num,
                        "coupled_jury_value": coupled_jury,
                        "spectral_radius": spec_radius,
                    },
                    recommendations={
                        "max_safe_beam_spring_n_per_m": rec_max_spring,
                        "max_safe_beam_damp_n_s_per_m": rec_max_damp,
                    },
                )
            )

    # Multi-beam nodal Gershgorin evaluation
    node_metrics_list: list[NodeStabilityMetrics] = []
    for node_id, (node, mass) in valid_free_nodes.items():
        valence = nodal_valence[node_id]
        k_sum = nodal_stiffness_sum[node_id]
        k_gersh = nodal_gershgorin_stiffness[node_id]
        c_sum = nodal_damping_sum[node_id]
        c_gersh = nodal_gershgorin_damping[node_id]

        omega_gersh = math.sqrt(k_gersh / mass) if k_gersh > 0.0 else 0.0
        verlet_gersh = omega_gersh * dt
        damp_gersh = (dt * c_gersh) / mass

        target_limit = VERLET_STABILITY_LIMIT * alpha
        min_safe_mass = (
            (k_gersh * dt * dt) / (target_limit * target_limit) if k_gersh > 0.0 else 0.0
        )
        max_mean_spring = (
            (mass * (target_limit / dt) ** 2) / (2.0 * valence) if valence > 0 else 0.0
        )

        node_metrics_list.append(
            NodeStabilityMetrics(
                node_id=node_id,
                part_name=node.part_name,
                node_weight_kg=mass,
                valence=valence,
                nodal_stiffness_sum_n_per_m=k_sum,
                nodal_damping_sum_n_s_per_m=c_sum,
                gershgorin_omega_rad_s=omega_gersh,
                gershgorin_verlet_number=verlet_gersh,
                gershgorin_damping_number=damp_gersh,
                recommended_min_node_weight_kg=min_safe_mass,
                recommended_max_mean_beam_spring_n_per_m=max_mean_spring,
            )
        )

        if verlet_gersh >= VERLET_STABILITY_LIMIT:
            findings.append(
                StabilityFinding(
                    code="NODAL_GERSHGORIN_UNSTABLE",
                    severity="ERROR",
                    message=(
                        f"Node '{node_id}' (valence={valence}, nodeWeight={mass:.3f} kg) exceeds "
                        f"the multi-beam Gershgorin 2000 Hz bound: "
                        f"dt*sqrt(2*K_i/m_i)={verlet_gersh:.4f} >= {VERLET_STABILITY_LIMIT:.1f} "
                        f"(sum k_ij={k_sum:.0f} N/m)."
                    ),
                    node_ids=(node_id,),
                    metrics={
                        "gershgorin_verlet_number": verlet_gersh,
                        "nodal_stiffness_sum_n_per_m": k_sum,
                        "valence": float(valence),
                        "node_weight_kg": mass,
                    },
                    recommendations={
                        "min_safe_node_weight_kg": min_safe_mass,
                        "max_safe_mean_beam_spring_n_per_m": max_mean_spring,
                    },
                )
            )
        if damp_gersh >= DAMPING_STABILITY_LIMIT:
            rec_min_mass_damp = (dt * c_gersh) / (DAMPING_STABILITY_LIMIT * alpha)
            findings.append(
                StabilityFinding(
                    code="NODAL_GERSHGORIN_DAMPING_UNSTABLE",
                    severity="ERROR",
                    message=(
                        f"Node '{node_id}' (valence={valence}, nodeWeight={mass:.3f} kg) exceeds "
                        f"the multi-beam nodal damping bound: "
                        f"dt*2*C_i/m_i={damp_gersh:.4f} >= {DAMPING_STABILITY_LIMIT:.1f} "
                        f"(sum c_ij={c_sum:.0f} N*s/m)."
                    ),
                    node_ids=(node_id,),
                    metrics={
                        "gershgorin_damping_number": damp_gersh,
                        "nodal_damping_sum_n_s_per_m": c_sum,
                        "valence": float(valence),
                    },
                    recommendations={
                        "min_safe_node_weight_kg": rec_min_mass_damp,
                    },
                )
            )

    modal_omega: float | None = None
    modal_verlet: float | None = None
    free_node_list = list(valid_free_nodes.values())
    if (
        cfg.enable_3d_modal_check
        and 0 < len(free_node_list) <= cfg.max_modal_nodes
        and active_3d_beams
    ):
        modal_omega = _compute_3d_modal_max_omega(free_node_list, active_3d_beams)
        modal_verlet = modal_omega * dt
        if modal_verlet >= VERLET_STABILITY_LIMIT:
            findings.append(
                StabilityFinding(
                    code="MODAL_3D_UNSTABLE",
                    severity="ERROR",
                    message=(
                        "Assembled 3D stiffness matrix M^(-1/2)*K*M^(-1/2) exceeds 2000 Hz "
                        f"explicit Verlet bound: omega_max*dt={modal_verlet:.4f} >= "
                        f"{VERLET_STABILITY_LIMIT:.1f} "
                        f"(f_max={modal_omega / (2.0 * math.pi):.1f} Hz)."
                    ),
                    metrics={
                        "modal_3d_max_omega_rad_s": modal_omega,
                        "modal_3d_verlet_number": modal_verlet,
                    },
                )
            )

    max_verlet = max((m.verlet_number for m in beam_metrics_list), default=0.0)
    max_damp = max((m.damping_number for m in beam_metrics_list), default=0.0)
    max_jury = max((m.coupled_jury_value for m in beam_metrics_list), default=0.0)
    max_gersh = max((m.gershgorin_verlet_number for m in node_metrics_list), default=0.0)
    passed = not any(item.severity == "ERROR" for item in findings)

    return StabilityReport(
        source=doc.source,
        passed=passed,
        physics_hz=cfg.physics_hz,
        dt_s=dt,
        node_count=len(all_nodes),
        beam_count=len(all_beams),
        evaluated_beam_count=len(beam_metrics_list),
        max_pairwise_verlet_number=max_verlet,
        max_pairwise_damping_number=max_damp,
        max_coupled_jury_value=max_jury,
        max_gershgorin_verlet_number=max_gersh,
        modal_3d_max_omega_rad_s=modal_omega,
        modal_3d_verlet_number=modal_verlet,
        findings=tuple(findings),
        beam_metrics=tuple(beam_metrics_list),
        node_metrics=tuple(node_metrics_list),
    )
