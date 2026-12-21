> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`physics.jbeam_2000hz_stability`) and [physdeck v1.1.0](https://github.com/zuhalsicim/physdeck) (2000 Hz wheel suspension and `.jbeam` trace inspector).

# beamng-jbeam-stability-verifier

A standalone Python and NumPy verifier for BeamNG JBeam node-beam structures and steering force-feedback (FFB) telemetry.

BeamNG integrates soft-body vehicle meshes explicitly at 2000 Hz (`dt = 0.0005 s`). A JBeam part can look fine geometrically and still blow up on spawn when a stiff beam meets a light node, when explicit damping overshoots velocity in one step, or when several stiff links meet on one hub node. On the driving side, force-feedback pipelines can silently clip mid-corner torque, rattle at high frequency, or inject single-tick torque spikes. This repository implements deterministic checks for both failure modes with zero game-binary or GPU requirements.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
jbeam-verify audit --jbeam fixtures/valid_double_wishbone_front.jbeam --ffb fixtures/clean_ffb_lap.json
```

## Upstream BeamNG Conventions Referenced

Parser rules and telemetry field semantics follow the inspected upstream BeamNG repositories:

- `BeamNG/Blender-JBeam-Editor`:
  - `jbeam_editor/bng_sjson.py` (`//` line comments, non-nested `/* ... */` block comments, trailing commas)
  - `jbeam_editor/jbeam/table_schema.py` (header-row tables, stateful option rows, inline row option overrides, `FLT_MAX` special floats)
  - `jbeam_editor/jbeam/node_beam.py` (`nodeOffset` with `sign(posX)` symmetry and additive `nodeMove`)
- `BeamNG/BeamNGpy`:
  - `src/beamngpy/tools/template_car/assets/template/suspension/front/template_car_doublewishbone_F.jbeam` (real suspension `nodeWeight`, `beamSpring`, `beamDamp`, `beamDeform`, `beamStrength`, `|BOUNDED` limiters, and `optional: true` cross-part beams)
  - `src/beamngpy/sensors/electrics.py`, `src/beamngpy/sensors/mesh.py`, and `src/beamngpy/sensors/advanced_IMU.py` (physics-stepped steering, wheel, and mesh telemetry conventions)

## Verification Gates

### 1. JBeam Parser (`src/beamng_jbeam_verifier/jbeam_parser.py`)

Decodes BeamNG SJSON files containing `//` comments, `/* ... */` block comments, trailing commas, `FLT_MAX` tokens, stateful property rows (`{"nodeWeight": ...}`, `{"beamSpring": ..., "beamDamp": ...}`), inline row option dicts, and `nodeOffset` / `nodeMove` transforms.

### 2. 2000 Hz Explicit Spring-Damper Stability Gate (`src/beamng_jbeam_verifier/stability_gate.py`)

For every beam connecting nodes with masses $m_1, m_2$ and effective spring and damping parameters $k, c$ (including `beamLimitSpring` and `beamLimitDamp` on `|BOUNDED` limiters), the gate evaluates:

- Effective reduced mass:
  $$m_{\text{eff}} = \frac{m_1 m_2}{m_1 + m_2}$$
- Natural angular frequency and explicit Verlet stiffness number at $\Delta t = 1 / 2000\text{ s}$:
  $$\omega_n = \sqrt{\frac{k}{m_{\text{eff}}}}, \qquad s_k = \omega_n \Delta t < 2$$
- Damping ratio and explicit damping stability number:
  $$\zeta = \frac{c}{2 \sqrt{k m_{\text{eff}}}}, \qquad s_c = \frac{c \Delta t}{m_{\text{eff}}} < 2$$
- Coupled semi-implicit Euler Jury stability condition (from the discrete characteristic polynomial $r^2 - (2 - s_k^2 - s_c) r + (1 - s_c) = 0$):
  $$s_k^2 + 2 s_c < 4$$
- Multi-beam nodal Gershgorin bound at each free node $i$ with incident stiffness sum $K_i = \sum_j k_{ij}$:
  $$\lambda_{\max} \le \max_i \frac{2 K_i}{m_i}, \qquad \Delta t \sqrt{\frac{2 K_i}{m_i}} < 2$$
- Exact 3D assembled stiffness eigenproblem $M^{-1/2} K_{3\text{D}} M^{-1/2}$ via `numpy.linalg.eigvalsh`, checking $\Delta t \sqrt{\lambda_{\max,3\text{D}}} < 2$.
- Graph integrity checks: zero or negative `nodeWeight`, duplicate node IDs, dangling non-optional node references, self-loop beams, zero-length beams, duplicate beams of the same `beamType`, and negative beam parameters.

Every stability finding reports the exact node and beam IDs along with recommended safe ceilings (`max_safe_beam_spring_n_per_m`, `max_safe_beam_damp_n_s_per_m`, `min_safe_node_weight_kg`, and `max_safe_mean_beam_spring_n_per_m`).

### 3. Force-Feedback and Tire Telemetry Gate (`src/beamng_jbeam_verifier/ffb_telemetry_gate.py`)

Analyzes JSON or CSV time-series with columns `time_s`, `steering_torque_nm`, `ffb_clip_limit_nm`, `wheel_slip_ratio`, and `suspension_force_n`:

- Clipping ratio: fraction of samples where $|T| \ge 0.98 \cdot T_{\text{limit}}$
- Sustained clipping streak: longest contiguous saturated interval in seconds
- High-frequency oscillation energy ratio: fraction of Hann-windowed FFT power above a configurable cutoff (default `35 Hz`) plus dominant rattle frequency
- Impulse spikes: discrete torque slew rate $|dT/dt|$ catching non-physical single-tick torque jumps
- Tire-slip context: flags FFB clipping overlapping high wheel slip (`|slip| >= 0.20`)

### 4. CLI (`jbeam-verify`)

```bash
pip install -e ".[dev]"

# Verify a JBeam suspension mesh
jbeam-verify jbeam fixtures/valid_double_wishbone_front.jbeam --format markdown

# Verify FFB telemetry and write JSON + Markdown reports
jbeam-verify ffb fixtures/clean_ffb_lap.json --json-out report.json --md-out report.md

# Run both gates together (exit code 0 on PASS, 1 on FAIL)
jbeam-verify audit \
  --jbeam fixtures/valid_double_wishbone_front.jbeam \
  --ffb fixtures/clean_ffb_lap.json
```

## Fixtures and Test Coverage

The test suite (`26` tests in `tests/`) verifies both valid vehicle assemblies and injected failure modes:

- `fixtures/valid_double_wishbone_front.jbeam`: 18-node, 41-beam front double-wishbone suspension modeled on BeamNGpy's `template_car_doublewishbone_F.jbeam` (passes all 2000 Hz pairwise, nodal Gershgorin, and 3D modal checks)
- `fixtures/adversarial/unstable_stiff_beam.jbeam`: light bracket node (`0.4 kg`) with a `12 MN/m` spring (`omega_n * dt = 2.81 >= 2.0`)
- `fixtures/adversarial/unstable_overdamped_beam.jbeam`: explicit damping blowup (`dt * c / m_eff = 2.40 >= 2.0`)
- `fixtures/adversarial/unstable_hub_gershgorin.jbeam`: 8 beams meeting on one `2.0 kg` hub node where every beam passes pairwise (`omega_n * dt = 0.79`), while the nodal Gershgorin bound (`3.00`) and assembled 3D modal frequency (`2.07`) both exceed `2.0`
- `fixtures/adversarial/broken_graph_integrity.jbeam`: zero `nodeWeight`, dangling node reference, duplicate beam, zero-length beam, and self-loop beam
- `fixtures/clean_ffb_lap.json` and `fixtures/adversarial/faulty_ffb_clipping_rattle_spike.json`: clean 200 Hz steering lap versus sustained FFB clipping during high wheel slip, `65 Hz` wheel rattle (`36.8%` high-frequency energy), and a single-tick impulse spike (`2800 Nm/s`)

## Development Checks

```bash
ruff check src tests
ruff format --check src tests
mypy --strict src tests
pytest -v
```

## Scope and Limits

- Evaluates linearized rest-pose 2000 Hz explicit spring-damper stability (pairwise Verlet, damping, coupled Jury, nodal Gershgorin, and 3D assembled stiffness eigenvalues) and offline JSON/CSV steering force-feedback telemetry diagnostics.
- Nonlinear large-deformation buckling, triangle aerodynamic pressure forces, internal engine/drivetrain Lua controllers, and live contact penalty stiffness during high-speed collisions depend on runtime vehicle state inside the BeamNG physics engine and are not simulated here.

## License

MIT. See [LICENSE](LICENSE).
