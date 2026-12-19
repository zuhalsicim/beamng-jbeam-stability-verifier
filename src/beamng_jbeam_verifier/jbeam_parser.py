"""Comment- and trailing-comma-tolerant parser for BeamNG JBeam files.

Parsing rules follow BeamNG's upstream SJSON and table-schema conventions:
- ``BeamNG/Blender-JBeam-Editor``: ``jbeam_editor/bng_sjson.py``,
  ``jbeam_editor/jbeam/table_schema.py``, and ``jbeam_editor/jbeam/node_beam.py``
- ``BeamNG/BeamNGpy``:
  ``src/beamngpy/tools/template_car/assets/template/suspension/front/``
  ``template_car_doublewishbone_F.jbeam``
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPECIAL_FLOAT_TOKENS: dict[str, float] = {
    "FLT_MAX": math.inf,
    "MINUS_FLT_MAX": -math.inf,
    "INFINITY": math.inf,
    "-INFINITY": -math.inf,
}


class JBeamParseError(ValueError):
    """Raised when JBeam text cannot be decoded into valid part tables."""


@dataclass(frozen=True)
class JBeamNode:
    """A single JBeam mass node after stateful option and offset resolution."""

    node_id: str
    part_name: str
    pos: tuple[float, float, float]
    node_weight: float | None
    fixed: bool = False
    groups: tuple[str, ...] = ()
    raw_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JBeamBeam:
    """A single JBeam spring-damper beam connecting two node IDs."""

    index: int
    part_name: str
    id1: str
    id2: str
    beam_spring: float | None
    beam_damp: float | None
    beam_deform: float | None
    beam_strength: float | None
    beam_type: str = "|NORMAL"
    beam_limit_spring: float | None = None
    beam_limit_damp: float | None = None
    beam_precompression: float = 1.0
    damp_cutoff_hz: float | None = None
    optional: bool = False
    break_group: str = ""
    name: str | None = None
    raw_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JBeamPart:
    """A single top-level part entry inside a JBeam document."""

    name: str
    slot_type: str | None
    nodes: tuple[JBeamNode, ...]
    beams: tuple[JBeamBeam, ...]
    duplicate_node_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class JBeamDocument:
    """Parsed JBeam document containing one or more parts."""

    source: str
    parts: tuple[JBeamPart, ...]
    duplicate_node_ids: tuple[str, ...] = ()

    @property
    def all_nodes(self) -> tuple[JBeamNode, ...]:
        """Return all nodes across all parts in declaration order."""
        return tuple(node for part in self.parts for node in part.nodes)

    @property
    def all_beams(self) -> tuple[JBeamBeam, ...]:
        """Return all beams across all parts in declaration order."""
        return tuple(beam for part in self.parts for beam in part.beams)

    @property
    def node_map(self) -> dict[str, JBeamNode]:
        """Return a mapping from node ID to its node definition (last wins on duplicates)."""
        return {node.node_id: node for node in self.all_nodes}


def strip_jbeam_comments(text: str) -> str:
    """Remove ``//`` and ``/* ... */`` comments outside string literals.

    Matches ``bng_sjson.py`` behavior, including rejecting unclosed or nested
    block comments.
    """
    out: list[str] = []
    n = len(text)
    i = 0
    in_string = False

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                i += 2
                while i < n and text[i] not in ("\n", "\r"):
                    i += 1
                continue
            if nxt == "*":
                i += 2
                closed = False
                while i < n:
                    if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                        raise JBeamParseError("Nested '/*' block comment is not permitted in JBeam")
                    if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
                if not closed:
                    raise JBeamParseError("Unterminated '/*' block comment in JBeam")
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def remove_trailing_commas(text: str) -> str:
    """Remove trailing commas before ``]`` or ``}`` outside string literals."""
    out: list[str] = []
    n = len(text)
    i = 0
    in_string = False

    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in (" ", "\t", "\n", "\r"):
                j += 1
            if j < n and text[j] in ("]", "}"):
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def loads_jbeam_json(text: str) -> dict[str, Any]:
    """Decode comment- and trailing-comma-tolerant JBeam JSON into a dict."""
    cleaned = remove_trailing_commas(strip_jbeam_comments(text))
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JBeamParseError(
            f"Invalid JBeam JSON at line {exc.lineno}, col {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(parsed, dict):
        raise JBeamParseError(
            "Top-level JBeam document must be a JSON object mapping part names to definitions"
        )
    return parsed


def _coerce_optional_float(value: Any, *, field_name: str) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        token = value.strip().upper()
        if token in SPECIAL_FLOAT_TOKENS:
            return SPECIAL_FLOAT_TOKENS[token]
        try:
            return float(value)
        except ValueError as exc:
            raise JBeamParseError(f"Non-numeric value for '{field_name}': {value!r}") from exc
    raise JBeamParseError(f"Unsupported type for '{field_name}': {type(value).__name__}")


def _coerce_coord(value: Any, *, field_name: str) -> float:
    parsed = _coerce_optional_float(value, field_name=field_name)
    if parsed is None or not math.isfinite(parsed):
        raise JBeamParseError(f"Coordinate '{field_name}' must be a finite number, got {value!r}")
    return parsed


def _sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _apply_node_offsets(
    pos: tuple[float, float, float], options: Mapping[str, Any]
) -> tuple[float, float, float]:
    """Apply BeamNG ``nodeOffset`` and ``nodeMove`` transformations.

    Mirrors ``BeamNG/Blender-JBeam-Editor/jbeam_editor/jbeam/node_beam.py``:
    ``nodeOffset.x`` is multiplied by ``sign(posX)``, while ``nodeMove`` is purely additive.
    """
    x, y, z = pos
    dx, dy, dz = 0.0, 0.0, 0.0

    node_offset = options.get("nodeOffset")
    if isinstance(node_offset, Mapping) and {"x", "y", "z"}.issubset(node_offset.keys()):
        ox = _coerce_optional_float(node_offset["x"], field_name="nodeOffset.x") or 0.0
        oy = _coerce_optional_float(node_offset["y"], field_name="nodeOffset.y") or 0.0
        oz = _coerce_optional_float(node_offset["z"], field_name="nodeOffset.z") or 0.0
        dx += _sign(x) * ox
        dy += oy
        dz += oz

    node_move = options.get("nodeMove")
    if isinstance(node_move, Mapping) and {"x", "y", "z"}.issubset(node_move.keys()):
        mx = _coerce_optional_float(node_move["x"], field_name="nodeMove.x") or 0.0
        my = _coerce_optional_float(node_move["y"], field_name="nodeMove.y") or 0.0
        mz = _coerce_optional_float(node_move["z"], field_name="nodeMove.z") or 0.0
        dx += mx
        dy += my
        dz += mz

    return (x + dx, y + dy, z + dz)


def _normalize_groups(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return tuple(str(item) for item in value if isinstance(item, str) and item)
    return ()


def expand_jbeam_table(section: Sequence[Any], *, section_name: str) -> list[dict[str, Any]]:
    """Expand a JBeam table section (header row + stateful option dicts + data rows)."""
    if not section:
        return []
    header = section[0]
    if not isinstance(header, list) or not all(isinstance(col, str) for col in header):
        raise JBeamParseError(f"Section '{section_name}' must start with a string header row")

    header_size = len(header)
    local_options: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for row_idx, entry in enumerate(section[1:], start=1):
        if isinstance(entry, dict):
            local_options.update(entry)
            continue
        if not isinstance(entry, list):
            raise JBeamParseError(
                f"Section '{section_name}' row {row_idx} must be a list or options dict, "
                f"got {type(entry).__name__}"
            )
        if len(entry) < header_size or len(entry) > header_size + 1:
            raise JBeamParseError(
                f"Section '{section_name}' row {row_idx} has {len(entry)} entries; "
                f"expected {header_size} (or {header_size + 1} with inline options dict)"
            )

        merged: dict[str, Any] = dict(local_options)
        for col_name, cell_value in zip(header, entry[:header_size], strict=True):
            merged[col_name] = cell_value

        if len(entry) == header_size + 1:
            inline_opts = entry[header_size]
            if not isinstance(inline_opts, dict):
                raise JBeamParseError(
                    f"Section '{section_name}' row {row_idx} trailing options must be a dict"
                )
            merged.update(inline_opts)

        rows.append(merged)

    return rows


def _parse_nodes(part_name: str, raw_nodes: Any) -> tuple[tuple[JBeamNode, ...], tuple[str, ...]]:
    if raw_nodes is None:
        return (), ()
    if not isinstance(raw_nodes, list):
        raise JBeamParseError(f"Part '{part_name}' field 'nodes' must be a list")

    expanded = expand_jbeam_table(raw_nodes, section_name=f"{part_name}.nodes")
    nodes: list[JBeamNode] = []
    seen: set[str] = set()
    duplicates: list[str] = []

    for row in expanded:
        node_id_raw = row.get("id")
        if not isinstance(node_id_raw, str) or not node_id_raw.strip():
            raise JBeamParseError(f"Part '{part_name}' node row missing valid string 'id': {row!r}")
        node_id = node_id_raw.strip()
        if node_id in seen:
            duplicates.append(node_id)
        seen.add(node_id)

        pos = _apply_node_offsets(
            (
                _coerce_coord(row.get("posX"), field_name="posX"),
                _coerce_coord(row.get("posY"), field_name="posY"),
                _coerce_coord(row.get("posZ"), field_name="posZ"),
            ),
            row,
        )
        weight = _coerce_optional_float(row.get("nodeWeight"), field_name="nodeWeight")
        fixed_flag = bool(row.get("fixed", False))
        node_type = row.get("nodeType")
        if isinstance(node_type, str) and "FIXED" in node_type.upper():
            fixed_flag = True

        nodes.append(
            JBeamNode(
                node_id=node_id,
                part_name=part_name,
                pos=pos,
                node_weight=weight,
                fixed=fixed_flag,
                groups=_normalize_groups(row.get("group")),
                raw_options=dict(row),
            )
        )

    return tuple(nodes), tuple(dict.fromkeys(duplicates))


def _parse_beams(part_name: str, raw_beams: Any, *, start_index: int = 0) -> tuple[JBeamBeam, ...]:
    if raw_beams is None:
        return ()
    if not isinstance(raw_beams, list):
        raise JBeamParseError(f"Part '{part_name}' field 'beams' must be a list")

    expanded = expand_jbeam_table(raw_beams, section_name=f"{part_name}.beams")
    beams: list[JBeamBeam] = []

    for offset, row in enumerate(expanded):
        id1_raw = row.get("id1:", row.get("id1"))
        id2_raw = row.get("id2:", row.get("id2"))
        if not isinstance(id1_raw, str) or not isinstance(id2_raw, str):
            raise JBeamParseError(f"Part '{part_name}' beam row missing string node IDs: {row!r}")

        beam_type_raw = row.get("beamType", "|NORMAL")
        beam_type = (
            str(beam_type_raw) if isinstance(beam_type_raw, str) and beam_type_raw else "|NORMAL"
        )
        precomp = _coerce_optional_float(
            row.get("beamPrecompression"), field_name="beamPrecompression"
        )
        break_group_raw = row.get("breakGroup", "")
        break_group = str(break_group_raw) if isinstance(break_group_raw, str) else ""
        name_raw = row.get("name")
        beam_name = str(name_raw) if isinstance(name_raw, str) and name_raw else None

        beams.append(
            JBeamBeam(
                index=start_index + offset,
                part_name=part_name,
                id1=id1_raw.strip(),
                id2=id2_raw.strip(),
                beam_spring=_coerce_optional_float(row.get("beamSpring"), field_name="beamSpring"),
                beam_damp=_coerce_optional_float(row.get("beamDamp"), field_name="beamDamp"),
                beam_deform=_coerce_optional_float(row.get("beamDeform"), field_name="beamDeform"),
                beam_strength=_coerce_optional_float(
                    row.get("beamStrength"), field_name="beamStrength"
                ),
                beam_type=beam_type,
                beam_limit_spring=_coerce_optional_float(
                    row.get("beamLimitSpring"), field_name="beamLimitSpring"
                ),
                beam_limit_damp=_coerce_optional_float(
                    row.get("beamLimitDamp"), field_name="beamLimitDamp"
                ),
                beam_precompression=1.0 if precomp is None else precomp,
                damp_cutoff_hz=_coerce_optional_float(
                    row.get("dampCutoffHz"), field_name="dampCutoffHz"
                ),
                optional=bool(row.get("optional", False)),
                break_group=break_group,
                name=beam_name,
                raw_options=dict(row),
            )
        )

    return tuple(beams)


def parse_jbeam_text(text: str, *, source: str = "<memory>") -> JBeamDocument:
    """Parse JBeam text into a structured :class:`JBeamDocument`."""
    raw = loads_jbeam_json(text)
    parts: list[JBeamPart] = []
    seen_global: set[str] = set()
    global_duplicates: list[str] = []
    beam_counter = 0

    for part_name, part_body in raw.items():
        if not isinstance(part_body, dict):
            raise JBeamParseError(f"Top-level part '{part_name}' must be a JSON object")
        slot_type_raw = part_body.get("slotType")
        slot_type = str(slot_type_raw) if isinstance(slot_type_raw, str) else None

        nodes, part_dups = _parse_nodes(part_name, part_body.get("nodes"))
        for node in nodes:
            if node.node_id in seen_global:
                global_duplicates.append(node.node_id)
            seen_global.add(node.node_id)

        beams = _parse_beams(part_name, part_body.get("beams"), start_index=beam_counter)
        beam_counter += len(beams)

        parts.append(
            JBeamPart(
                name=part_name,
                slot_type=slot_type,
                nodes=nodes,
                beams=beams,
                duplicate_node_ids=part_dups,
            )
        )

    return JBeamDocument(
        source=source,
        parts=tuple(parts),
        duplicate_node_ids=tuple(dict.fromkeys(global_duplicates)),
    )


def parse_jbeam_file(path: str | Path) -> JBeamDocument:
    """Read and parse a single ``.jbeam`` file from disk."""
    file_path = Path(path)
    return parse_jbeam_text(file_path.read_text(encoding="utf-8"), source=str(file_path))


def parse_jbeam_files(paths: Sequence[str | Path]) -> JBeamDocument:
    """Parse and combine multiple ``.jbeam`` files into one assembly document."""
    all_parts: list[JBeamPart] = []
    seen_global: set[str] = set()
    global_duplicates: list[str] = []
    beam_counter = 0

    for raw_path in paths:
        doc = parse_jbeam_file(raw_path)
        for part in doc.parts:
            reindexed_beams = tuple(
                JBeamBeam(
                    index=beam_counter + idx,
                    part_name=beam.part_name,
                    id1=beam.id1,
                    id2=beam.id2,
                    beam_spring=beam.beam_spring,
                    beam_damp=beam.beam_damp,
                    beam_deform=beam.beam_deform,
                    beam_strength=beam.beam_strength,
                    beam_type=beam.beam_type,
                    beam_limit_spring=beam.beam_limit_spring,
                    beam_limit_damp=beam.beam_limit_damp,
                    beam_precompression=beam.beam_precompression,
                    damp_cutoff_hz=beam.damp_cutoff_hz,
                    optional=beam.optional,
                    break_group=beam.break_group,
                    name=beam.name,
                    raw_options=beam.raw_options,
                )
                for idx, beam in enumerate(part.beams)
            )
            beam_counter += len(reindexed_beams)
            for node in part.nodes:
                if node.node_id in seen_global:
                    global_duplicates.append(node.node_id)
                seen_global.add(node.node_id)
            all_parts.append(
                JBeamPart(
                    name=part.name,
                    slot_type=part.slot_type,
                    nodes=part.nodes,
                    beams=reindexed_beams,
                    duplicate_node_ids=part.duplicate_node_ids,
                )
            )

    source = ", ".join(str(Path(p)) for p in paths)
    return JBeamDocument(
        source=source,
        parts=tuple(all_parts),
        duplicate_node_ids=tuple(dict.fromkeys(global_duplicates)),
    )
