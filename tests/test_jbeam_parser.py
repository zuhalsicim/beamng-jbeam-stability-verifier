"""Tests for the BeamNG JBeam SJSON and table-schema parser."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from beamng_jbeam_verifier.jbeam_parser import (
    JBeamParseError,
    loads_jbeam_json,
    parse_jbeam_file,
    parse_jbeam_files,
    parse_jbeam_text,
    remove_trailing_commas,
    strip_jbeam_comments,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_strip_comments_preserves_string_literals() -> None:
    raw = """
    {
      // single line comment
      "url": "https://beamng.com/docs/*not_a_comment*/",
      /* block comment
         spanning two lines */
      "note": "keep // inside string",
    }
    """
    decoded = loads_jbeam_json(raw)
    assert decoded["url"] == "https://beamng.com/docs/*not_a_comment*/"
    assert decoded["note"] == "keep // inside string"


def test_rejects_unterminated_and_nested_block_comments() -> None:
    with pytest.raises(JBeamParseError, match="Unterminated"):
        strip_jbeam_comments('{"a": 1 /* missing close')
    with pytest.raises(JBeamParseError, match="Nested"):
        strip_jbeam_comments('{"a": /* outer /* inner */ */ 1}')


def test_remove_trailing_commas_outside_strings() -> None:
    raw = '{"arr": [1, 2, "a,]",], "obj": {"k": "v,}",},}'
    cleaned = remove_trailing_commas(raw)
    decoded = loads_jbeam_json(cleaned)
    assert decoded == {"arr": [1, 2, "a,]"], "obj": {"k": "v,}"}}


def test_stateful_options_inline_overrides_and_flt_max() -> None:
    text = """
    {
      "test_part": {
        "slotType": "test_slot",
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {"nodeWeight": 5.0, "group": "chassis"},
          ["n1", -0.5, 0.0, 0.0],
          ["n2",  0.5, 0.0, 0.0, {"nodeWeight": 12.0, "fixed": true}],
          ["n3",  0.0, 0.5, 0.0],
        ],
        "beams": [
          ["id1:", "id2:"],
          {"beamSpring": 2500000, "beamDamp": 150, "beamDeform": 30000, "beamStrength": "FLT_MAX"},
          ["n1", "n2", {"beamDamp": 400, "dampCutoffHz": 500}],
          ["n2", "n3"],
        ],
      },
    }
    """
    doc = parse_jbeam_text(text, source="inline.jbeam")
    assert len(doc.parts) == 1
    nodes = doc.node_map
    assert nodes["n1"].node_weight == pytest.approx(5.0)
    assert nodes["n1"].fixed is False
    # Inline override must apply to n2 only, not leak to n3.
    assert nodes["n2"].node_weight == pytest.approx(12.0)
    assert nodes["n2"].fixed is True
    assert nodes["n3"].node_weight == pytest.approx(5.0)
    assert nodes["n3"].fixed is False

    beams = doc.all_beams
    assert len(beams) == 2
    assert beams[0].beam_damp == pytest.approx(400.0)
    assert beams[0].damp_cutoff_hz == pytest.approx(500.0)
    assert beams[1].beam_damp == pytest.approx(150.0)
    assert beams[1].damp_cutoff_hz is None
    assert math.isinf(float(beams[1].beam_strength or 0.0))


def test_node_offset_sign_symmetry_and_node_move() -> None:
    text = """
    {
      "offset_part": {
        "nodes": [
          ["id", "posX", "posY", "posZ"],
          {"nodeWeight": 4.0,
           "nodeOffset": {"x": 0.1, "y": 0.2, "z": -0.05},
           "nodeMove": {"x": 0.02, "y": 0.0, "z": 0.01}},
          ["left",   0.5, 1.0, 0.2],
          ["right", -0.5, 1.0, 0.2],
        ],
      }
    }
    """
    doc = parse_jbeam_text(text)
    left = doc.node_map["left"]
    right = doc.node_map["right"]
    assert left.pos == pytest.approx((0.62, 1.2, 0.16))
    assert right.pos == pytest.approx((-0.58, 1.2, 0.16))


def test_parse_valid_double_wishbone_fixture() -> None:
    doc = parse_jbeam_file(FIXTURES_DIR / "valid_double_wishbone_front.jbeam")
    assert len(doc.parts) == 1
    part = doc.parts[0]
    assert part.name == "verifier_doublewishbone_F"
    assert part.slot_type == "verifier_suspension_F"
    assert len(doc.all_nodes) == 18
    assert len(doc.all_beams) == 41
    optional_beams = [b for b in doc.all_beams if b.optional]
    assert len(optional_beams) == 2
    assert {b.name for b in optional_beams} == {"axle_FR", "axle_FL"}


def test_parse_jbeam_files_combines_parts_and_tracks_duplicate_nodes(tmp_path: Path) -> None:
    p1 = tmp_path / "part1.jbeam"
    p2 = tmp_path / "part2.jbeam"
    p1.write_text(
        '{"p1": {"nodes": [["id","posX","posY","posZ"], {"nodeWeight": 4}, '
        '["n1", 0, 0, 0]], "beams": [["id1:","id2:"]]}}\n',
        encoding="utf-8",
    )
    p2.write_text(
        '{"p2": {"nodes": [["id","posX","posY","posZ"], {"nodeWeight": 4}, '
        '["n1", 1, 0, 0], ["n2", 2, 0, 0]], "beams": [["id1:","id2:"], '
        '{"beamSpring": 100000, "beamDamp": 10}, ["n1", "n2"]]}}\n',
        encoding="utf-8",
    )
    combined = parse_jbeam_files([p1, p2])
    assert len(combined.parts) == 2
    assert combined.duplicate_node_ids == ("n1",)
    assert len(combined.all_beams) == 1
    assert combined.all_beams[0].index == 0
