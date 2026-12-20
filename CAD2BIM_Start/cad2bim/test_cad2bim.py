"""Comprehensive unit & integration test suite for CAD2BIM v0.4.

Covers:
1. Instruction parsing (composite axes, swapped/descending axes, basement origin, spans)
2. Full DXF scanning (ARC, polyline bulges, DIMENSION, HATCH, SOLID, LEADER, text rot/height, INSERT metadata)
3. Rotated plans & arbitrary axis labels (rotation-invariant master frame + view discovery)
4. Non-rectangular columns (L-shape, circular) & graceful fallback when structure is missing
5. Opening mark parsing (门窗表, Cwwhh.ss sill codes, 4-digit GB codes, prime half-decimeters)
6. IFC4 export validity (schema check, SI length unit, closed 3D Body for all 8 categories)
7. Evaluator correctness (self-score=100, invalid unit=0, Axis-only=0, fabricated/missing=0, split/merge invariance)
8. Anti-cheating isolation (pipeline never opens reference.ifc)
9. Model-agnostic LLM review (offline default, mock transport, caching, schema rejection, secret redaction)
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ezdxf
import ifcopenshell
import ifcopenshell.validate

START_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = START_DIR.parent
if str(START_DIR) not in sys.path:
    sys.path.insert(0, str(START_DIR))

from cad2bim.elevations import infer_opening_dims_from_mark
from cad2bim.evaluator import evaluate_ifc, validate_ifc_header
from cad2bim.extract_architecture import _parse_mark_with_sill
from cad2bim.extract_structure import _extract_column_polygons
from cad2bim.ifc_writer import write_ifc_model
from cad2bim.instruction_parser import parse_instruction
from cad2bim.llm_review import LLMConfig, run_optional_review, validate_review_response
from cad2bim.scanner import decode_cad_text, scan_dxf
from cad2bim.views import discover_plan_views, locate_master_frame, parse_view_title


class InstructionParserTests(unittest.TestCase):
    def test_composite_swapped_descending_axes(self):
        md = (
            "## 轴线和标高\n"
            "以首层建筑平面 A 轴与 4 轴的交点为平面原点 (0, 0)。"
            "正 X 由 A 轴指向 B 轴，两轴间距 4.050 米。"
            "正 Y 由 4 轴指向 3 轴，两轴间距 8.350 米。\n"
        )
        spec = parse_instruction(md)
        self.assertEqual(spec.origin_axes, ("A", "4"))
        self.assertEqual(spec.x_pair, ("A", "B"))
        self.assertEqual(spec.y_pair, ("4", "3"))
        self.assertAlmostEqual(spec.x_span_mm, 4050.0)
        self.assertAlmostEqual(spec.y_span_mm, 8350.0)

    def test_basement_origin_with_ground_alt(self):
        md = (
            "## 轴线和标高\n"
            "以地下室平面 D-1 轴与 D-A 轴的交点为平面原点 (0, 0)；"
            "对应首层建筑平面中，1 轴与 D-1 轴共线（X = 0），A 轴位于 D-A 轴正北 10.000 米"
            "（即首层建筑平面 1 轴与 A 轴交点坐标为 (0, 10.000) 米）。"
            "正 X 由 D-1 轴指向 D-2 轴（首层由 1 轴指向 2 轴），两轴间距 3.600 米；"
            "正 Y 由 D-A 轴指向 D-B 轴（两轴间距 4.700 米；首层由 A 轴指向 B 轴，两轴间距 8.100 米）。\n"
        )
        spec = parse_instruction(md)
        self.assertEqual(spec.origin_floor, "地下室")
        self.assertEqual(spec.origin_axes, ("D-1", "D-A"))
        self.assertEqual(spec.ground_alt_origin_axes, ("1", "A"))
        self.assertEqual(spec.ground_alt_origin_global_mm, (0.0, 10000.0))
        self.assertEqual(spec.ground_alt_y_pair, ("A", "B"))
        self.assertAlmostEqual(spec.ground_alt_y_span_mm, 8100.0)

    def test_slash_composite_axes(self):
        md = (
            "## 轴线和标高\n"
            "以首层建筑平面 1/01 轴与 1/0A 轴的交点为平面原点 (0, 0)。"
            "正 X 由 1/01 轴指向 1 轴，两轴间距 1.400 米。"
            "正 Y 由 1/0A 轴指向 A 轴，两轴间距 1.400 米。\n"
        )
        spec = parse_instruction(md)
        self.assertEqual(spec.origin_axes, ("1/01", "1/0A"))
        self.assertEqual(spec.x_pair, ("1/01", "1"))
        self.assertEqual(spec.y_pair, ("1/0A", "A"))

    def test_invalid_instruction_raises(self):
        with self.assertRaises(ValueError):
            parse_instruction("empty text without axes")

    def test_all_15_real_instructions_parse(self):
        """Verify instruction_parser parses all 5 sample + 10 preliminary instruction.md files cleanly."""
        parsed = 0
        for group in ("sample", "preliminary"):
            droot = ROOT_DIR / f"AI4E-2026-{group}-cad2bim"
            if not droot.exists():
                continue
            for cdir in sorted(p for p in droot.iterdir() if p.is_dir() and p.name.isdigit()):
                md = (cdir / "instruction.md").read_text(encoding="utf-8-sig")
                spec = parse_instruction(md)
                self.assertGreater(spec.x_span_mm, 0.0, f"{group}/{cdir.name}")
                self.assertGreater(spec.y_span_mm, 0.0, f"{group}/{cdir.name}")
                parsed += 1
        if (ROOT_DIR / "AI4E-2026-sample-cad2bim").exists():
            self.assertGreaterEqual(parsed, 5)


class ScannerAndGeometryTests(unittest.TestCase):
    def test_decode_cad_text(self):
        self.assertEqual(decode_cad_text(r"\M+5D6F9"), "柱")
        self.assertEqual(decode_cad_text(r"%%p0.000"), "±0.000")
        self.assertEqual(decode_cad_text(r"{\fSimSun;测试}\P第二行"), "测试\n第二行")

    def test_scan_preserves_all_entity_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rich.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            # Line, polyline with bulge arc, standalone arc, circle, rotated text, hatch, solid, leader, insert with attrib
            msp.add_line((0, 0), (1000, 0), dxfattribs={"layer": "WALL"})
            msp.add_lwpolyline([(0, 0, 0), (500, 0, 1.0), (500, 500, 0)], format="xyb", dxfattribs={"layer": "WINDOW"})
            msp.add_arc((1000, 1000), radius=900, start_angle=0, end_angle=90, dxfattribs={"layer": "WINDOW"})
            msp.add_circle((2000, 2000), radius=300, dxfattribs={"layer": "COLUMN"})
            msp.add_text("M0921", dxfattribs={"height": 350, "rotation": 90, "layer": "WINDOW_TEXT"}).set_placement((100, 200))
            hatch = msp.add_hatch(dxfattribs={"layer": "COLU"})
            hatch.paths.add_polyline_path([(0, 0), (400, 0), (400, 400), (0, 400)], is_closed=True)
            msp.add_solid([(0, 0), (100, 0), (0, 100), (100, 100)], dxfattribs={"layer": "ELEV"})
            msp.add_leader([(0, 0), (500, 500)], dxfattribs={"layer": "LEAD"})
            dim = msp.add_linear_dim(base=(0, -500), p1=(0, 0), p2=(3000, 0), dxfattribs={"layer": "DIM"})
            dim.render()

            blk = doc.blocks.new("$WINLIB2D$TEST")
            blk.add_lwpolyline([(0, -100), (1500, -100), (1500, 100), (0, 100)], close=True)
            blk.add_attdef("MARK", insert=(750, 0), dxfattribs={"height": 200})
            ins = msp.add_blockref("$WINLIB2D$TEST", (3000, 0), dxfattribs={"layer": "WINDOW", "rotation": 90})
            ins.add_auto_attribs({"MARK": "C1518"})

            doc.saveas(p)
            scan = scan_dxf(p, "图纸单位为毫米。")
            self.assertGreaterEqual(len(scan["lines"]), 1)
            self.assertGreaterEqual(len(scan["polylines"]), 1)
            self.assertGreaterEqual(len(scan["arcs"]), 2)  # standalone ARC + polyline bulge arc!
            self.assertGreaterEqual(len(scan["circles"]), 1)
            self.assertGreaterEqual(len(scan["dimensions"]), 1)
            self.assertGreaterEqual(len(scan["hatches"]), 1)
            self.assertGreaterEqual(len(scan["solids"]), 1)
            self.assertGreaterEqual(len(scan["leaders"]), 1)
            # Check text height & rotation preserved
            m_txt = [t for t in scan["texts"] if t[0] == "M0921"]
            self.assertEqual(len(m_txt), 1)
            self.assertAlmostEqual(m_txt[0][3], 350.0, places=1)
            self.assertAlmostEqual(m_txt[0][4], 90.0, places=1)
            # Check rich insert metadata (bbox, rotation, attribs)
            w_ins = [i for i in scan["inserts"] if i["name"] == "$WINLIB2D$TEST"]
            self.assertEqual(len(w_ins), 1)
            self.assertAlmostEqual(w_ins[0]["rotation"], 90.0, places=1)
            self.assertEqual(w_ins[0]["attribs"].get("MARK"), "C1518")
            bb = w_ins[0]["bbox"]
            self.assertGreater(bb[3] - bb[1], 1400.0)  # rotated 90 deg -> length along Y!

    def test_non_rectangular_columns_supported(self):
        # L-shaped column and circular column
        l_pts = [(0, 0), (800, 0), (800, 300), (300, 300), (300, 800), (0, 800)]
        clipped = {
            "closed_polys": [(l_pts, "S-COLUMN-L", "CONTINUOUS", "H1")],
            "circles": [(3000.0, 3000.0, 300.0, "砼柱", "H2")],
            "hatches": [],
            "segments": [],
        }
        cols = _extract_column_polygons(clipped)
        self.assertEqual(len(cols), 2)
        vias = {c["via"] for c in cols}
        self.assertEqual(vias, {"poly", "circle"})

    def test_rotated_plan_registration(self):
        """Synthetic 90-degree rotated architectural plan with composite axes must register cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rot90.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            # Build plan in local coords then rotate -90 deg (so +90 CCW recovers global +X/+Y!)
            # Global: X axes D-1=0, D-2=6000; Y axes D-A=0, D-B=8000
            def rot_m90(gx, gy):
                return (gy, -gx)

            for lbl, gx in [("D-1", 0), ("D-2", 6000)]:
                for gy in (-2000, 10000):
                    cx, cy = rot_m90(gx, gy)
                    msp.add_circle((cx, cy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((cx, cy))
            for lbl, gy in [("D-A", 0), ("D-B", 8000)]:
                for gx in (-2000, 8000):
                    cx, cy = rot_m90(gx, gy)
                    msp.add_circle((cx, cy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((cx, cy))
            tx, ty = rot_m90(3000, -4500)
            msp.add_text("一层平面图", dxfattribs={"height": 500, "layer": "PUB_TITLE"}).set_placement((tx, ty))
            doc.saveas(p)

            md = (
                "## 轴线和标高\n"
                "以首层建筑平面 D-1 轴与 D-A 轴的交点为平面原点 (0, 0)。"
                "正 X 由 D-1 轴指向 D-2 轴，两轴间距 6.000 米。"
                "正 Y 由 D-A 轴指向 D-B 轴，两轴间距 8.000 米。\n"
            )
            spec = parse_instruction(md)
            scan = scan_dxf(p, md)
            master = locate_master_frame(scan, spec)
            self.assertAlmostEqual(master["rotation_deg"], 90.0)
            self.assertAlmostEqual(master["master_axes_x"]["D-2"], 6000.0, places=1)
            self.assertAlmostEqual(master["master_axes_y"]["D-B"], 8000.0, places=1)
            views = discover_plan_views(scan, master, "architecture")
            self.assertEqual(len(views), 1)
            self.assertEqual(views[0]["floors"], [1])

    def test_title_parsing_edge_cases(self):
        t1 = parse_view_title("5.05~13.55m柱结构平面图1:100", "structure")
        self.assertEqual(t1["view_kind"], "struct_column")
        self.assertEqual(t1["elev_range_mm"], [5050.0, 13550.0])
        self.assertEqual(t1["floors"], [])  # must NOT misparse '05~13' as floors!

        t2 = parse_view_title("三~五层平面图1:100", "architecture")
        self.assertEqual(t2["view_kind"], "arch_plan")
        self.assertEqual(t2["floors"], [3, 4, 5])

        t3 = parse_view_title("竖向构件平面布置图2", "structure")
        self.assertEqual(t3["view_kind"], "struct_column")

    def test_opening_mark_parsing(self):
        r1 = _parse_mark_with_sill("C1215.12", {})
        self.assertEqual((r1["width_mm"], r1["height_mm"], r1["sill_mm"]), (1200.0, 1500.0, 1200.0))
        r2 = _parse_mark_with_sill("C2424.03'", {})
        self.assertEqual((r2["width_mm"], r2["height_mm"], r2["sill_mm"]), (2400.0, 2400.0, 300.0))
        r3 = infer_opening_dims_from_mark("C15'18'", {})
        self.assertEqual((r3["width_mm"], r3["height_mm"]), (1550.0, 1850.0))
        r4 = infer_opening_dims_from_mark("FM乙1521", {})
        self.assertEqual((r4["kind"], r4["width_mm"], r4["height_mm"]), ("door", 1500.0, 2100.0))

    def test_axis_bubbles_reject_dw_marks_and_grid_spacing_fallback(self):
        """Door/window marks must never pollute axis bubbles; unlabeled DOTE grids must still register."""
        from cad2bim.views import extract_axis_bubbles

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unlabeled_struct.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            # Bogus door/window mark inside a circle must be rejected
            msp.add_circle((500, 500), 300, dxfattribs={"layer": "WINDOW"})
            msp.add_text("M-1024", dxfattribs={"height": 200, "layer": "WINDOW_TEXT"}).set_placement((500, 500))
            # Unlabeled DOTE grid lines at x=10000+{0, 3600, 7200, 10800}, y=20000+{0, 7650, 15300}
            for x in (10000, 13600, 17200, 20800):
                msp.add_line((x, 19000), (x, 36500), dxfattribs={"layer": "DOTE"})
            for y in (20000, 27650, 35300):
                msp.add_line((9000, y), (22000, y), dxfattribs={"layer": "DOTE"})
            msp.add_text("二层梁平法施工图", dxfattribs={"height": 400, "layer": "TEXT"}).set_placement((14000, 17500))
            doc.saveas(p)

            scan = scan_dxf(p, "图纸单位为毫米。")
            bubbles = extract_axis_bubbles(scan)
            self.assertFalse(any(b[0] == "M-1024" for b in bubbles))
            master = {
                "rotation_deg": 0.0,
                "master_axes_x": {"1": 0.0, "2": 3600.0, "3": 7200.0, "4": 10800.0},
                "master_axes_y": {"A": 0.0, "B": 7650.0, "C": 15300.0},
            }
            views = discover_plan_views(scan, master, "structure")
            self.assertEqual(len(views), 1)
            self.assertAlmostEqual(views[0]["origin"][0], 10000.0, places=1)
            self.assertAlmostEqual(views[0]["origin"][1], 20000.0, places=1)
            self.assertEqual(views[0]["view_kind"], "struct_beam")

    def test_multiline_sliding_door_envelope_centering_and_breakline_stair(self):
        """3-line sliding door must center on outer envelope (not inner sub-pair); break-line stair treads must bridge."""
        from cad2bim.extract_architecture import _extract_openings, _extract_stairs_and_stair_railings

        clipped = {
            "segments": [
                # 3-line sliding door at y=1500, 1600, 1700 (x=1000..5300)
                (1000.0, 1500.0, 5300.0, 1500.0, "WINDOW", "CONTINUOUS", "L1"),
                (1000.0, 1600.0, 5300.0, 1600.0, "WINDOW", "CONTINUOUS", "L2"),
                (1000.0, 1700.0, 5300.0, 1700.0, "WINDOW", "CONTINUOUS", "L3"),
            ],
            "arcs": [],
            "inserts": [],
            "texts": [("M4321", 3150.0, 1400.0, 250.0, 0.0, "WINDOW_TEXT", "T1")],
        }
        ops = _extract_openings(clipped, [], {}, 3900.0)
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0]["kind"], "door")
        self.assertAlmostEqual(ops[0]["center"][1], 1600.0, places=1)
        self.assertAlmostEqual(ops[0]["width_mm"], 4300.0, places=1)

        # Synthetic 2-flight stair where Flight 1 has 200mm break-line gaps in 3 middle treads
        st_segs = []
        for k in range(10):
            y = 1000.0 + k * 270.0
            # Flight 2 intact: x=2200..3800
            st_segs.append((2200.0, y, 3800.0, y, "STAIR", "CONTINUOUS", f"R{k}"))
            # Flight 1 split by 200mm diagonal break-line on treads 3,4,5: x=400..2000
            if k in (3, 4, 5):
                cut = 700.0 + (k - 3) * 300.0
                st_segs.append((400.0, y, cut, y, "STAIR", "CONTINUOUS", f"L{k}a"))
                st_segs.append((cut + 200.0, y, 2000.0, y, "STAIR", "CONTINUOUS", f"L{k}b"))
            else:
                st_segs.append((400.0, y, 2000.0, y, "STAIR", "CONTINUOUS", f"L{k}"))
        st_clipped = {
            "segments": st_segs,
            "texts": [("上", 1200.0, 900.0, 250.0, 0.0, "TEXT", "TU"), ("下", 3000.0, 900.0, 250.0, 0.0, "TEXT", "TD")],
        }
        sts, rails, voids, _ = _extract_stairs_and_stair_railings(st_clipped, 0.0, 3600.0, "F1", "A01")
        self.assertEqual(len(sts), 1)
        self.assertEqual(len(sts[0]["flights"]), 2)
        # Both flights must span the full 9*270 = 2430 mm run (not truncated at break line!)
        for fl in sts[0]["flights"]:
            self.assertGreaterEqual(math.hypot(fl["p1"][0] - fl["p0"][0], fl["p1"][1] - fl["p0"][1]), 2400.0)

    def test_elevation_table_rejects_positive_foundation_and_negative_height(self):
        """Structural level table & storey graph must never accept positive foundation_z or negative storey height."""
        from cad2bim.elevations import build_storey_graph, parse_structural_level_tables
        from cad2bim.instruction_parser import AxisSpec

        fake_struct = {
            "texts": [
                ("标高Hs", 10000.0, 10000.0, 200.0, 0.0, "TEXT", "H1"),
                ("基顶", 8000.0, 9000.0, 200.0, 0.0, "TEXT", "R1"),
                ("14.350", 10000.0, 9000.0, 200.0, 0.0, "TEXT", "V1"),  # bogus positive base!
                ("1", 8000.0, 8000.0, 200.0, 0.0, "TEXT", "R2"),
                ("-0.050", 10000.0, 8000.0, 200.0, 0.0, "TEXT", "V2"),
            ]
        }
        tbl = parse_structural_level_tables(fake_struct)
        self.assertNotIn("base", tbl)

        fake_arch = {"texts": [("-1.500", 0.0, 0.0, 200.0, 0.0, "ELEV", "E1")]}
        spec = AxisSpec("地下室", ("D-1", "D-A"), ("D-1", "D-2"), ("D-A", "D-B"), 3600.0, 4700.0)
        b1_view = {"id": "A01", "view_kind": "arch_plan", "floors": [-1], "named_levels": [], "elevations_mm": [], "rotation_deg": 0.0, "bbox_rot": [0, 0, 10000, 10000]}
        sg = build_storey_graph(fake_arch, fake_struct, [b1_view], [], {"elevations": [], "sections": []}, spec, 0.0)
        self.assertLess(sg["foundation_z_mm"], -1000.0)
        for st in sg["storeys"]:
            self.assertGreater(st["height_mm"], 0.0, st)


class IFCWriterAndEvaluatorTests(unittest.TestCase):
    def _sample_model_data(self):
        return {
            "case_id": "SYN",
            "storey_graph": {
                "foundation_z_mm": -1000.0,
                "finish_delta_mm": 50.0,
                "roof_z_mm": 3600.0,
                "penthouse_top_z_mm": None,
                "storeys": [{"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": -50.0, "top_z_mm": 3600.0}],
            },
            "columns": [{"storey": "F1", "points": [(0, 0), (500, 0), (500, 500), (0, 500)], "z_bot": -1000.0, "z_top": 3550.0}],
            "beams": [{"points": [(0, 100), (5000, 100), (5000, 400), (0, 400)], "z_bot": 2950.0, "z_top": 3550.0}],
            "slabs": [
                {
                    "storey": "F1",
                    "slab_type": "FLOOR",
                    "points": [(0, 0), (5000, 0), (5000, 5000), (0, 5000)],
                    "holes": [[(1000, 1000), (2000, 1000), (2000, 2000), (1000, 2000)]],
                    "z_bot": 3430.0,
                    "z_top": 3550.0,
                }
            ],
            "walls": [{"storey": "F1", "points": [(500, 100), (4500, 100), (4500, 300), (500, 300)], "z_bot": 0.0, "z_top": 3600.0}],
            "doors": [{"storey": "F1", "mark": "M1021", "points": [(2000, 100), (3000, 100), (3000, 300), (2000, 300)], "width_mm": 1000.0, "z_bot": 0.0, "z_top": 2100.0}],
            "windows": [{"storey": "F1", "mark": "C1515", "is_curtainwall": False, "points": [(500, 4800), (2000, 4800), (2000, 5000), (500, 5000)], "width_mm": 1500.0, "z_bot": 900.0, "z_top": 2400.0}],
            "stairs": [
                {
                    "storey": "F1",
                    "flights": [{"p0": (1000.0, 1000.0), "p1": (3000.0, 1000.0), "width_mm": 1200.0, "n_steps": 8, "z_bot": 0.0, "z_top": 1800.0, "waist_mm": 150.0}],
                    "landings": [{"points": [(3000, 400), (4200, 400), (4200, 1600), (3000, 1600)], "z_bot": 1650.0, "z_top": 1800.0}],
                }
            ],
            "railings": [{"storey": "F1", "p0": (1000, 1600), "p1": (3000, 1600), "z0": 0.0, "z1": 1800.0, "height_mm": 950.0, "thickness_mm": 60.0}],
        }

    def test_ifc4_all_8_categories_valid_and_self_score_100(self):
        data = self._sample_model_data()
        # Fix flight dict syntax cleanly
        data["stairs"][0]["flights"] = [
            {"p0": (1000.0, 1000.0), "p1": (3000.0, 1000.0), "width_mm": 1200.0, "n_steps": 8, "z_bot": 0.0, "z_top": 1800.0, "waist_mm": 150.0}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "syn.ifc"
            counts = write_ifc_model(data, p)
            self.assertTrue(all(v > 0 for v in counts.values()), counts)
            # Schema validate with ifcopenshell.validate
            logger = ifcopenshell.validate.json_logger()
            model = ifcopenshell.open(str(p))
            ifcopenshell.validate.validate(model, logger)
            self.assertEqual(logger.statements, [])
            ok, issues = validate_ifc_header(model)
            self.assertTrue(ok, issues)
            # Self-evaluation MUST score 100.0 across all 8 categories!
            res = evaluate_ifc(p, p, tolerance=0.05)
            self.assertEqual(res["involved_categories"], 8)
            self.assertAlmostEqual(res["score"], 100.0, places=2)

    def test_split_wall_invariance_and_missing_category_penalty(self):
        data_whole = self._sample_model_data()
        data_whole["stairs"] = []
        data_whole["railings"] = []
        data_split = self._sample_model_data()
        data_split["stairs"] = []
        data_split["railings"] = []
        # Split the single 4m wall into two 2m walls AND split column off-grid at z=1550 (tests exact split invariance!)
        data_split["walls"] = [
            {"storey": "F1", "points": [(500, 100), (2500, 100), (2500, 300), (500, 300)], "z_bot": 0.0, "z_top": 3600.0},
            {"storey": "F1", "points": [(2500, 100), (4500, 100), (4500, 300), (2500, 300)], "z_bot": 0.0, "z_top": 3600.0},
        ]
        data_split["columns"] = [
            {"storey": "F1", "points": [(0, 0), (500, 0), (500, 500), (0, 500)], "z_bot": -1000.0, "z_top": 1550.0},
            {"storey": "F1", "points": [(0, 0), (500, 0), (500, 500), (0, 500)], "z_bot": 1550.0, "z_top": 3550.0},
        ]
        # Drop doors in split model (missing) and add a fabricated railing -> both must score 0!
        data_split["doors"] = []
        data_split["railings"] = [
            {"storey": "F1", "p0": (1000, 1600), "p1": (3000, 1600), "z0": 0.0, "z1": 1800.0, "height_mm": 950.0, "thickness_mm": 60.0}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "whole.ifc", Path(tmp) / "split.ifc"
            write_ifc_model(data_whole, p1)
            write_ifc_model(data_split, p2)
            res = evaluate_ifc(p2, p1, tolerance=0.05)
            self.assertAlmostEqual(res["categories"]["wall"]["f1"], 1.0, places=3)
            self.assertAlmostEqual(res["categories"]["column"]["f1"], 1.0, places=3)
            self.assertEqual(res["categories"]["door"]["f1"], 0.0)
            self.assertEqual(res["categories"]["door"]["status"], "missing")
            self.assertEqual(res["categories"]["railing"]["f1"], 0.0)
            self.assertEqual(res["categories"]["railing"]["status"], "fabricated")
            self.assertEqual(res["involved_categories"], 7)

    def test_evaluator_rejects_invalid_unit_and_axis_only_geometry(self):
        """Missing SI unit or Axis-only geometry must score 0 with valid=False."""
        from ifcopenshell.api import aggregate, context, geometry, project, root, spatial, unit

        with tempfile.TemporaryDirectory() as tmp:
            ref_p = Path(tmp) / "ref.ifc"
            write_ifc_model(self._sample_model_data(), ref_p)

            # 1. Invalid length unit (feet/no SI unit)
            p_bad_unit = Path(tmp) / "bad_unit.ifc"
            f1 = project.create_file(version="IFC4")
            root.create_entity(f1, ifc_class="IfcProject", name="NoUnit")
            f1.write(str(p_bad_unit))
            r1 = evaluate_ifc(p_bad_unit, ref_p, tolerance=0.05)
            self.assertFalse(r1["valid"])
            self.assertEqual(r1["score"], 0.0)

            # 2. Valid SI unit, but Axis-only representation (no Body!)
            p_axis = Path(tmp) / "axis_only.ifc"
            f2 = project.create_file(version="IFC4")
            pr = root.create_entity(f2, ifc_class="IfcProject", name="AxisOnly")
            unit.assign_unit(f2, units=[unit.add_si_unit(f2, unit_type="LENGTHUNIT", prefix="MILLI")])
            ctx = context.add_context(f2, context_type="Model")
            ax_ctx = context.add_context(f2, context_type="Model", context_identifier="Axis", target_view="GRAPH_VIEW", parent=ctx)
            st = root.create_entity(f2, ifc_class="IfcBuildingStorey", name="F1")
            aggregate.assign_object(f2, products=[st], relating_object=pr)
            wl = root.create_entity(f2, ifc_class="IfcWall", name="W1")
            pl = f2.createIfcPolyline([f2.createIfcCartesianPoint((0.0, 0.0)), f2.createIfcCartesianPoint((4000.0, 0.0))])
            rep = f2.createIfcShapeRepresentation(ax_ctx, "Axis", "Curve2D", [pl])
            wl.Representation = f2.createIfcProductDefinitionShape(None, None, [rep])
            geometry.edit_object_placement(f2, product=wl)
            spatial.assign_container(f2, products=[wl], relating_structure=st)
            f2.write(str(p_axis))
            r2 = evaluate_ifc(p_axis, ref_p, tolerance=0.05)
            self.assertFalse(r2["valid"])
            self.assertEqual(r2["score"], 0.0)


class LLMReviewAndAntiCheatingTests(unittest.TestCase):
    def test_offline_by_default_and_mock_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            odir = Path(tmp)
            summary = {"storey_graph": {"storeys": [{"arch_z_mm": 0.0}]}, "ifc_counts": {"wall": 10}, "notes": []}
            # Offline must never perform network requests
            res_off = run_optional_review(odir, summary, live=False)
            self.assertEqual(res_off["status"], "not_called")
            # Mock transport + cache reuse
            valid_resp = {"choices": [{"message": {"content": json.dumps({"findings": [{"id": "C1", "issue": "missing_category", "priority": 3, "reason": "check"}]})}}]}
            res_on = run_optional_review(odir, summary, live=True, config=LLMConfig(provider="mock", model="test"), transport=lambda b: valid_resp)
            self.assertEqual(res_on["status"], "ok")
            self.assertEqual(len(res_on["findings"]), 1)
            # Second call hits cache without invoking transport
            res_cached = run_optional_review(odir, summary, live=True, config=LLMConfig(provider="mock", model="test"), transport=lambda b: self.fail("should use cache"))
            self.assertEqual(res_cached["findings"], res_on["findings"])

    def test_reject_invalid_llm_findings(self):
        pkt = {"facts": [{"id": "C1"}]}
        for bad in [
            {"findings": [{"id": "FAKE", "issue": "axis", "priority": 1, "reason": "x"}]},
            {"findings": [{"id": "C1", "issue": "modify_coords", "priority": 1, "reason": "x"}]},
            {"findings": [{"id": "C1", "issue": "axis", "priority": 9, "reason": "x"}]},
        ]:
            with self.assertRaises(ValueError):
                validate_review_response(bad, pkt)

    def test_pipeline_source_never_references_reference_ifc(self):
        """Anti-cheating audit: modeling modules must NEVER read or reference reference.ifc in executable code."""
        import ast

        modeling_files = [
            "scanner.py",
            "instruction_parser.py",
            "views.py",
            "elevations.py",
            "geometry_utils.py",
            "extract_structure.py",
            "extract_architecture.py",
            "ifc_writer.py",
            "qa_checks.py",
            "llm_review.py",
            "pipeline.py",
        ]
        pkg_dir = START_DIR / "cad2bim"
        for fname in modeling_files:
            tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"), filename=fname)
            # Strip module/function/class docstrings, then check every remaining string literal
            doc_nodes = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                        doc_nodes.add(id(node.body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                    self.assertNotIn("reference.ifc", node.value.lower(), f"{fname} must not access reference.ifc")


class V05AuditRegressionTests(unittest.TestCase):
    """Targeted positive & negative tests for every GPT audit P0/P1, QA, LLM, and Evaluator fix."""

    def test_decimal_elevation_titles_and_negative_clause_filters(self):
        # Positive decimal-elevation structural titles (Prelim 003/007/009) & symbolic Hm (Prelim 008)
        t_pos = parse_view_title("3.550梁平面布置图1:100", "structure")
        self.assertEqual(t_pos["view_kind"], "struct_beam")
        self.assertEqual(t_pos["elevations_mm"], [3550.0])

        t_hm = parse_view_title("标高Hm梁配筋图", "structure")
        self.assertEqual(t_hm["view_kind"], "struct_beam")
        self.assertEqual(t_hm["symbolic_elev"], "H")

        t_b1 = parse_view_title("地下一层柱平面布置图", "structure")
        self.assertEqual(t_b1["view_kind"], "struct_column")
        self.assertEqual(t_b1["floors"], [-1])

        t_diag = parse_view_title("负一层防火分区平面图1:100", "architecture")
        self.assertEqual(t_diag["view_kind"], "diagram")

        t_st = parse_view_title("楼电梯一层平面图", "architecture")
        self.assertEqual(t_st["view_kind"], "arch_stair_detail")

        t_anc = parse_view_title("预埋锚栓平面布置图", "structure")
        self.assertEqual(t_anc["view_kind"], "detail")

        # Negative clause-numbered notes must NOT become active structural plans
        t_clause = parse_view_title("3.2 梁板混凝土强度等级为C30，详见总说明。", "structure")
        self.assertEqual(t_clause["view_kind"], "unknown")

    def test_true_iou_dedup_preserves_nested_footing_and_slab(self):
        from shapely.geometry import box
        from cad2bim.geometry_utils import dedup_polygons_by_iou

        big_slab = box(0, 0, 10000, 10000)
        small_footing = box(1000, 1000, 2500, 2500)
        dup_footing = box(1020, 1020, 2510, 2510)
        # Default true IoU keeps BOTH big_slab and small_footing while dropping near-identical dup_footing!
        kept = dedup_polygons_by_iou([{"poly": big_slab}, {"poly": small_footing}, {"poly": dup_footing}], iou_thresh=0.6)
        self.assertEqual(len(kept), 2)
        areas = sorted(round(it["poly"].area, 0) for it in kept)
        self.assertEqual(areas, [2250000.0, 100000000.0])

    def test_scanner_xref_layer_normalization_and_unhandled_counter(self):
        from cad2bim.scanner import normalize_layer_name

        self.assertEqual(normalize_layer_name("$0$STAIR"), "STAIR")
        self.assertEqual(normalize_layer_name("XREF-1$0$A-WALL"), "A-WALL")
        self.assertEqual(normalize_layer_name("A-WALL"), "A-WALL")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "xref.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            msp.add_line((0, 0), (3000, 0), dxfattribs={"layer": "$0$WALL"})
            msp.add_point((100, 100), dxfattribs={"layer": "0"})
            doc.saveas(p)
            scan = scan_dxf(p, "图纸单位为毫米。")
            self.assertIn("WALL", scan["meta"]["normalized_layers"])
            self.assertGreaterEqual(scan["meta"]["unhandled_entities"].get("POINT", 0), 1)

    def test_full_span_renumbered_grid_alignment(self):
        """Structural plan renumbering frame axes 1..5 across 0..36 m while master has 1..7 must register with ~0 mm residual."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "renum.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            # Master has X axes: 1=0, 2=4000, 3=9000, 4=18000, 5=27000, 6=32000, 7=36000 (span=36000)
            # Structural plan omits stairwell axes 2 and 6 and renumbers 1..5 at 0, 9000, 18000, 27000, 36000!
            ox, oy = 50000.0, 20000.0
            for lbl, gx in [("1", 0), ("2", 9000), ("3", 18000), ("4", 27000), ("5", 36000)]:
                msp.add_line((ox + gx, oy - 1000), (ox + gx, oy + 16000), dxfattribs={"layer": "DOTE"})
                for gy in (-2500, 17500):
                    msp.add_circle((ox + gx, oy + gy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((ox + gx, oy + gy))
            for lbl, gy in [("A", 0), ("B", 7500), ("C", 15000)]:
                msp.add_line((ox - 1000, oy + gy), (ox + 37000, oy + gy), dxfattribs={"layer": "DOTE"})
                for gx in (-2500, 38500):
                    msp.add_circle((ox + gx, oy + gy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((ox + gx, oy + gy))
            msp.add_text("二层梁平法施工图", dxfattribs={"height": 500, "layer": "TEXT"}).set_placement((ox + 18000, oy - 5500))
            doc.saveas(p)

            scan = scan_dxf(p, "图纸单位为毫米。")
            master = {
                "rotation_deg": 0.0,
                "master_axes_x": {"1": 0.0, "2": 4000.0, "3": 9000.0, "4": 18000.0, "5": 27000.0, "6": 32000.0, "7": 36000.0},
                "master_axes_y": {"A": 0.0, "B": 7500.0, "C": 15000.0},
            }
            views = discover_plan_views(scan, master, "structure")
            self.assertEqual(len(views), 1)
            self.assertAlmostEqual(views[0]["origin"][0], ox, delta=5.0)
            self.assertAlmostEqual(views[0]["origin"][1], oy, delta=5.0)
            self.assertLessEqual(views[0].get("max_grid_residual_mm", 999.0), 5.0)

    def test_column_z_range_chinese_numbers_and_no_high_zone_leakage(self):
        from cad2bim.extract_structure import _resolve_column_z_range

        sg = {
            "foundation_z_mm": -6000.0,
            "roof_z_mm": 32900.0,
            "penthouse_top_z_mm": 36200.0,
            "storeys": [
                {"key": "B1", "floor_num": -1, "arch_z_mm": -5500.0, "struct_z_mm": -5600.0, "top_z_mm": 0.0, "is_roof": False},
                {"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": -100.0, "top_z_mm": 4500.0, "is_roof": False},
                {"key": "F5", "floor_num": 5, "arch_z_mm": 17000.0, "struct_z_mm": 16900.0, "top_z_mm": 21000.0, "is_roof": False},
                {"key": "F8", "floor_num": 8, "arch_z_mm": 29000.0, "struct_z_mm": 28900.0, "top_z_mm": 33000.0, "is_roof": False},
                {"key": "RF", "floor_num": 9, "arch_z_mm": 33000.0, "struct_z_mm": 32900.0, "top_z_mm": 36200.0, "is_roof": True},
            ],
        }
        v_hi = {"title": "五~八层柱平面布置图", "view_kind": "struct_column", "floors": [5, 6, 7, 8], "elev_range_mm": None, "elevations_mm": []}
        zr_hi = _resolve_column_z_range(v_hi, sg)
        self.assertIsNotNone(zr_hi)
        self.assertGreaterEqual(zr_hi[0], 16800.0)  # Must NEVER leak down to B1/F1!
        self.assertAlmostEqual(zr_hi[1], 32900.0, delta=200.0)

        v_b1 = {"title": "基础顶~地下室顶板柱平面布置图", "view_kind": "struct_column", "floors": [-1], "elev_range_mm": None, "elevations_mm": []}
        zr_b1 = _resolve_column_z_range(v_b1, sg)
        self.assertIsNotNone(zr_b1)
        self.assertAlmostEqual(zr_b1[0], -6000.0, delta=50.0)
        self.assertLessEqual(zr_b1[1], 100.0)

    def test_qa_checks_exact_dup_dedup_and_diagnostics(self):
        from cad2bim.qa_checks import build_geometric_qa_report, dedup_exact_model_elements

        w1 = {"storey": "F1", "points": [(0, 0), (4000, 0), (4000, 200), (0, 200)], "z_bot": 0.0, "z_top": 3600.0, "view_id": "A01"}
        w1_dup = {"storey": "F1", "points": [(0.02, 0.0), (4000.0, 0.0), (4000.0, 200.0), (0.0, 200.0)], "z_bot": 0.0, "z_top": 3600.0, "view_id": "A01"}
        w2 = {"storey": "F1", "points": [(0, 2000), (4000, 2000), (4000, 2200), (0, 2200)], "z_bot": 0.0, "z_top": 3600.0, "view_id": "A01"}
        model = {
            "walls": [w1, w1_dup, w2],
            "doors": [],
            "windows": [],
            "columns": [],
            "beams": [],
            "slabs": [],
            "stairs": [],
            "railings": [],
        }
        deduped, sup = dedup_exact_model_elements(model)
        self.assertEqual(len(deduped["walls"]), 2)
        self.assertEqual(sup.get("wall"), 1)

        sg = {
            "storeys": [
                {"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": -50.0, "top_z_mm": 3600.0, "is_roof": False},
                {"key": "F2", "floor_num": 2, "arch_z_mm": 3600.0, "struct_z_mm": 3550.0, "top_z_mm": 7200.0, "is_roof": False},
            ]
        }
        fake_scan = {"segments": [], "texts": [], "inserts": [], "meta": {"layers": {"$0$WALL": 5}, "unhandled_entities": {"POINT": 2}}}
        arch_views = [{"id": "A01", "view_kind": "arch_plan", "title": "一层", "max_grid_residual_mm": 85.0, "axis_warnings": ["high residual"]}]
        struct_views = [{"id": "S01", "view_kind": "unknown", "title": "", "max_grid_residual_mm": 0.0, "axis_warnings": []}]
        qa = build_geometric_qa_report(
            fake_scan, fake_scan, arch_views, struct_views, sg, deduped,
            {"beam": 0, "slab": 1, "column": 4, "wall": 2, "door": 1, "window": 1, "stair": 0, "railing": 1},
            dup_suppressed=sup,
        )
        codes = {a["code"] for a in qa["anomalies"]}
        self.assertIn("axis_residual_over_50mm", codes)
        self.assertIn("missing_categories", codes)
        self.assertIn("beam_storey_gaps", codes)
        self.assertIn("stair_continuity_gaps", codes)
        self.assertIn("exact_duplicates_suppressed", codes)
        self.assertEqual(qa["unused_views"][0]["reason"], "no_title_bound_in_viewport")

    def test_llm_provider_presets_secret_redaction_and_stage1_evidence_gate(self):
        from cad2bim.llm_review import (
            build_qa_summary_packet,
            disambiguate_ambiguous_views,
            redact_secrets,
        )

        # Provider presets & env override
        cfg_q = LLMConfig.from_env_and_args(provider="qwen")
        self.assertEqual(cfg_q.api_key_env, "DASHSCOPE_API_KEY")
        self.assertIn("dashscope", cfg_q.base_url)
        with patch.dict("os.environ", {"CAD2BIM_LLM_PROVIDER": "openai_compat", "CAD2BIM_LLM_MODEL": "intranet-72b"}):
            cfg_env = LLMConfig.from_env_and_args()
            self.assertEqual(cfg_env.model, "intranet-72b")
            self.assertEqual(cfg_env.provider, "openai_compat")

        # Secret redaction
        scrubbed = redact_secrets("Error Bearer sk-secret1234567890 failed", "sk-secret1234567890")
        self.assertNotIn("sk-secret1234567890", scrubbed)

        # Stage-1 evidence & geometric verification gate
        with tempfile.TemporaryDirectory() as tmp:
            odir = Path(tmp)
            sg = {"storeys": [{"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": 0.0, "is_roof": False}]}
            # Build 25 segments in S01 (beam) and 25 segments in S04 (S-AZ shear-wall edge members)
            s_segs = [(100.0, 100.0 + k * 50, 1000.0, 100.0 + k * 50, "S-KL", "CONT", f"B{k}") for k in range(25)]
            s_segs += [(5100.0, 100.0 + k * 50, 5500.0, 100.0 + k * 50, "S-AZ", "CONT", f"Z{k}") for k in range(25)]
            s_scan = {"segments": s_segs, "texts": [("标高±0.000m梁配筋图", 0, 0, 300, 0, "S-TEXT", "T1")]}
            a_scan = {"segments": [], "texts": []}
            s_views = [
                {"id": "S01", "view_kind": "unknown", "title": "", "rotation_deg": 0.0, "bbox_rot": [0, 0, 2000, 2000], "elevations_mm": [], "floors": []},
                {"id": "S04", "view_kind": "unknown", "title": "", "rotation_deg": 0.0, "bbox_rot": [5000, 0, 7000, 2000], "elevations_mm": [], "floors": []},
            ]
            # Offline must NOT invoke transport
            r_off = disambiguate_ambiguous_views(odir, [], s_views, a_scan, s_scan, sg, live=False, transport=lambda b: self.fail("offline"))
            self.assertEqual(r_off["status"], "not_called")
            self.assertEqual(s_views[0]["view_kind"], "unknown")

            # Live with mock transport: 1 valid + 3 invalid proposals (hallucinated evidence, bad elev, S-AZ guard)
            mock_payload = {
                "proposals": [
                    {"view_id": "S01", "view_kind": "struct_beam", "elevations_mm": [0.0], "floors": [], "evidence": "标高±0.000m梁配筋图", "confidence": 0.92},
                    {"view_id": "S04", "view_kind": "struct_column", "elevations_mm": [0.0], "floors": [], "evidence": "标高±0.000m梁配筋图", "confidence": 0.95},
                    {"view_id": "S04", "view_kind": "struct_beam", "elevations_mm": [0.0], "floors": [], "evidence": "HALLUCINATED_TITLE", "confidence": 0.99},
                    {"view_id": "S01", "view_kind": "struct_beam", "elevations_mm": [99999.0], "floors": [], "evidence": "标高±0.000m梁配筋图", "confidence": 0.90},
                ]
            }
            r_on = disambiguate_ambiguous_views(
                odir, [], s_views, a_scan, s_scan, sg,
                live=True,
                config=LLMConfig(provider="mock", model="test"),
                transport=lambda b: {"choices": [{"message": {"content": json.dumps(mock_payload)}}]},
            )
            self.assertEqual(r_on["status"], "ok")
            self.assertEqual(len(r_on["accepted"]), 1)
            self.assertEqual(r_on["accepted"][0]["view_id"], "S01")
            self.assertEqual(len(r_on["rejected"]), 3)
            self.assertEqual(s_views[0]["view_kind"], "struct_beam")
            self.assertEqual(s_views[1]["view_kind"], "unknown")  # S-AZ blocked!

        # Stage-2 packet carries deterministic QA report facts
        pkt = build_qa_summary_packet(
            {
                "storey_graph": {"storeys": [{"arch_z_mm": 0.0}]},
                "ifc_counts": {"wall": 10},
                "notes": [],
                "qa_report": {
                    "axis_registration": {"total_views": 2, "max_residual_mm": 0.0, "views_over_50mm": 0},
                    "geometry_sanity": {"exact_duplicates_suppressed": {"wall": 3}},
                    "anomalies": [{"id": "G1", "code": "exact_duplicates_suppressed", "severity": "info", "summary": "ok", "detail": {}}],
                },
            }
        )
        ids = {f["id"] for f in pkt["facts"]}
        self.assertTrue({"E1", "C1", "A1", "S1", "G1"}.issubset(ids))

    def test_evaluator_determinism_1_vs_8_threads(self):
        import numpy as np
        from cad2bim.evaluator import CATEGORIES, extract_category_points

        base_test = IFCWriterAndEvaluatorTests()
        data = base_test._sample_model_data()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "det.ifc"
            write_ifc_model(data, p)
            pts1, _ = extract_category_points(p, spacing=0.055, n_threads=1)
            pts8, _ = extract_category_points(p, spacing=0.055, n_threads=8)
            for c in CATEGORIES:
                self.assertTrue(np.array_equal(pts1[c], pts8[c]), f"Mismatch for category {c} between 1 and 8 threads")

    def test_evaluator_standardcase_inheritance_and_landing_priority(self):
        from ifcopenshell.api import aggregate, project, root
        from cad2bim.evaluator import _build_parent_map, _classify_element

        f = project.create_file(version="IFC4")
        stair = root.create_entity(f, ifc_class="IfcStair", name="ST1")
        sl_land = root.create_entity(f, ifc_class="IfcSlabStandardCase", name="SL_LAND")
        sl_land.PredefinedType = "LANDING"
        sl_stair_child = root.create_entity(f, ifc_class="IfcSlabStandardCase", name="SL_CHILD")
        aggregate.assign_object(f, products=[sl_stair_child], relating_object=stair)
        sl_floor = root.create_entity(f, ifc_class="IfcSlabStandardCase", name="SL_FLR")
        sl_floor.PredefinedType = "FLOOR"
        bm = root.create_entity(f, ifc_class="IfcBeamStandardCase", name="BM1")
        col = root.create_entity(f, ifc_class="IfcColumnStandardCase", name="COL1")
        wl = root.create_entity(f, ifc_class="IfcWallStandardCase", name="WL1")
        dr = root.create_entity(f, ifc_class="IfcDoorStandardCase", name="DR1")
        wn = root.create_entity(f, ifc_class="IfcWindowStandardCase", name="WN1")

        parents = _build_parent_map(f)
        self.assertEqual(_classify_element(sl_land, parents), "stair")
        self.assertEqual(_classify_element(sl_stair_child, parents), "stair")
        self.assertEqual(_classify_element(sl_floor, parents), "slab")
        self.assertEqual(_classify_element(bm, parents), "beam")
        self.assertEqual(_classify_element(col, parents), "column")
        self.assertEqual(_classify_element(wl, parents), "wall")
        self.assertEqual(_classify_element(dr, parents), "door")
        self.assertEqual(_classify_element(wn, parents), "window")

    def test_evaluator_standalone_thin_door_host_wall_projection(self):
        """GPT §4 80mm thin-door probe: standalone 40mm door flush with 200mm wall projects to wall mid-plane;
        freestanding door with NO wall does NOT loosen 50mm tolerance!"""
        base = IFCWriterAndEvaluatorTests()._sample_model_data()
        for k in ("columns", "beams", "slabs", "windows", "stairs", "railings"):
            base[k] = []

        # Reference: 200mm thick door (y=100..300) inside 200mm wall (y=100..300)
        ref_data = json.loads(json.dumps(base))
        # Pred A (with host wall): 40mm thin door flush on one side (y=100..140 -> midplane shifted 80mm!)
        pred_hosted = json.loads(json.dumps(base))
        pred_hosted["doors"][0]["points"] = [(2000, 100), (3000, 100), (3000, 140), (2000, 140)]
        # Pred B (NO host wall): same 40mm thin door freestanding -> must NOT loosen 50mm tolerance!
        pred_orphan = json.loads(json.dumps(pred_hosted))
        pred_orphan["walls"] = []

        with tempfile.TemporaryDirectory() as tmp:
            p_ref = Path(tmp) / "ref.ifc"
            p_hosted = Path(tmp) / "hosted.ifc"
            p_orphan = Path(tmp) / "orphan.ifc"
            write_ifc_model(ref_data, p_ref)
            write_ifc_model(pred_hosted, p_hosted)
            write_ifc_model(pred_orphan, p_orphan)

            r_hosted = evaluate_ifc(p_hosted, p_ref, tolerance=0.05)
            self.assertAlmostEqual(r_hosted["categories"]["door"]["f1"], 1.0, places=3)
            self.assertEqual(r_hosted["pred_meta"]["standalone_openings_projected_to_wall"], 1)

            r_orphan = evaluate_ifc(p_orphan, p_ref, tolerance=0.05)
            self.assertEqual(r_orphan["categories"]["door"]["f1"], 0.0)
            self.assertEqual(r_orphan["pred_meta"]["standalone_openings_without_host_wall"], 1)

    def test_evaluator_railing_gap_bridging_199_200_201_diagonal_and_corner(self):
        import numpy as np
        from cad2bim.evaluator import _bridge_railing_gaps

        # 199 mm and 200 mm bridged; 201 mm and 275 mm NOT bridged
        b199 = _bridge_railing_gaps(np.array([[0.0, 0.0, 1.0], [0.199, 0.0, 1.0]], dtype=np.float32), 0.055, 0.20)
        b200 = _bridge_railing_gaps(np.array([[0.0, 0.0, 1.0], [0.200, 0.0, 1.0]], dtype=np.float32), 0.055, 0.20)
        b201 = _bridge_railing_gaps(np.array([[0.0, 0.0, 1.0], [0.201, 0.0, 1.0]], dtype=np.float32), 0.055, 0.20)
        b275 = _bridge_railing_gaps(np.array([[0.0, 0.0, 1.0], [0.275, 0.0, 1.0]], dtype=np.float32), 0.055, 0.20)
        self.assertGreater(len(b199), 2)
        self.assertGreater(len(b200), 2)
        self.assertEqual(len(b201), 2)
        self.assertEqual(len(b275), 2)

        # Diagonal 45-degree 156 mm gap MUST be bridged along the diagonal!
        b_diag = _bridge_railing_gaps(np.array([[0.0, 0.0, 1.0], [0.110, 0.110, 1.0]], dtype=np.float32), 0.055, 0.20)
        self.assertGreater(len(b_diag), 2)
        # All bridged points lie on x == y
        self.assertTrue(np.allclose(b_diag[:, 0], b_diag[:, 1], atol=1e-4))

        # 90-degree corner: (0,0)-(0.14,0) and (0,0)-(0,0.14) bridged, NO diagonal shortcut near (0.07, 0.07)!
        corner = np.array([[0.0, 0.0, 1.0], [0.14, 0.0, 1.0], [0.0, 0.14, 1.0]], dtype=np.float32)
        b_corner = _bridge_railing_gaps(corner, 0.055, 0.20)
        self.assertGreater(len(b_corner), 3)
        diag_shortcuts = [pt for pt in b_corner if pt[0] > 0.02 and pt[1] > 0.02]
        self.assertEqual(len(diag_shortcuts), 0, f"Unexpected corner diagonal shortcut: {diag_shortcuts}")

    def test_run_completeness_reporting_partial_failure(self):
        from cad2bim.run import build_completeness_summary

        c_inc = build_completeness_summary(
            ["001", "002", "003"],
            {"001": {"schema_validation_issues": 0}, "002": {"error": "RuntimeError: boom"}},
            single_case_mode=False,
        )
        self.assertFalse(c_inc["is_complete_suite"])
        self.assertEqual(c_inc["succeeded_cases"], ["001"])
        self.assertEqual(c_inc["failed_cases"], ["002"])
        self.assertEqual(c_inc["missing_cases"], ["003"])

        c_ok = build_completeness_summary(
            ["001", "002"],
            {"001": {"schema_validation_issues": 0}, "002": {"schema_validation_issues": 0}},
            single_case_mode=False,
        )
        self.assertTrue(c_ok["is_complete_suite"])

    def test_per_bay_slab_thickness_h0_void_and_rebar_note_filter(self):
        from shapely.geometry import box
        from cad2bim.extract_structure import extract_slabs_and_foundations

        # 3 adjacent bays spanning X=0..15000, Y=0..6000 (each 5000x6000):
        # Bay 1 (0..5000): h=120, Bay 2 (5000..10000): h=340 hollow bay, Bay 3 (10000..15000): h=0 void on F2 (solid on F1)
        def _make_beam(x0, y0, x1, y1, zb, zt):
            dx, dy = x1 - x0, y1 - y0
            L = max(1.0, math.hypot(dx, dy))
            nx, ny = -dy / L * 125.0, dx / L * 125.0
            pts = [(x0 - nx, y0 - ny), (x1 - nx, y1 - ny), (x1 + nx, y1 + ny), (x0 + nx, y0 + ny)]
            return {"p0": (x0, y0), "p1": (x1, y1), "points": pts, "z_bot": zb, "z_top": zt}

        beams = []
        for z_top in (0.0, 3950.0):
            # Horizontal perimeter beams
            beams.append(_make_beam(0.0, 0.0, 15000.0, 0.0, z_top - 500.0, z_top))
            beams.append(_make_beam(0.0, 6000.0, 15000.0, 6000.0, z_top - 500.0, z_top))
            # Vertical bay divider beams at X=0, 5000, 10000, 15000
            for gx in (0.0, 5000.0, 10000.0, 15000.0):
                beams.append(_make_beam(gx, 0.0, gx, 6000.0, z_top - 500.0, z_top))

        texts = [
            # Rebar spacing note '@200(板厚120)' MUST yield 120 mm, NEVER 200 mm!
            ("图中未注明的板支座上部筋为Φ8@200(板厚120)", 1000.0, -500.0, 250.0, 0.0, "S-TEXT", "T0"),
            ("h=120", 2500.0, 3000.0, 250.0, 0.0, "S-SLAB", "T1"),
            ("h=120", 2200.0, 2000.0, 250.0, 0.0, "S-SLAB", "T2"),
            ("h=340", 7500.0, 3000.0, 250.0, 0.0, "S-SLAB", "T3"),
            ("h=0", 12500.0, 3000.0, 250.0, 0.0, "S-SLAB", "T4"),
        ]
        s_scan = {"lines": [], "polylines": [], "arcs": [], "circles": [], "texts": texts, "leaders": [], "hatches": [], "solids": [], "inserts": [], "dimensions": []}
        s_views = [
            {
                "id": "S01",
                "view_kind": "struct_slab",
                "title": "一层板配筋图",
                "elevations_mm": [0.0],
                "floors": [1],
                "named_levels": [],
                "rotation_deg": 0.0,
                "origin": (0.0, 0.0),
                "bbox_rot": (-2000.0, -2000.0, 17000.0, 8000.0),
                "grid_bbox_global": (0.0, 0.0, 15000.0, 6000.0),
            },
            {
                "id": "S02",
                "view_kind": "struct_slab",
                "title": "3.950m板配筋图",
                "elevations_mm": [3950.0],
                "floors": [2],
                "named_levels": [],
                "rotation_deg": 0.0,
                "origin": (0.0, 0.0),
                "bbox_rot": (-2000.0, -2000.0, 17000.0, 8000.0),
                "grid_bbox_global": (0.0, 0.0, 15000.0, 6000.0),
            },
        ]
        sg = {
            "foundation_z_mm": -1000.0,
            "roof_z_mm": 8000.0,
            "use_struct_slab_elev": False,
            "storeys": [
                {"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": 0.0, "top_z_mm": 4000.0, "is_roof": False},
                {"key": "F2", "floor_num": 2, "arch_z_mm": 4000.0, "struct_z_mm": 3950.0, "top_z_mm": 8000.0, "is_roof": False},
                {"key": "RF", "floor_num": 3, "arch_z_mm": 8000.0, "struct_z_mm": 7950.0, "top_z_mm": 9200.0, "is_roof": True},
            ],
        }
        fp_full = box(0.0, 0.0, 15000.0, 6000.0)
        slabs = extract_slabs_and_foundations(
            s_scan,
            s_views,
            sg,
            columns=[],
            beams=beams,
            arch_footprints_by_storey={"F1": fp_full, "F2": fp_full},
            stair_voids_by_storey={},
        )
        f2_slabs = [s for s in slabs if s["storey"] == "F2"]
        f2_thks = sorted(round(s["thickness_mm"], 1) for s in f2_slabs)
        self.assertIn(120.0, f2_thks)
        self.assertIn(340.0, f2_thks)
        self.assertNotIn(200.0, f2_thks)
        # h=0 bay (X=10000..15000) must be voided on F2 (total F2 area ~ 60 m^2, not 90 m^2), kept on F1 (~ 90 m^2)
        from shapely.geometry import Polygon as ShpPoly
        f2_area = sum(ShpPoly(s["points"]).area for s in f2_slabs)
        f1_area = sum(ShpPoly(s["points"]).area for s in slabs if s["storey"] == "F1")
        self.assertLess(f2_area, 72e6)
        self.assertGreater(f1_area, 82e6)

    def test_beam_soffit_opening_alignment_and_low_sill_guardrail_guard(self):
        from shapely.geometry import box
        from cad2bim.extract_architecture import (
            _align_openings_to_overhead_beams,
            _extract_low_sill_window_guardrails,
        )

        # Ceiling beam along Y=0, X=0..10000 with soffit at z_bot=3100 (rel 3100 on F1 0..3900)
        beams = [{"p0": (0.0, 0.0), "p1": (10000.0, 0.0), "z_bot": 3100.0, "z_top": 3850.0}]
        win_default = {
            "kind": "window", "mark": "C3027", "p0": (1000.0, 0.0), "p1": (4000.0, 0.0),
            "center": (2500.0, 0.0), "angle_deg": 0.0, "width_mm": 3000.0, "thickness_mm": 200.0,
            "sill_mm": 900.0, "height_mm": 2700.0, "raw_height_mm": 2700.0, "sill_source": "default",
            "points": [(1000, -100), (4000, -100), (4000, 100), (1000, 100)], "handle": "W1",
        }
        win_explicit = dict(win_default, mark="C3027E", p0=(5000.0, 0.0), p1=(8000.0, 0.0), center=(6500.0, 0.0), sill_source="schedule_sill", handle="W2")
        win_no_beam = dict(win_default, mark="C3027N", p0=(1000.0, 5000.0), p1=(4000.0, 5000.0), center=(2500.0, 5000.0), handle="W3")
        cw_under_beam = dict(win_default, kind="curtainwall", mark="MQ1", p0=(1000.0, 0.0), p1=(4000.0, 0.0), sill_mm=0.0, height_mm=3900.0, raw_height_mm=3900.0, handle="CW1")

        aligned = _align_openings_to_overhead_beams([win_default, win_explicit, win_no_beam, cw_under_beam], beams, 0.0, 3900.0)
        by_h = {op["handle"]: op for op in aligned}
        # Default-sill window drops head flush to beam soffit (3100 - 2700 = 400 mm)
        self.assertEqual(by_h["W1"]["sill_mm"], 400.0)
        self.assertEqual(by_h["W1"]["sill_source"], "beam_soffit")
        # Explicit schedule-sill window is preserved untouched
        self.assertEqual(by_h["W2"]["sill_mm"], 900.0)
        # Window without overhead beam is preserved untouched
        self.assertEqual(by_h["W3"]["sill_mm"], 900.0)
        # Curtain wall clamps height to overhead beam soffit (no clash!)
        self.assertEqual(by_h["CW1"]["height_mm"], 3100.0)

        # Low-sill guardrail must NOT hallucinate on inferred beam_soffit sill, but MUST emit for explicit mark_sill <= 600
        fp = box(0.0, 0.0, 10000.0, 8000.0)
        win_explicit_low = dict(win_default, sill_mm=400.0, sill_source="mark_sill", handle="W_LOW")
        rails_inferred = _extract_low_sill_window_guardrails([by_h["W1"]], fp, [], 0.0, "F1", "A01")
        rails_explicit = _extract_low_sill_window_guardrails([win_explicit_low], fp, [], 0.0, "F1", "A01")
        self.assertEqual(len(rails_inferred), 0)
        self.assertEqual(len(rails_explicit), 1)

    def test_16g101_beam_shorthand_stacked_dz_local_override_and_collinear_propagation(self):
        from cad2bim.extract_structure import _parse_view_beam_annotations, extract_beams

        texts = [
            # Full gable beam label + 16G101 stacked '(+1.000)' at 1580 mm distance
            ("WKL2(1) 400x1800", 15000.0, 5000.0, 300.0, 90.0, "S_BEAMDIMMASSVER", "T1"),
            ("(+1.000)", 16350.0, 4180.0, 300.0, 90.0, "S_BEAMDIMMASSVER", "T2"),
            # Repeated shorthand mark 'WKL2(1)' + its own '(+1.000)'
            ("WKL2(1)", 26000.0, 4500.0, 300.0, 90.0, "S_BEAMDIMMASSVER", "T3"),
            ("(+1.000)", 26450.0, 4800.0, 300.0, 90.0, "S_BEAMDIMMASSVER", "T4"),
            # 3-span continuous beam WKL1(3) 250x600 with middle-span local override 250x400
            ("WKL1(3) 250x600", 8600.0, 3500.0, 300.0, 90.0, "S_BEAMDIMMASSVER", "T5"),
            ("250x400", 8700.0, 9500.0, 300.0, 90.0, "S_BEAMDIMLOCALVER", "T6"),
        ]
        annos = _parse_view_beam_annotations(texts)
        wkl2s = [a for a in annos if a["mark"] == "WKL2(1)"]
        self.assertEqual(len(wkl2s), 2)
        for a in wkl2s:
            self.assertEqual((a["b"], a["h"], a["dz"]), (400, 1800, 1000.0))

        # Build parallel beam edge lines:
        # - X=9000 (w=250): 3 collinear spans Y=500..7000, 7500..11500 (local 250x400), 12000..18500 (unlabeled -> inherits 600!)
        # - X=27000 (w=400): 2 collinear spans Y=500..7000 (shorthand WKL2(1) +1.000), 7500..18500 (inherits 1800 & +1.000!)
        lines = []
        hid = 0
        for cx, half_w, y_spans in [
            (9000.0, 125.0, [(500.0, 7000.0), (7500.0, 11500.0), (12000.0, 18500.0)]),
            (27000.0, 200.0, [(500.0, 7000.0), (7500.0, 18500.0)]),
        ]:
            for ya, yb in y_spans:
                lines.append((cx - half_w, ya, cx - half_w, yb, "S_BEAM", "CONTINUOUS", f"H{hid}"))
                hid += 1
                lines.append((cx + half_w, ya, cx + half_w, yb, "S_BEAM", "CONTINUOUS", f"H{hid}"))
                hid += 1
        s_scan = {"lines": lines, "polylines": [], "arcs": [], "circles": [], "texts": texts, "leaders": [], "hatches": [], "solids": [], "inserts": [], "dimensions": []}
        s_views = [
            {
                "id": "S10",
                "view_kind": "struct_beam",
                "title": "标高20.400处梁结构平面图",
                "elevations_mm": [20400.0],
                "floors": [],
                "named_levels": [],
                "rotation_deg": 0.0,
                "origin": (0.0, 0.0),
                "bbox_rot": (0.0, 0.0, 35000.0, 20000.0),
                "grid_bbox_global": (0.0, 0.0, 35000.0, 20000.0),
            }
        ]
        sg = {"foundation_z_mm": -1000.0, "roof_z_mm": 20400.0, "storeys": [{"key": "RF", "floor_num": 6, "arch_z_mm": 20400.0, "struct_z_mm": 20400.0, "top_z_mm": 21900.0, "is_roof": True}]}
        beams = extract_beams(s_scan, s_views, sg, columns=[])
        b_9000 = sorted([b for b in beams if abs(b["p0"][0] - 9000.0) < 50.0], key=lambda b: min(b["p0"][1], b["p1"][1]))
        b_27000 = sorted([b for b in beams if abs(b["p0"][0] - 27000.0) < 50.0], key=lambda b: min(b["p0"][1], b["p1"][1]))
        self.assertEqual([b["depth_mm"] for b in b_9000], [600.0, 400.0, 600.0])
        self.assertEqual([(b["depth_mm"], b["z_top"]) for b in b_27000], [(1800.0, 21400.0), (1800.0, 21400.0)])

    def test_elevations_main_roof_beats_higher_smaller_penthouse_roof(self):
        from cad2bim.elevations import build_storey_graph

        empty_scan = {"lines": [], "polylines": [], "circles": [], "texts": [], "leaders": []}
        arch_views = [
            {"id": "A01", "view_kind": "arch_plan", "title": "一层平面图", "floors": [1], "elevations_mm": [], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "A02", "view_kind": "arch_plan", "title": "二~七层平面图", "floors": [2, 3, 4, 5, 6, 7], "elevations_mm": [], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "A03", "view_kind": "arch_roof", "title": "屋顶平面图", "floors": [], "elevations_mm": [], "named_levels": ["屋顶"], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
        ]
        # Main roof at 28.45m (800 m^2) + smaller elevator penthouse roof at 31.95m (100 m^2)
        struct_views = [
            {"id": "S01", "view_kind": "struct_beam", "title": "5.05m梁结构平面图", "floors": [], "elevations_mm": [5050.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S02", "view_kind": "struct_beam", "title": "8.95m梁结构平面图", "floors": [], "elevations_mm": [8950.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S03", "view_kind": "struct_beam", "title": "12.85m梁结构平面图", "floors": [], "elevations_mm": [12850.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S04", "view_kind": "struct_beam", "title": "16.75m梁结构平面图", "floors": [], "elevations_mm": [16750.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S05", "view_kind": "struct_beam", "title": "20.65m梁结构平面图", "floors": [], "elevations_mm": [20650.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S06", "view_kind": "struct_beam", "title": "24.55m梁结构平面图", "floors": [], "elevations_mm": [24550.0], "named_levels": [], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S07", "view_kind": "struct_slab", "title": "28.45m屋面板结构平面图", "floors": [], "elevations_mm": [28450.0], "named_levels": ["屋顶"], "grid_bbox_global": (0, 0, 40000, 20000), "bbox_rot": (0, 0, 40000, 20000), "origin": (0, 0), "rotation_deg": 0.0},
            {"id": "S08", "view_kind": "struct_slab", "title": "31.95m屋面板结构平面图", "floors": [], "elevations_mm": [31950.0], "named_levels": ["屋顶"], "grid_bbox_global": (0, 0, 10000, 10000), "bbox_rot": (0, 0, 10000, 10000), "origin": (0, 0), "rotation_deg": 0.0},
        ]
        spec = parse_instruction(
            "## 轴线和标高\n以首层建筑平面 1 轴与 A 轴的交点为平面原点 (0, 0)。"
            "正 X 由 1 轴指向 2 轴，两轴间距 6.000 米。正 Y 由 A 轴指向 B 轴，两轴间距 6.000 米。\n"
        )
        sg = build_storey_graph(empty_scan, empty_scan, arch_views, struct_views, {"elevations": [], "sections": []}, spec, 0.0)
        self.assertAlmostEqual(sg["roof_z_mm"], 28500.0, delta=60.0)
        self.assertIsNotNone(sg["penthouse_top_z_mm"])
        self.assertAlmostEqual(sg["penthouse_top_z_mm"], 32000.0, delta=60.0)
        f7 = next(s for s in sg["storeys"] if s["key"] == "F7")
        self.assertAlmostEqual(f7["top_z_mm"] - f7["arch_z_mm"], 3900.0, delta=60.0)

    def test_qa_checks_reads_scanner_lines_and_polylines(self):
        from cad2bim.qa_checks import _audit_dxf_scan, _top_layers_in_view

        real_shaped_scan = {
            "lines": [(100.0, 100.0, 2000.0, 100.0, "S-BEAM", "CONTINUOUS", "L1")],
            "polylines": [([(100.0, 200.0), (2000.0, 200.0), (2000.0, 600.0)], True, "S-COLU", "CONTINUOUS", "P1")],
            "texts": [("二层梁图", 500.0, -500.0, 300.0, 0.0, "S-TEXT", "T1")],
            "inserts": [],
            "meta": {"layers": {"S-BEAM": 1, "S-COLU": 1}, "unhandled_entities": {}},
        }
        audit = _audit_dxf_scan(real_shaped_scan)
        self.assertEqual(audit["segment_count"], 2)
        view = {"rotation_deg": 0.0, "bbox_rot": (0.0, 0.0, 3000.0, 1000.0)}
        top_lyrs = dict(_top_layers_in_view(real_shaped_scan, view))
        self.assertEqual(top_lyrs.get("S-BEAM", 0), 1)
        self.assertEqual(top_lyrs.get("S-COLU", 0), 1)

    def test_f1_single_line_exterior_apron_railing_rejected(self):
        from shapely.geometry import box
        from cad2bim.extract_architecture import _extract_plan_railings

        fp = box(0.0, 0.0, 10000.0, 8000.0)
        clipped = {
            "segments": [
                # Interior railing on F1 -> MUST be kept
                (2000.0, 2000.0, 5000.0, 2000.0, "A-Hdrl", "CONTINUOUS", "R_IN"),
                # Exterior entry plaza step edge outside footprint (mid_dist=800 mm > 450 mm) -> MUST be rejected
                (2000.0, -800.0, 5000.0, -800.0, "A-Hdrl", "CONTINUOUS", "R_EXT1"),
                # Exterior entry wing wall jutting 1500 mm outside footprint (end_dist=1500 mm > 1100 mm) -> MUST be rejected
                (5000.0, 0.0, 5000.0, -1500.0, "A-Hdrl", "CONTINUOUS", "R_EXT2"),
            ]
        }
        rails, _ = _extract_plan_railings(clipped, z_bot=0.0, storey_key="F1", view_id="A01", footprint=fp)
        self.assertEqual(len(rails), 1)
        self.assertEqual(rails[0]["p0"], (2000.0, 2000.0))

    def test_views_joggled_expansion_joint_axis_and_locked_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "joggle.dxf"
            doc = ezdxf.new("R2010")
            doc.header["$INSUNITS"] = 4
            msp = doc.modelspace()
            ox, oy = 10000.0, 10000.0
            # Master X axes: 1=0, 2=6000, 3=12000, 4=18000; axis 3 bubble is joggled +500 mm (expansion joint!)
            for lbl, gx, bx_off in [("1", 0, 0), ("2", 6000, 0), ("3", 12000, 500), ("4", 18000, 0)]:
                msp.add_line((ox + gx, oy - 1000), (ox + gx, oy + 12000), dxfattribs={"layer": "DOTE"})
                for gy in (-2500, 13500):
                    msp.add_circle((ox + gx + bx_off, oy + gy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((ox + gx + bx_off, oy + gy))
            for lbl, gy in [("A", 0), ("B", 5000), ("C", 10000)]:
                msp.add_line((ox - 1000, oy + gy), (ox + 19000, oy + gy), dxfattribs={"layer": "DOTE"})
                for gx in (-2500, 20500):
                    msp.add_circle((ox + gx, oy + gy), 400, dxfattribs={"layer": "AXIS"})
                    msp.add_text(lbl, dxfattribs={"height": 300, "layer": "AXIS"}).set_placement((ox + gx, oy + gy))
            msp.add_text("二层结构平面图", dxfattribs={"height": 500, "layer": "TEXT"}).set_placement((ox + 9000, oy - 5500))
            doc.saveas(p)

            scan = scan_dxf(p, "图纸单位为毫米。")
            master = {
                "rotation_deg": 0.0,
                "master_axes_x": {"1": 0.0, "2": 6000.0, "3": 12000.0, "4": 18000.0},
                "master_axes_y": {"A": 0.0, "B": 5000.0, "C": 10000.0},
            }
            views = discover_plan_views(scan, master, "structure")
            self.assertEqual(len(views), 1)
            self.assertIn("3", views[0]["axes_x"])
            self.assertLessEqual(views[0].get("max_grid_residual_mm", 999.0), 5.0)

    def test_stair_template_propagation_preserves_target_storey_cut_plan_run(self):
        from cad2bim.extract_architecture import extract_architecture_all_storeys

        # Build two views in the same stairwell shaft:
        # - A01 (B1, -4500..0, h=4500): cut plan showing 1 complete 14-tread flight (X=17160..20540, pitch=260mm)
        # - A02 (F1, 0..3900, h=3900): complete 2-flight switchback stair (12 treads X=17680..20800, pitch=260mm)
        lines = []
        hid = 0
        # A01 (B1) placed at origin (0, 0), A02 (F1) placed at origin (50000, 0)
        # Enclosing stairwell walls on both views (X=15000..22300, Y=25200..28400)
        for ox in (0.0, 50000.0):
            for yw in (25200.0, 28400.0):
                lines.append((ox + 15000.0, yw - 100.0, ox + 22300.0, yw - 100.0, "WALL", "CONT", f"W{hid}"))
                hid += 1
                lines.append((ox + 15000.0, yw + 100.0, ox + 22300.0, yw + 100.0, "WALL", "CONT", f"W{hid}"))
                hid += 1
            for xw in (15000.0, 22300.0):
                lines.append((xw + ox - 100.0, 25200.0, xw + ox - 100.0, 28400.0, "WALL", "CONT", f"W{hid}"))
                hid += 1
                lines.append((xw + ox + 100.0, 25200.0, xw + ox + 100.0, 28400.0, "WALL", "CONT", f"W{hid}"))
                hid += 1
        # A01 (B1) single cut flight: 14 tread lines X=17160..20540 at 260mm pitch on south lane Y=25400..26690
        for k in range(14):
            xt = 17160.0 + k * 260.0
            lines.append((xt, 25400.0, xt, 26690.0, "STAIR", "CONT", f"SB{hid}"))
            hid += 1
        # A02 (F1) complete 2-flight switchback: 13 tread lines X=17680..20800 on both lanes
        for k in range(13):
            xt = 50000.0 + 17680.0 + k * 260.0
            lines.append((xt, 25400.0, xt, 26690.0, "STAIR", "CONT", f"SF{hid}"))
            hid += 1
            lines.append((xt, 26910.0, xt, 28200.0, "STAIR", "CONT", f"SF{hid}"))
            hid += 1
        texts = [
            ("上", 17000.0, 26045.0, 250.0, 0.0, "STAIR", "TU1"),
            ("上", 50000.0 + 17500.0, 26045.0, 250.0, 0.0, "STAIR", "TU2"),
            ("下", 50000.0 + 17500.0, 27555.0, 250.0, 0.0, "STAIR", "TD2"),
        ]
        a_scan = {"lines": lines, "polylines": [], "arcs": [], "circles": [], "texts": texts, "leaders": [], "hatches": [], "solids": [], "inserts": [], "dimensions": []}
        a_views = [
            {"id": "A01", "view_kind": "arch_plan", "title": "负一层平面图", "floors": [-1], "elevations_mm": [], "named_levels": [], "rotation_deg": 0.0, "origin": (0.0, 0.0), "bbox_rot": (14000.0, 24000.0, 24000.0, 29500.0), "grid_bbox_global": (15000.0, 25200.0, 22300.0, 28400.0)},
            {"id": "A02", "view_kind": "arch_plan", "title": "一层平面图", "floors": [1], "elevations_mm": [], "named_levels": [], "rotation_deg": 0.0, "origin": (50000.0, 0.0), "bbox_rot": (64000.0, 24000.0, 74000.0, 29500.0), "grid_bbox_global": (15000.0, 25200.0, 22300.0, 28400.0)},
        ]
        sg = {
            "storeys": [
                {"key": "B1", "floor_num": -1, "arch_z_mm": -4500.0, "struct_z_mm": -4550.0, "top_z_mm": 0.0, "is_roof": False, "arch_view_ids": ["A01"]},
                {"key": "F1", "floor_num": 1, "arch_z_mm": 0.0, "struct_z_mm": -50.0, "top_z_mm": 3900.0, "is_roof": False, "arch_view_ids": ["A02"]},
            ]
        }
        res = extract_architecture_all_storeys(a_scan, a_views, sg, dw_schedule={})
        b1_st = next(st for st in res["stairs"] if st["storey"] == "B1")
        self.assertEqual(len(b1_st["flights"]), 2)
        # B1 MUST preserve its own CAD entry X=17160 (NOT over-stretch to 16650!)
        self.assertAlmostEqual(b1_st["flights"][0]["p0"][0], 17160.0, delta=60.0)
        self.assertAlmostEqual(b1_st["flights"][0]["p1"][0], 20800.0, delta=60.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
