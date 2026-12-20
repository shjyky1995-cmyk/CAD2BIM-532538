"""Drawing-only regression cases. No network or competition data required."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shapely.geometry import Polygon, box
from cad2bim.envelope import balcony_guards, footings, outline, pitched, stepped_roof
from cad2bim.stair_vision import split_slab, axis_from_arrow
from cad2bim.envelope import select_foundations, general_depth, verify_base, ramp_guards
from types import SimpleNamespace


class DrawingTests(unittest.TestCase):
    def test_separate_building_grids(self):
        def plan(k):
            return dict(id=k, title="基础平面", view_kind="struct_foundation", axes_x=[k+"1", k+"2"],
                        axes_y=[k+"A", k+"B"], grid_bbox_global=[0, 0, 5000, 5000])
        spec = SimpleNamespace(x_pair=("b1", "b2"), y_pair=("bA", "bB"))
        views = [plan("a"), plan("b")]
        self.assertEqual(select_foundations(views, spec), ([views[1]], ["a"]))
        views[0]["grid_bbox_global"] = [6000, 0, 11000, 5000]
        self.assertEqual(select_foundations(views, spec), (views, []))

    def test_general_rule_over_local_note(self):
        texts = [("未注明板均为叠合板，其板厚为130mm，现浇层h=70",), ("局部板厚150mm",)]
        self.assertEqual(general_depth(texts), 130)
        self.assertIsNone(general_depth(texts + [("板厚除注明外均为110mm",)]))

    def test_raft_needs_geometry_and_note(self):
        view = dict(id="S", view_kind="struct_foundation", grid_bbox_global=(0, 0, 6000, 4000))
        part = dict(texts=[], closed_polys=[(outline(box(0, 0, 6000, 4000)), "generic")])
        model = dict(storey_graph=dict(foundation_z_mm=-2200), slabs=[],
                     columns=[dict(points=outline(box(x, 0, x+300, 300)), z_bot=-2200, z_top=3000)
                              for x in range(0, 6000, 1000)])
        with patch("cad2bim.envelope.clip_view_entities", return_value=part):
            self.assertIsNone(verify_base(model, dict(texts=[]), [view]))
            part["texts"] = [("基础筏板底标高为-2.200。筏板厚度600mm",)]
            self.assertEqual(verify_base(model, dict(texts=[]), [view])["columns"], 6)
            self.assertEqual(model["slabs"][0]["z_top"], -1600)
            self.assertEqual(model["columns"][0]["z_bot"], -1600)

    def test_ramp_requires_grade_and_level_agreement(self):
        rail = dict(storey="F2", via="plan_rail_pair", height_mm=1000, z0=3600, z1=3600)
        model = dict(railings=[rail.copy() for _ in range(3)])
        arch = dict(texts=[("坡道两侧设扶手",)])
        view = dict(id="A", view_kind="arch_plan", title="首层平面图", grid_bbox_global=[0,0,9000,5000])
        part = dict(texts=[("下", 2000, -900), ("1:12", 2000, -900), ("-0.300", 100, -300)],
                    segments=[(0,y,4800,y,"细线") for y in (-1700,-1600,-200,-100)]
                             + [(1200,-900,2400,-900,"DIM_SYMB")])
        with patch("cad2bim.envelope.clip_view_entities", return_value=part):
            self.assertFalse(ramp_guards(model, arch, [view]))
            part["texts"][-1] = ("-0.400", 100, -300)
            self.assertEqual(len(ramp_guards(model, arch, [view])), 2)
            self.assertEqual(model["railings"][-1]["z1"], -400)

    def test_slope_extents(self):
        slab = pitched({}, box(0, 0, 1000, 1000), [.25, -.5, 5000], 125)
        self.assertEqual((slab['z_bot'], slab['z_top']), (4375, 5250))

    def test_no_upper_bay_without_peak(self):
        view = dict(grid_bbox_global=(0, 0, 9000, 9000))
        self.assertIsNone(stepped_roof({}, {}, dict(texts=[]), view, 10000, 13000))

    def test_footing_leader(self):
        pad = dict(points=outline(box(0, 0, 2000, 2000)), slab_type="FOOTING", z_top=-1500)
        part = dict(texts=[("DJj2,300/400", 3000, 1000)],
                    segments=[(3000, 1000, 1000, 1000, "独基集中标注")])
        with patch("cad2bim.envelope.clip_view_entities", return_value=part):
            footings(dict(slabs=[pad]), {}, [dict(view_kind="struct_foundation", id="S")])
        self.assertEqual(pad['z_bot'], -2200)

    def test_balcony_requires_support_and_return(self):
        part = dict(texts=[('阳台', 500, 300)],
                    segments=[(0, y, 3000, y, 'RAIL') for y in (0, 60)])
        arch = dict(texts=[('栏杆距地面完成面净高大于1.20米（阳台）', 0, 0)])
        views = [dict(id='A', view_kind='arch_plan')]
        rail = dict(view_id='A', via='plan_rail_pair', storey='F2', z0=3000,
                    p0=(30, 30), p1=(30, 1100))
        model = dict(slabs=[], railings=[rail])
        with patch("cad2bim.envelope.clip_view_entities", return_value=part):
            self.assertFalse(balcony_guards(model, arch, views))
            model['slabs'].append(dict(points=outline(box(0, 0, 3000, 1200)), z_top=3000))
            self.assertEqual(len(balcony_guards(model, arch, views)), 1)
            self.assertFalse(balcony_guards(model, arch, views))
            self.assertEqual(model['railings'][-1]['height_mm'], 1200)

    def test_landing_subtraction(self):
        slabs = [dict(points=outline(box(0, 0, 1000, 2000)), z_top=4000, slab_type="FLOOR")]
        landing = box(200, 400, 700, 1400)
        split_slab(slabs, landing, 4000)
        remaining = Polygon(slabs[0]['points'], slabs[0]['holes'])
        self.assertEqual(remaining.area, 1500000)
        self.assertEqual(remaining.intersection(landing).area, 0)

    def test_arrow_requires_two_sides(self):
        ans = dict(start_axis='A', end_axis='B')
        plan = dict(texts=[('上', 0, 1000)], segments=[(0, 1000, 0, 0), (0, 0, 50, 180)])
        axes = dict(A=0, B=1000)
        self.assertEqual(axis_from_arrow(plan, ans, axes), ans)
        plan['segments'].append((0, 0, -50, 180))
        self.assertEqual(axis_from_arrow(plan, ans, axes)['start_axis'], 'B')


if __name__ == '__main__':
    unittest.main()
