"""Synthetic regression tests for drawing evidence and offline fallbacks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shapely.geometry import Point, box
from cad2bim import guards
from cad2bim.extract_architecture import _align_openings_to_overhead_beams
from cad2bim.extract_structure import _extract_column_polygons


def section(x, side):
    return dict(poly=box(x-side/2,-side/2,x+side/2,side/2), min_d=side, max_d=side)


class PrecisionTests(unittest.TestCase):
    def test_beam_not_raft(self):
        for name in ("基础梁", "S-JZL", "BEAM"):
            self.assertTrue(guards.foundation_beam(name))
        for name in ("独立基础", "WALL", "筏板", "防水板"):
            self.assertFalse(guards.foundation_beam(name))

    def test_two_distinct_sources_and_offset(self):
        a = section(400,400)
        sources = [("beam","B",[a]), ("arch","A",[section(500,400)])]
        self.assertIs(guards.column_consensus(section(0,2000),sources)[0], a)
        for bad in [sources[:1], sources[:1]*2, sources+[("base","F",[section(0,2000)])],
                    sources+[("base","F",[section(0,400)])]]:
            self.assertIsNone(guards.column_consensus(section(0,2000),bad))

    def test_axis_symbol_per_loop(self):
        ring = Point(4000,0).buffer(400)
        rect = box(-100,-150,100,150)
        clip = dict(grid_bbox_global=[-500,-500,1000,500], segments=[], closed_polys=[],
                    circles=[(4000,0,400,"AXIS","A")], texts=[("J",4000,0,200,0,"AXIS","B")],
                    hatches=[dict(layer="柱涂实",handle="X",path_type_flags=[7,7],
                                  loops=[list(p.exterior.coords) for p in (ring,rect)])])
        self.assertEqual([p["poly"].area for p in _extract_column_polygons(clip)], [60000])
        clip["texts"].append(("KZ1",4200,0,200,0,"文字","C"))
        self.assertFalse(guards.axis_symbol(ring,clip))
        clip["texts"].pop()
        clip["segments"].append((4000,0,8000,0,"梁","","D"))
        self.assertFalse(guards.axis_symbol(ring,clip))

    def test_schedule_and_soffit(self):
        schedule={str(i):dict(kind="window",height_mm=h,sill_mm=900) for i,h in enumerate((1600,1600,1500))}
        self.assertEqual(guards.default_window_height(schedule),1600)
        self.assertEqual(guards.default_window_height({}),1800)
        op=dict(kind="window",mark="",sill_source="default",height_mm=1800,sill_mm=900,
                p0=(0,0),p1=(1800,0),width_mm=1800)
        beam=dict(p0=(0,0),p1=(3000,0),z_bot=2450,z_top=2800)
        out=_align_openings_to_overhead_beams([op],[beam],0,2900)[0]
        self.assertEqual((out["height_mm"],out["sill_mm"]), (1550,900))
        self.assertEqual(op["height_mm"],1800)


class DrawingTests(unittest.TestCase):
    def test_measure_override_and_rotation(self):
        from cad2bim.stair_review import dimension_rows
        dim = dict(text="280x8=2240",handle="D",text_pos=(100,200),layer="DIM",measurement=2240)
        info=dict(verified=0,rejected=[])
        rows=dimension_rows(dict(texts=[],dimensions=[dim,dict(dim,measurement=1960)]),90,info)
        self.assertEqual((len(rows),len(info["rejected"])),(1,1))
        self.assertAlmostEqual(rows[0][1],-200)
        self.assertAlmostEqual(rows[0][2],100)

    def test_outside_block_requires_detail_caption(self):
        from cad2bim.view_evidence import inset_blocks
        view=dict(origin=(0,0),rotation_deg=0,grid_bbox_global=[0,0,20000,10000])
        item=dict(xscale=2,yscale=2,handle="H",name="detail",bbox=[-8000,-6000,-3000,-3000])
        scan=dict(texts=[("门窗大样图",-4500,-7000)], inserts=[item,dict(item,name="$WINLIB2D$"),
                dict(item,bbox=[3000,3000,5000,5000])])
        self.assertEqual([v["block"] for v in inset_blocks(scan,view)],["detail"])
        scan["texts"]=[]
        self.assertEqual(inset_blocks(scan,view),[])

    def test_roof_requires_closed_lines(self):
        from cad2bim.view_evidence import drainage_outline
        pts=list(box(0,0,20000,10000).exterior.coords)
        cl=dict(grid_bbox_global=[0,0,20000,10000],segments=[(*a,*b,"A-ROOF") for a,b in zip(pts,pts[1:])])
        self.assertEqual(drainage_outline(cl).area,200e6)
        cl["segments"].pop()
        self.assertIsNone(drainage_outline(cl))


if __name__ == "__main__":
    unittest.main()
