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


class ReviewTests(unittest.TestCase):
    def test_dimension_style_scale(self):
        from cad2bim.stair_review import dimension_rows
        dim = dict(text="150x15=2250",handle="D",text_pos=(100,200),layer="DIM",measurement=4500)
        info = dict(verified=0,rejected=[])
        dimension_rows(dict(texts=[],dimensions=[dim,dict(dim,dimlfac=.5)]),0,info)
        self.assertEqual((info["verified"],len(info["rejected"])),(1,1))

    def test_frame_z_does_not_redefine_roof(self):
        from cad2bim.extract_structure import _resolve_storey_z_for_view
        view=dict(named_levels=["屋面"],elevations_mm=[],frame_z_mm=18000)
        graph=dict(storeys=[dict(is_roof=True,struct_z_mm=15000)])
        self.assertEqual(_resolve_storey_z_for_view(view,graph),[18000])
        self.assertFalse(view["elevations_mm"])

    def test_separation_is_three_dimensional(self):
        from cad2bim.topology import separated
        self.assertEqual(separated([[0,0,0,1,1,10],[0,0,60,1,1,90],[0,0,141,1,1,200]]),[[2]])

    def test_contact_review(self):
        from cad2bim.topology import inspect_model
        b=dict(points=[(0,0),(200,0),(200,200),(0,200)],z_bot=0,z_top=1000)
        beam=dict(b,p0=(100,100),p1=(5000,100),z_bot=800)
        r=inspect_model(dict(columns=[b],beams=[beam],slabs=[dict(b,storey="FDN",z_bot=-400,z_top=0)]))
        self.assertEqual(r["loose_beam_ends"],["BM-0000/p1"])
        self.assertEqual(r["unverified_column_bases"],[])

    def test_endpoint_isolation(self):
        from cad2bim.llm_review import LLMConfig,request_hash
        key=request_hash(LLMConfig(),{})
        for alt in (LLMConfig(provider="other"),LLMConfig(base_url="https://example.invalid/")):
            self.assertNotEqual(key,request_hash(alt,{}))

    def test_policy_offline_and_untrusted_response(self):
        import tempfile
        from cad2bim.policy import project_policy
        from cad2bim.llm_review import LLMConfig
        notes={"texts":[("除首层外，窗台低于900的设栏杆",),("地址 12345678900",)]}
        with tempfile.TemporaryDirectory() as tmp:
            args=(Path(tmp),"",notes,notes,LLMConfig())
            off=project_policy(*args,"off",lambda _:self.fail("network"))
            rule=off["rules"]["low_sill_rules"][0]
            self.assertTrue(rule["exclude_f1"])
            self.assertEqual(rule["threshold_mm"],900)
            def timeout(_):
                raise TimeoutError()
            def bad(text):
                return lambda _:dict(choices=[dict(message=dict(content=text))])
            for transport in (timeout,bad('bad json'),bad('{"citations":[{"id":"Q1","quote":"伪造"}]}')):
                result=project_policy(*args,"auto",transport)
                self.assertEqual(result["status"],"unavailable")
                self.assertEqual(result["rules"],off["rules"])

    def test_no_actions_on_unknown_groups(self):
        from cad2bim.llm_review import validate_review_response
        packet={"facts":[{"id":"T1"}]}
        for key,op in [("T1","move"),("T2","request_human_review")]:
            with self.assertRaises(ValueError):
                validate_review_response(dict(findings=[],actions=[dict(id=key,action=op)]),packet)
        valid=dict(findings=[],actions=[dict(id="T1",action="request_human_review")])
        self.assertEqual(validate_review_response(valid,packet),valid)

    def test_no_rebinding_from_wrong_plan(self):
        from cad2bim.llm_review import validate_and_verify_view_proposals
        base=dict(view_id="A",discipline="architecture",registered=True,axis_count=[4,4],
                  top_layers=[["A-ROOF",80]],levels=[9000],local_texts=["屋面"],grid_error=0)
        packet=dict(storeys=[dict(arch_z_mm=9000)],drawing_catalog_clues=["屋面"])
        answer=dict(proposals=[dict(view_id="A",view_kind="arch_roof",floors=[],elevations_mm=[9000],
                                    evidence="屋面",confidence=.95)])
        for changes in (dict(grid_error=51),dict(xrefs=["18F"]),dict(levels=[]),
                        dict(top_layers=[["A-FIXT",200]]),dict(local_texts=[])):
            packet["ambiguous_views"]=[dict(base,**changes)]
            self.assertFalse(validate_and_verify_view_proposals(answer,packet)[0])
        packet["ambiguous_views"]=[base]
        self.assertTrue(validate_and_verify_view_proposals(answer,packet)[0])


if __name__ == "__main__":
    unittest.main()
