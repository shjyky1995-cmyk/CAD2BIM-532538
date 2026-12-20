"""Regression tests for Flash preset and geometry evidence. Uses synthetic CAD only."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cad2bim import llm_review as llm, pipeline, stair_review as sr


def stair():
    return dict(storey="F1",view_id="example",flights=[
        dict(p0=(0,300), p1=(3000,300), width_mm=1000, n_steps=11, z_bot=0,z_top=1950),
        dict(p0=(3000,1500),p1=(0,1500),width_mm=1000,n_steps=11,z_bot=1950,z_top=3900)],
        landings=[dict(points=[(3000,-200),(4700,-200),(4700,2000),(3000,2000)])])


def facts():
    return {"D1":dict(sr.formula("12×260=3120"),text="12×260=3120",source="结构",near_title="楼梯平面图",
                      chains=[dict(axis=0,interval=[-220,2900],transverse=100)]),
            "D2":dict(sr.formula("13*150=1950"),text="13*150=1950",source="建筑",near_title="楼梯剖面图",chains=[])}


class TestStairReview(unittest.TestCase):
    def test_flash(self):
        config=llm.LLMConfig()
        self.assertEqual(config.model,"deepseek-flash")
        self.assertEqual(llm.PROVIDER_PRESETS["deepseek"]["model"],config.model)
        self.assertEqual(llm.generation_options(config)["thinking"]["type"],"enabled")
        self.assertNotIn("reasoning_effort",llm.generation_options(llm.LLMConfig(provider="qwen")))

    def test_single_invocation_before_slabs(self):
        code=inspect.getsource(pipeline.reconstruct_case)
        self.assertEqual(code.count("review_stairs("),1)
        self.assertLess(code.index("review_stairs("),code.index("extract_slabs_and_foundations("))

    def test_formula(self):
        self.assertEqual(sr.formula("260X12=3120"),sr.formula("12×260=3120"))
        self.assertIsNone(sr.formula("13*170=2800"))
        self.assertIsNone(sr.formula("15x100=1500"))

    def test_closed_chain_requires_both_axes(self):
        row=("12×260=3120",0,0,200,0,"DIM")
        texts=[("1",-3500,50,200,0,"AXIS"),("2",3500,50,200,0,"AXIS"),
               ("1600",-2600,0,200,0,"DIM"),("2280",2500,0,200,0,"DIM")]
        frame={"master_axes_x":{"1":0,"2":7000},"master_axes_y":{}}
        self.assertEqual(sr.dimension_chains(row,texts,frame)[0]["interval"],[1600,4720])
        self.assertFalse(sr.dimension_chains(row,texts[1:],frame))
        self.assertFalse(sr.dimension_chains(row,texts[:-1],frame))

    def test_parallel_and_transverse_checks(self):
        f=facts()
        self.assertEqual(sr.match(stair(),f,"text")[0]["edge"],3000)
        self.assertEqual(sr.match(stair(),f,"cross")[0]["edge"],2900)
        f["D1"]["chains"][0]["transverse"]=19000
        self.assertFalse(sr.match(stair(),f,"cross"))
        f["D2"]["pitch"]=180
        self.assertFalse(sr.match(stair(),f,"text"))

    def test_floor_and_stair_number(self):
        f=facts()
        f["D1"]["near_title"]="2#楼梯一层平面图"
        f["D2"]["near_title"]="1#楼梯剖面图"
        self.assertFalse(sr.match(stair(),f,"cross"))
        f["D2"]["near_title"]="2#楼梯剖面图"
        f["D3"]=dict(f["D1"],near_title="2#楼梯二层~五层平面图",
                     chains=[dict(axis=0,interval=[-120,3000],transverse=100)])
        self.assertEqual(sr.match(stair(),f,"cross")[0]["edge"],2900)
        self.assertEqual(sr.match(dict(stair(),storey="F3"),f,"cross")[0]["edge"],3000)
        self.assertEqual(sr.plan_floor_fit("楼梯1十二层平面图","F12"),2)
        self.assertEqual(sr.plan_floor_fit("楼梯1标准层平面图","F1"),-1)
        self.assertEqual(sr.plan_floor_fit("楼梯1屋顶层平面图","F2"),-1)
        self.assertFalse(sr.match(dict(stair(),storey="F9"),f,"cross"))

    def test_multiple_locations_are_not_silently_resolved(self):
        f=facts()
        f["D1"]["chains"].append(dict(axis=0,interval=[-120,3000],transverse=100))
        self.assertFalse(sr.match(stair(),f,"cross"))

    def test_stair_schedule(self):
        rows=[("踏步尺寸",0,0),("级数",-100,0),("高度",-700,0),("高",50,-100),("宽",300,-100),
              ("跨度",-1100,0),("3120",-1000,-1400),("1950",-700,-1400),
              ("13",-100,-1400),("150",50,-1400),("260",300,-1400)]
        self.assertEqual(sr.stair_table({"texts":rows})[0]["tread"],260)
        rows[-1]=("250",300,-1400)
        self.assertEqual(sr.stair_table({"texts":rows}),[])

    def test_guard_and_application(self):
        def run(response):
            result={"stairs":[stair()],"railings":[dict(storey="F1",via="stair_flight",
                p0=(0,800),p1=(3000,800),z0=151,z1=1950)],"stair_voids_by_storey":{}}
            def transport(body):
                packet=json.loads(body["messages"][1]["content"])
                self.assertNotIn("interval",str(packet))
                self.assertEqual(set(packet),{"dimensions","candidates"})
                return {"choices":[{"message":{"content":json.dumps(response)}}]}
            with tempfile.TemporaryDirectory() as folder, patch.object(sr,"evidence",return_value=facts()):
                report=sr.review_stairs(Path(folder),{},{"texts":[]},{},result,llm.LLMConfig(),"cross",transport)
            return report,result

        valid={"id":"C1","reason":"图纸和层高相符"}
        for wrong in [dict(valid,id="unknown"),dict(valid,override=1)]:
            report,result=run({"choices":[wrong]})
            self.assertEqual(report["changed"],0)
            self.assertEqual(result["stairs"],[stair()])
        report,result=run({"choices":[valid]})
        self.assertEqual(report["changed"],1)
        self.assertEqual(result["stairs"][0]["flights"][1]["p1"][0],-220)
        self.assertEqual(result["railings"][0]["p1"][0],2900)
        self.assertEqual(result["stair_voids_by_storey"]["F1"][0].bounds[0],-220)

    def test_stage1_rejects_bad_row_independently(self):
        base=dict(view_kind="struct_column",view_id="u",elevations_mm=[],floors=[],evidence="柱平面图",confidence=.9)
        packet=dict(drawing_catalog_clues=["柱平面图","梁平面图"],ambiguous_views=[
            dict(view_id="u",discipline="structure",top_layers=[["S-AZ",50]]),
            dict(view_id="v",discipline="structure",top_layers=[["GBZ",50]]),
            dict(view_id="w",discipline="structure",top_layers=[["BEAM",50]])])
        rows=[base,dict(base,view_id="v"),dict(base,floors=["F1"]),
              dict(base,view_id="w",view_kind="struct_beam",evidence="梁平面图")]
        good,bad=llm.validate_and_verify_view_proposals({"proposals":rows},packet)
        self.assertEqual([g["view_id"] for g in good],["w"])
        self.assertEqual(len(bad),3)


if __name__=="__main__":
    unittest.main(verbosity=2)