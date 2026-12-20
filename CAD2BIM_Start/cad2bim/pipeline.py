"""End-to-end automated CAD2BIM reconstruction pipeline.

STRICT ANTI-CHEATING GUARANTEE:
This module ONLY reads input/architecture.dxf, input/structure.dxf, and instruction.md.
It NEVER opens or imports reference.ifc.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import ifcopenshell
import ifcopenshell.validate

from cad2bim.elevations import build_storey_graph, parse_door_window_schedule
from cad2bim.extract_architecture import extract_architecture_all_storeys
from cad2bim.extract_structure import extract_beams, extract_columns, extract_slabs_and_foundations
from cad2bim.ifc_writer import write_ifc_model
from cad2bim.instruction_parser import parse_instruction
from cad2bim.llm_review import LLMConfig, disambiguate_ambiguous_views, run_optional_review
from cad2bim.qa_checks import build_geometric_qa_report, dedup_exact_model_elements
from cad2bim.scanner import scan_dxf
from cad2bim.views import discover_non_plan_views, discover_plan_views, locate_master_frame


def reconstruct_case(
    case_dir: str | Path,
    output_dir: str | Path,
    case_id: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
    validate_schema: bool = True,
    live_llm: bool = False,
    llm_config: Optional[LLMConfig] = None,
    stair_review: str = 'cross',
    llm_mode: Optional[str] = None,
    llm_auto_act: bool = False,
    stair_experiment: str = "off",
    envelope_trial: bool = False,
) -> Dict[str, Any]:
    """Automatically reconstruct an 8-category 3D BIM IFC4 model from a CAD problem directory."""
    from cad2bim.policy import project_policy
    from cad2bim.topology import inspect_model
    from cad2bim.guards import enabled
    t0 = time.time()
    mode = llm_mode or ("auto" if live_llm else "off")
    if mode not in ("auto", "off", "full"):
        raise ValueError("invalid llm mode")
    live_llm = mode != "off"
    cdir = Path(case_dir)
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    cid = case_id or cdir.name

    md_path = cdir / "instruction.md"
    arch_dxf = cdir / "input" / "architecture.dxf"
    struct_dxf = cdir / "input" / "structure.dxf"
    if not md_path.exists() or not arch_dxf.exists() or not struct_dxf.exists():
        raise FileNotFoundError(f"Missing required inputs in {cdir}")

    md_text = md_path.read_text(encoding="utf-8-sig")
    spec = parse_instruction(md_text)

    # 1. Full CAD scanning (preserving arcs, polyline bulges, dims, hatches, solids, leaders, rich inserts)
    arch_scan = scan_dxf(arch_dxf, md_text, cache_dir=cache_dir)
    struct_scan = scan_dxf(struct_dxf, md_text, cache_dir=cache_dir)

    # 2. Master axis frame & multi-view segmentation across BOTH disciplines
    master = locate_master_frame(arch_scan, spec)
    arch_views = discover_plan_views(arch_scan, master, "architecture")
    struct_views = discover_plan_views(struct_scan, master, "structure")
    arch_non_plan = discover_non_plan_views(arch_scan, master["rotation_deg"])

    policy = project_policy(odir, md_text, arch_scan, struct_scan, llm_config or LLMConfig(), mode)

    # 3. Multi-storey elevation graph & door/window schedules
    storey_graph = build_storey_graph(
        arch_scan, struct_scan, arch_views, struct_views, arch_non_plan, spec, master["rotation_deg"]
    )
    from cad2bim.view_evidence import enrich_views
    enrich_views(arch_scan, struct_scan, arch_views, struct_views, storey_graph)
    dw_schedule = parse_door_window_schedule(arch_scan)

    # 3b. Optional Stage-1 evidence-gated semantic disambiguation for ambiguous views (offline by default)
    llm_stage1 = disambiguate_ambiguous_views(
        odir,
        arch_views,
        struct_views,
        arch_scan,
        struct_scan,
        storey_graph,
        live=live_llm,
        config=llm_config,
    )

    # Re-bind from the verified view set. Preliminary graph is only a validation context.
    storey_graph = build_storey_graph(
        arch_scan, struct_scan, arch_views, struct_views, arch_non_plan, spec, master["rotation_deg"]
    )

    storey_graph["project_policy"] = policy["rules"]

    # 4. Structural vertical/framing extraction FIRST (columns & beams have zero arch dependency and enable
    #    cross-discipline architecture-structure clash avoidance such as window-head-to-beam-soffit alignment!)
    columns, struct_notes = extract_columns(struct_scan, arch_scan, struct_views, arch_views, storey_graph)
    beams = extract_beams(struct_scan, struct_views, storey_graph, columns)

    # 5. Architectural extraction (walls with openings, doors, windows/curtain walls, stairs, railings)
    arch_res = extract_architecture_all_storeys(arch_scan, arch_views, storey_graph, dw_schedule, struct_beams=beams)

    stair_report = None
    if stair_review in ("text", "cross"):
        from cad2bim.stair_review import review_stairs
        stair_report = review_stairs(odir, arch_scan, struct_scan, master, arch_res,
                                     llm_config or LLMConfig(), stair_review, live=live_llm)
        print(f"[{cid}] 楼梯 {stair_review} · {stair_report['status']} · "
              f"调整 {stair_report['changed']} 组 · {stair_report['elapsed_ms']} ms", flush=True)

    # 5b. Structural slabs, roofs & foundations (fuses structural beam bays with architectural footprints & stair voids)
    slab_views = struct_views
    if envelope_trial:
        from cad2bim.envelope import select_foundations
        slab_views, excluded = select_foundations(struct_views, spec)
    slabs = extract_slabs_and_foundations(
        struct_scan,
        slab_views,
        storey_graph,
        columns,
        beams,
        arch_res["footprints_by_storey"],
        arch_res["stair_voids_by_storey"],
        envelope_trial=envelope_trial,
    )

    model_data = {
        "case_id": cid,
        "storey_graph": storey_graph,
        "columns": columns,
        "beams": beams,
        "slabs": slabs,
        "walls": arch_res["walls"],
        "doors": arch_res["doors"],
        "windows": arch_res["windows"],
        "stairs": arch_res["stairs"],
        "railings": arch_res["railings"],
    }

    trial = {}
    if stair_experiment != "off":
        from cad2bim.stair_vision import experiment
        trial["stairs"] = experiment(model_data, arch_scan, struct_scan, arch_views, master,
                                     stair_report or {}, odir, stair_experiment, llm_config or LLMConfig())
    if envelope_trial:
        from cad2bim.envelope import improve
        trial["envelope"] = improve(model_data, arch_scan, struct_scan, arch_views, slab_views, master)
        trial["envelope"]["excluded_foundation_views"] = excluded
    # 5b. Conservative pre-export exact-duplicate body deduplication
    model_data, dup_suppressed = dedup_exact_model_elements(model_data)

    # 6. Export valid IFC4 with closed 3D Body solids
    ifc_path = odir / f"{cid}.ifc"
    ifc_counts = write_ifc_model(model_data, ifc_path, project_name=f"CAD2BIM-{cid}")

    # 7. Independent IFC4 schema validation
    schema_issues: List[str] = []
    if validate_schema:
        logger = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(ifcopenshell.open(str(ifc_path)), logger)
        schema_issues = [str(st) for st in logger.statements]

    # 7b. Deterministic geometric QA diagnostics (axis residuals, view traceability, storey coverage, DXF audit)
    qa_report = build_geometric_qa_report(
        arch_scan,
        struct_scan,
        arch_views,
        struct_views,
        storey_graph,
        model_data,
        ifc_counts,
        dup_suppressed=dup_suppressed,
        dw_schedule=dw_schedule,
    )
    qa_report["topology"] = inspect_model(model_data)
    if trial:
        qa_report["experiments"] = trial
    qa_report["pile_candidates"] = storey_graph.get("pile_candidates",[])
    qa_report["window_adjustments"] = arch_res.get("window_adjustments",[])
    qa_report["view_decisions"] = [
        {k:v.get(k) for k in ("id","classification","frame_z_mm","frame_candidate_mm","local_levels","xrefs","excluded_insets","max_grid_residual_mm")}
        for v in arch_views+struct_views if v.get("classification") or v.get("excluded_insets") or v.get("xrefs")]
    (odir / "diagnostics.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")

    summary: Dict[str, Any] = {
        "case_id": cid,
        "ifc_path": str(ifc_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "rotation_deg": master["rotation_deg"],
        "master_axes_count": {"x": len(master["master_axes_x"]), "y": len(master["master_axes_y"])},
        "arch_plan_views": len(arch_views),
        "struct_plan_views": len(struct_views),
        "dw_schedule_count": len(dw_schedule),
        "storey_graph": {
            "finish_delta_mm": storey_graph["finish_delta_mm"],
            "foundation_z_mm": storey_graph["foundation_z_mm"],
            "roof_z_mm": storey_graph["roof_z_mm"],
            "penthouse_top_z_mm": storey_graph["penthouse_top_z_mm"],
            "storeys": storey_graph["storeys"],
        },
        "ifc_counts": ifc_counts,
        "exact_duplicates_suppressed": dup_suppressed,
        "notes": struct_notes,
        "qa_report": qa_report,
        "llm_stage1": llm_stage1,
        "schema_validation_issues": len(schema_issues),
        "schema_issues_sample": schema_issues[:5],
    }

    if stair_report is not None:
        summary["stair_review"] = stair_report

    # 8. Optional model-agnostic Stage-2 LLM QA review (fed with deterministic QA report; offline by default)
    summary["llm_mode"] = mode
    summary["project_policy"] = policy
    topology = qa_report["topology"]
    needs_review = bool(qa_report.get("anomalies") or topology["separated"] or topology["stair_joints"]
                        or topology["loose_beam_ends"] or topology["unverified_column_bases"])
    summary["llm_review"] = run_optional_review(odir, summary, live=live_llm and (mode=="full" or needs_review), config=llm_config)
    # Review tags are reversible, never mutate exported geometry or suppress raw QA observations.
    actions = []
    for action in summary["llm_review"].get("actions", []):
        label = action["action"]
        applied = llm_auto_act and label in ("request_human_review", "mark_expected_exception")
        actions.append(dict(**action, applied=applied, group_index=int(action["id"][1:])-1))
    summary["review_tags"] = [r for r in actions if r["applied"]]
    decision_log = dict(mode=mode, L1=policy, L2=llm_stage1, L3=stair_report, L4=summary["llm_review"],
                        actions=actions, views=qa_report["view_decisions"], columns=struct_notes,
                        topology=topology["counts"], disabled=[f"P{i:02}" for i in range(1,23) if not enabled(f"P{i:02}")])
    (odir/"decision_log.json").write_text(json.dumps(decision_log,indent=2,ensure_ascii=False),encoding="utf8")
    (odir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary
