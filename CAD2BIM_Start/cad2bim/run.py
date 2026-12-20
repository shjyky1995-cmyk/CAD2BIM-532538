"""CLI entry point for CAD2BIM reconstruction, completeness reporting, and independent evaluation."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
START_DIR = Path(__file__).resolve().parents[1]
if str(START_DIR) not in sys.path:
    sys.path.insert(0, str(START_DIR))

from cad2bim.llm_review import LLMConfig
from cad2bim.pipeline import reconstruct_case


def build_completeness_summary(
    expected_cases: List[str],
    results: Dict[str, Any],
    single_case_mode: bool = False,
) -> Dict[str, Any]:
    """Summarize suite completeness so partial failures are never disguised as full-suite averages."""
    succeeded: List[str] = []
    failed: List[str] = []
    missing: List[str] = []
    for cid in expected_cases:
        rec = results.get(cid)
        if rec is None:
            missing.append(cid)
        elif "error" in rec or int(rec.get("schema_validation_issues", 0)) > 0:
            failed.append(cid)
        else:
            succeeded.append(cid)
    return {
        "mode": "single_case" if single_case_mode else "full_suite",
        "expected_cases": list(expected_cases),
        "succeeded_cases": succeeded,
        "failed_cases": failed,
        "missing_cases": missing,
        "is_complete_suite": (not single_case_mode) and len(failed) == 0 and len(missing) == 0 and len(succeeded) == len(expected_cases),
    }


def package_submission_zip(pred_map: Dict[str, Path], zip_path: Path) -> Path:
    """Package reconstructed IFC files into a flat competition submission zip (<case_id>.ifc)."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cid, ifc_path in sorted(pred_map.items()):
            zf.write(ifc_path, arcname=f"{cid}.ifc")
    return zip_path


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="CAD2BIM automated multi-storey 8-category BIM reconstruction")
    ap.add_argument("--dataset", choices=["sample", "preliminary"], default="sample")
    ap.add_argument("--case", default=None, help="Single case ID (e.g. 001). Omit to run all cases.")
    ap.add_argument("--eval", action="store_true", help="Run independent 8-category 3D evaluation (sample dataset only)")
    ap.add_argument("--eval-report-name", default="eval_3d_report.json", help="Filename for evaluation JSON report")
    ap.add_argument("--no-validate", action="store_true", help="Skip ifcopenshell.validate schema check")
    ap.add_argument("--stair-experiment", choices=["off","rules","text","vision","replay"], default="off",
                    help="text/vision send stair details to the configured provider. replay requires a cached vision response in the case output.")
    ap.add_argument("--envelope-trial", action="store_true", help="Opt-in roof and foundation evidence checks")
    ap.add_argument("--llm-mode", choices=["off","auto","full"], help="Default off; auto calls only on evidence")
    ap.add_argument("--llm-auto-act", action="store_true", help="Allow reversible QA labels only")
    ap.add_argument("--live-llm", action="store_true", help="Enable optional two-stage LLM adapter (requires API key)")
    ap.add_argument("--stair-review", choices=["off", "text", "cross"], default="cross",
                    help="Verify stair dimensions offline by default, optionally arbitrate conflicts online")
    ap.add_argument("--llm-provider", default=None, help="LLM provider preset (deepseek|qwen|zhipu|moonshot|openai_compat)")
    ap.add_argument("--llm-model", default=None, help="Override LLM model name")
    ap.add_argument("--llm-url", default=None, help="Override OpenAI-compatible chat/completions URL")
    ap.add_argument("--llm-api-key-env", default=None, help="Override environment variable holding API key")
    ap.add_argument("--zip", action="store_true", help="Build flat submission.zip when all expected cases succeed")
    ap.add_argument("--out-root", type=Path, default=START_DIR / "local" / "v06")
    ap.add_argument("--cache-dir", type=Path, default=START_DIR / "local" / "cad2bim_cache")
    args = ap.parse_args(argv)

    data_root = ROOT / f"AI4E-2026-{args.dataset}-cad2bim"
    if not data_root.exists():
        ap.error(f"Dataset directory not found: {data_root}")

    if args.case:
        expected_cases = [args.case]
        single_case_mode = True
    else:
        expected_cases = sorted(p.name for p in data_root.iterdir() if p.is_dir() and p.name.isdigit())
        single_case_mode = False

    llm_cfg = LLMConfig.from_env_and_args(
        provider=args.llm_provider,
        base_url=args.llm_url,
        model=args.llm_model,
        api_key_env=args.llm_api_key_env,
    )
    out_group = args.out_root / args.dataset
    out_group.mkdir(parents=True, exist_ok=True)
    pred_map: Dict[str, Path] = {}
    results: Dict[str, Any] = {}
    failed = False

    for cid in expected_cases:
        cdir = data_root / cid
        odir = out_group / cid
        try:
            summary = reconstruct_case(
                cdir,
                odir,
                case_id=cid,
                cache_dir=args.cache_dir,
                validate_schema=not args.no_validate,
                live_llm=args.live_llm,
                llm_mode=args.llm_mode, llm_auto_act=args.llm_auto_act,
                llm_config=llm_cfg,
                stair_review=args.stair_review,
                stair_experiment=args.stair_experiment, envelope_trial=args.envelope_trial,
            )
            results[cid] = summary
            if summary["schema_validation_issues"] == 0:
                pred_map[cid] = Path(summary["ifc_path"])
            else:
                failed = True
            print(
                f"[{args.dataset}/{cid}] OK in {summary['elapsed_sec']}s | "
                f"schema_issues={summary['schema_validation_issues']} | "
                f"dups_suppressed={summary.get('exact_duplicates_suppressed', {})} | "
                f"counts={summary['ifc_counts']}",
                flush=True,
            )
            if summary["schema_validation_issues"] > 0:
                print("  Schema issues:", summary["schema_issues_sample"], flush=True)
        except Exception as exc:
            failed = True
            results[cid] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[{args.dataset}/{cid}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

    completeness = build_completeness_summary(expected_cases, results, single_case_mode=single_case_mode)

    if args.eval and args.dataset == "sample" and pred_map:
        from cad2bim.evaluator import benchmark_dir

        eval_cache = START_DIR / "local" / "eval_cache"
        print("\n=== Independent 8-Category 3D Evaluation (0.05 m tolerance) ===", flush=True)
        eval_res = benchmark_dir(pred_map, data_root, eval_cache)
        eval_res["completeness"] = completeness
        if not completeness["is_complete_suite"] and not single_case_mode:
            eval_res["full_suite_average_valid"] = False
            eval_res["partial_average"] = eval_res.pop("average", None)
            eval_res["average"] = None
            print(
                f"WARNING: Incomplete suite (succeeded={completeness['succeeded_cases']}, "
                f"failed={completeness['failed_cases']}, missing={completeness['missing_cases']}); "
                "partial average is NOT a full-suite score.",
                flush=True,
            )
        else:
            eval_res["full_suite_average_valid"] = completeness["is_complete_suite"]
        (out_group / args.eval_report_name).write_text(
            json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.zip:
        if completeness["is_complete_suite"] or (single_case_mode and len(pred_map) == len(expected_cases)):
            zpath = package_submission_zip(pred_map, out_group / "submission.zip")
            print(f"Packaged submission archive: {zpath}", flush=True)
        else:
            print("WARNING: Skipping submission.zip because suite is incomplete or has failures.", flush=True)

    run_payload = {
        "dataset": args.dataset,
        "completeness": completeness,
        "cases": results,
    }
    (out_group / "run_summary.json").write_text(
        json.dumps(run_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if failed or (not single_case_mode and not completeness["is_complete_suite"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
