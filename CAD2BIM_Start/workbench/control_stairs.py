"""Offline ablation only. Select every candidate, let the same geometric checks decide."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cad2bim import llm_review, pipeline, run, stair_review


def choose_all(body):
    packet = json.loads(body["messages"][1]["content"])
    content = {"choices": [{"id": k, "reason": "离线对照，全部交程序校验"} for k in packet["candidates"]]}
    return {"choices": [{"message": {"content": json.dumps(content)}}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    samples = run.ROOT / "AI4E-2026-sample-cad2bim"
    if args.case not in {p.name for p in samples.iterdir() if p.is_dir() and p.name.isdigit()}:
        ap.error("请指定样题题号")
    if not args.name.isidentifier():
        ap.error("对照实验名仅允许字母、数字、下划线，以字母开头")
    root = run.START_DIR / "local" / "flash1214" / args.name
    root.mkdir(parents=True, exist_ok=False)
    review = stair_review.review_stairs
    stage1 = pipeline.disambiguate_ambiguous_views
    stage2 = pipeline.run_optional_review

    def offline(fn):
        def f(*args, **kwargs):
            kwargs["live"] = False
            return fn(*args, **kwargs)
        return f

    def control(*args, **kwargs):
        return review(*args, **kwargs, transport=choose_all)

    with patch.object(llm_review, "read_api_key", return_value=""), \
         patch.object(llm_review.urllib.request, "urlopen", side_effect=AssertionError("offline")), \
         patch.object(stair_review, "review_stairs", control), \
         patch.object(pipeline, "disambiguate_ambiguous_views", offline(stage1)), \
         patch.object(pipeline, "run_optional_review", offline(stage2)):
        run.main(["--dataset", "sample", "--case", args.case, "--out-root", str(root), "--eval",
                  "--llm-mode", "off", "--stair-review", "cross", "--llm-provider", "openai_compat",
                  "--llm-model", "offline-geometry-control"])


if __name__ == "__main__":
    main()