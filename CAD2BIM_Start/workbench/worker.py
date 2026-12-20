"""Run the original CLI in an isolated process, observing its two LLM stages."""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cad2bim import llm_review as llm, pipeline, run


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def clean(obj, key):
    if isinstance(obj, dict):
        return {clean(k, key): clean(v, key) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(x, key) for x in obj]
    if isinstance(obj, str) and key and key in obj:
        return obj.replace(key, "[REDACTED]")
    return obj


def observe(fn, stage):
    def wrapped(out_dir, *args, **kwargs):
        live = kwargs.get("live", False)
        cfg = kwargs.get("config")
        info = {}
        start = time.monotonic()

        def request(body):
            key = llm.read_api_key(cfg.api_key_env)
            try:
                response = clean(llm._call_openai_compat(cfg, body), key)
                usage = response.get("usage", {})
                info["usage"] = {k: v for k, v in usage.items() if type(v) is int}
                info["served_model"] = response.get("model")
                info["finish_reason"] = response["choices"][0].get("finish_reason")
                info["response"] = json.loads(response["choices"][0]["message"]["content"])
                # Handle escaped credentials inside nested JSON before handing it to the adapter.
                safe = clean(info["response"], key)
                if safe != info["response"]:
                    info["response"] = safe
                    response["choices"][0]["message"]["content"] = json.dumps(safe)
                return response
            except Exception as exc:
                info["failure"] = type(exc).__name__
                if isinstance(exc, RuntimeError):
                    info["failure"] = llm.redact_secrets(str(exc), key)[:160]
                raise RuntimeError(type(exc).__name__) from None

        if live:
            kwargs["transport"] = request
        print(f"[{out_dir.name}] 阶段 {stage} · {'在线' if live else '离线'}", flush=True)
        result = fn(out_dir, *args, **kwargs)
        info["elapsed_ms"] = round((time.monotonic() - start) * 1000)
        info["status"] = result["status"]
        text = json.dumps(info, ensure_ascii=False, indent=2)
        (out_dir / f"stage{stage}_trace.json").write_text(llm.redact_secrets(text), encoding="utf-8")
        print(f"[{out_dir.name}] 阶段 {stage} · {result['status']} · {info['elapsed_ms']} ms", flush=True)
        return result
    return wrapped


if __name__ == "__main__":
    urllib.request.install_opener(urllib.request.build_opener(NoRedirect))
    pipeline.disambiguate_ambiguous_views = observe(llm.disambiguate_ambiguous_views, 1)
    pipeline.run_optional_review = observe(llm.run_optional_review, 2)
    run.main()