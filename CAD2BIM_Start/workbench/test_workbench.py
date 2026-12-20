"""Offline unit tests. No live credentials, external API, or baseline writes."""
import gzip
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server as wb
import worker


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        local = patch.object(wb, "LOCAL", self.root)
        local.start()
        self.addCleanup(local.stop)
        self.case = wb.CASES["sample"][0]
        self.q = dict(dataset="sample", case=self.case, root="demo")
        self.folder = self.root / "demo" / "sample" / self.case
        self.folder.mkdir(parents=True)

    def test_output_safety(self):
        for name in ["../escape", "G:/example", "a/../b", r"..\test", "a:b", "a."]:
            with self.assertRaises(ValueError):
                wb.output(name)
        with self.assertRaises(ValueError):
            wb.Job().start(dict(self.q, out="demo"))

    def test_preflight_for_full_suite_only(self):
        job = wb.Job()
        with self.assertRaises(ValueError):
            job.start(dict(dataset="preliminary", case=wb.CASES["preliminary"][0], package=True))
        with self.assertRaises(ValueError):
            job.start(dict(dataset="preliminary", case="all", evaluate=True))
        with patch.object(wb.threading, "Thread") as thread:
            job.start(dict(dataset="preliminary", case="all", package=True))
            commands, env = thread.call_args.kwargs["args"]
            self.assertIsNone(env)
            self.assertNotIn("--live-llm", commands[0])
            self.assertNotIn("--case", commands[0])
            self.assertIn("--zip", commands[0])
            self.assertEqual(commands[1][0], wb.START / "preflight.py")
            self.assertEqual(commands[1][1].name, "submission.zip")
            with self.assertRaises(ValueError):
                job.start(dict(dataset="sample", case="all"))

    def test_sample_single_cli(self):
        with patch.object(wb.threading, "Thread") as thread:
            wb.Job().start(dict(self.q, evaluate=True, envelope_trial=True))
            commands, _ = thread.call_args.kwargs["args"]
            self.assertEqual(len(commands), 1)
            self.assertIn("--eval", commands[0])
            self.assertIn("--envelope-trial", commands[0])
            self.assertEqual(commands[0][commands[0].index("--case")+1], self.case)

    def test_no_reference_as_prediction(self):
        (self.folder / "reference.ifc").touch()
        with self.assertRaises(ValueError):
            wb.find(self.q)
        for name in ("a.ifc", "b.ifc"):
            (self.folder / name).touch()
        self.assertEqual(wb.find(dict(self.q, file="b.ifc")).name, "b.ifc")
        with self.assertRaises(ValueError):
            wb.find(dict(self.q, file="reference.ifc"))
        with self.assertRaises(ValueError):
            wb.find(dict(self.q, case="../escape"))

    def test_stale_summary_path_and_missing_metadata(self):
        f = self.folder / (self.case + ".ifc")
        f.touch()
        (self.folder / "summary.json").write_text('{"ifc_path":"does-not-exist"}')
        self.assertEqual(wb.detail(self.q)["path"], str(f))
        self.assertIsNone(wb.detail(self.q)["score"])

    def test_secret_is_not_an_argument(self):
        key = secrets.token_hex()
        with patch.object(wb, "read_api_key", return_value=key):
            for name, cfg in wb.PRESETS.items():
                args = wb.model_args(dict(provider=name, **cfg))
                self.assertNotIn(key, str(args))
                self.assertIn("--live-llm", args)
            for url in ("file:///x", "https://invalid/?k=x", "https://user@invalid/"):
                with self.assertRaises(ValueError):
                    wb.model_args(dict(provider=name, **{**cfg, "base_url": url}))
        with self.assertRaises(ValueError):
            wb.key_name("PATH")

    def test_stage_capture_redacts_before_save(self):
        cfg = worker.llm.LLMConfig()
        key = secrets.token_hex()
        packet = {"findings": [{"id": "E1", "priority": 2, "issue": "axis", "reason": key}]}
        raw = {"choices": [{"message": {"content": json.dumps(packet)}}], "usage": {"total_tokens": 7}}
        with patch.object(worker.llm, "read_api_key", return_value=key), \
             patch.object(worker.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(raw).encode())):
            result = worker.observe(worker.llm.run_optional_review, 2)(self.folder, {}, config=cfg, live=True)
        self.assertEqual(result["status"], "ok")
        for path in self.folder.glob("*.json"):
            self.assertFalse(key in path.read_text(encoding="utf-8"))
        trace = wb.read(self.folder / "stage2_trace.json")
        self.assertEqual(trace["usage"]["total_tokens"], 7)
        self.assertIn("elapsed_ms", trace)

    def test_cache_is_content_based(self):
        path = self.folder / "a.ifc"
        with patch.object(wb.mesh, "convert", wb.mesh.write_mesh), patch.object(wb.mesh, "build", return_value={"items": []}) as build:
            for content in ("first", "first", "updated"):
                path.write_text(content)
                data = wb.mesh.cached(path, self.root)
                self.assertEqual(json.loads(gzip.decompress(data)), {"items": []})
            self.assertEqual(build.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)