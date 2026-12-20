"""Loopback-only CAD2BIM workbench. No file server or arbitrary command endpoint."""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
START = HERE.parent
ROOT = START.parent
LOCAL = START / "local"
sys.path.insert(0, str(START))
from cad2bim.llm_review import PROVIDER_PRESETS, read_api_key, redact_secrets
import mesh

EXTRA = None
PRESETS = {p: PROVIDER_PRESETS[p] for p in ("deepseek", "qwen", "zhipu", "moonshot", "openai_compat")}
DATA = {d: ROOT / f"AI4E-2026-{d}-cad2bim" for d in ("sample", "preliminary")}
CASES = {d: sorted(p.name for p in folder.glob("[0-9][0-9][0-9]") if p.is_dir())
         for d, folder in DATA.items()}
STATIC = {"": "index.html", **{s: s for s in ("app.js", "viewer.js", "three.js", "OrbitControls.js", "style.css")}}
MIME = {".js": "text/javascript", ".html": "text/html", ".css": "text/css"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def within(folder, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(folder.resolve()):
        raise ValueError("路径超出范围")
    return resolved


def output(name):
    name = name.strip().replace("\\", "/")
    if not name or not all(re.fullmatch(r"[\w.-][\w. -]{0,99}", part) and
                           not part.startswith(".") and not part.endswith((" ", "."))
                           for part in name.split("/")):
        raise ValueError("请填写 local 内的相对目录，如 experiments/test1")
    return within(LOCAL, LOCAL / name)


def identify(q, suite=False):
    d, c = q["dataset"], q["case"]
    if d not in CASES or (c not in CASES[d] and not (suite and c == "all")):
        raise ValueError("数据集或题号无效")
    return d, c


def predictions(base, d, c):
    folder = within(base, base / d / c)
    matches = [p for p in folder.glob("*.ifc") if p.name.lower() != "reference.ifc" and p.is_file()]
    order = [c + ".ifc", "trial.ifc", "model.ifc"]
    matches.sort(key=lambda p: (order.index(p.name) if p.name in order else len(order), p.name))
    paths = {p.name: within(folder, p) for p in matches}
    flat = within(base, base / d / (c + ".ifc"))
    if not paths and flat.is_file():
        paths[flat.name] = flat
    return paths


def find(q):
    d, c = identify(q)
    base = EXTRA if q["root"] == "@external" and EXTRA else output(q["root"])
    choices = predictions(base, d, c)
    name = q.get("file") or next(iter(choices), None)
    if name not in choices:
        raise ValueError("该目录未找到预测 IFC，请检查数据集与题号")
    return choices[name]


def catalog():
    bases = {}
    for d in DATA:
        for folder in LOCAL.glob(f"**/{d}"):
            if folder.is_dir() and folder.parent != LOCAL:
                name = folder.parent.relative_to(LOCAL).as_posix()
                try:
                    bases[name] = output(name)
                except ValueError:
                    continue
    if EXTRA:
        bases["@external"] = EXTRA
    roots, files = {}, {}
    for name, base in sorted(bases.items(), key=lambda pair: (pair[0] != "v071_final", pair[0] != "v07_release", pair[0] != "v06_final", pair[0])):
        for d in DATA:
            for c in CASES[d]:
                choices = predictions(base, d, c)
                if choices:
                    roots.setdefault(name, {}).setdefault(d, []).append(c)
                    files[f"{name}/{d}/{c}"] = list(choices)
    return dict(roots=roots, files=files, cases=CASES, presets=PRESETS)


def stage(folder, summary, n):
    prefix, field = ("llm_stage1", "llm_stage1") if n == 1 else ("qa_review", "llm_review")
    result = summary.get(field) or read(folder / f"{prefix}_online.json") or read(folder / f"{prefix}_offline.json")
    request = read(folder / f"{prefix}_request.json")
    packets = [m["content"] for m in request.get("messages", []) if m.get("role") == "user"]
    packet = json.loads(packets[-1]) if packets else {}
    return dict(result=result, packet=packet, trace=read(folder / f"stage{n}_trace.json"))


def detail(q):
    path = find(q)
    folder = path.parent
    flat = folder.name == q["dataset"]
    group = folder if flat else folder.parent
    if flat:
        folder = group / q["case"]
    summary = read(folder / "summary.json")
    qa = read(folder / "diagnostics.json") or summary.pop("qa_report", {})
    summary.pop("qa_report", None)
    report = read(group / "eval_3d_report.json") if q["dataset"] == "sample" else {}
    score = report.get("cases", {}).get(q["case"])
    return dict(path=str(path), summary=summary, qa=qa, score=score,
                stages=[stage(folder, summary, i) for i in (1, 2)],
                reference=q["dataset"] == "sample" and (DATA["sample"] / q["case"] / "reference.ifc").is_file())


def key_name(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,90}_(?:KEY|TOKEN)", name, re.I):
        raise ValueError("仅填写以 _KEY 或 _TOKEN 结尾的环境变量名")
    return name


def model_args(q):
    provider = q["provider"]
    if provider not in PRESETS:
        raise ValueError("Provider 无效")
    env = key_name(q["api_key_env"])
    url, model = q["base_url"].strip().rstrip("/"), q["model"].strip()
    parts = urlsplit(url)
    if (parts.scheme not in ("https", "http") or not parts.hostname or parts.username is not None
            or parts.fragment or parts.query or re.search(r"[\s\\?#@]", url) or len(url) > 400):
        raise ValueError("请填写无凭据和查询参数的 HTTP(S) 地址")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    if not re.fullmatch(r"[\w][\w./:-]{0,149}", model) or redact_secrets(model+url) != model+url:
        raise ValueError("模型名或地址格式不正确，请勿粘贴密钥")
    secret = read_api_key(env)
    if not secret or secret in model+url:
        raise ValueError("请先在系统中配置密钥，并检查模型名和地址")
    return ["--live-llm", "--llm-provider", provider, "--llm-model", model,
            "--llm-url", url, "--llm-api-key-env", env]


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.info = {"status": "idle", "logs": []}

    def start(self, q):
        d, c = identify(q, True)
        live = q.get("live") is True
        args = ["--dataset", d]
        if q.get("envelope_trial") is True:
            args.append("--envelope-trial")
        if c != "all":
            args.extend(["--case", c])
        if q.get("evaluate"):
            if d != "sample":
                raise ValueError("仅支持样题评测")
            args.append("--eval")
        if q.get("package"):
            if d != "preliminary" or c != "all":
                raise ValueError("打包和预检需要初赛全集")
            args.append("--zip")
        if live:
            policy = q.get("llm_mode", "auto")
            if policy not in ("auto","full"):
                raise ValueError("调用策略无效")
            args += model_args(q) + ["--llm-mode",policy]
            mode = q.get("stairs", "cross")
            if mode not in ("off", "text", "cross"):
                raise ValueError("楼梯复核模式无效")
            args.extend(["--stair-review",mode])
        name = q.get("out", "").strip() or ("workbench_runs/" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                                             + ("_llm" if live else "_offline"))
        folder = output(name)
        with self.lock:
            if self.info["status"] == "running":
                raise ValueError("已有任务正在执行")
            if folder.exists():
                raise ValueError("目录已存在，请换新名称，避免覆盖历史结果")
            folder.mkdir(parents=True)
            self.started = time.monotonic()
            self.info = dict(status="running", dataset=d, case=c, root=folder.relative_to(LOCAL).as_posix(),
                             live=live, logs=["正在启动 cad2bim/run.py …"], elapsed=0)
            commands = [[HERE / "worker.py", *args, "--out-root", folder]]
            if q.get("package"):
                commands.append([START / "preflight.py", folder / d / "submission.zip"])
            threading.Thread(target=self.execute, args=(commands, q.get("api_key_env") if live else None),
                             daemon=True).start()
        return self.snapshot()

    def execute(self, commands, env_name):
        success = False
        try:
            key = read_api_key(env_name) if env_name else ""
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            for name in list(env):
                if name.startswith("CAD2BIM_LLM_") and name != env_name:
                    del env[name]
            for cmd in commands:
                self.info["logs"].append("▶ " + cmd[0].name)
                with subprocess.Popen([sys.executable, "-u", *cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as proc:
                    for line in proc.stdout:
                        if key:
                            line = line.replace(key, "[REDACTED]")
                        self.info["logs"].append(redact_secrets(line.rstrip()))
                    if proc.wait() != 0:
                        self.info["logs"].append(f"退出码 {proc.returncode}")
                        return
            success = True
        except Exception as exc:
            self.info["logs"].append(type(exc).__name__)
        finally:
            with self.lock:
                self.info.update(status="done" if success else "failed",
                                 elapsed=round(time.monotonic()-self.started, 1))

    def snapshot(self):
        with self.lock:
            data = dict(self.info, logs=self.info["logs"][-600:])
            if data["status"] == "running":
                data["elapsed"] = round(time.monotonic()-self.started, 1)
            return data


job = Job()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def valid(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://"+host) == "http://"+host

    def send(self, data, mime="application/json", code=200, zipped=False):
        if not isinstance(data, bytes):
            data = redact_secrets(json.dumps(data, ensure_ascii=False, allow_nan=False)).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.send_header("Cache-Control", "no-store")
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        name = STATIC.get(urlsplit(self.path).path[1:])
        if not self.valid() or not name:
            return self.send_error(404)
        file = HERE / "static" / name
        self.send(file.read_bytes(), MIME[file.suffix])

    def do_POST(self):
        if not self.valid() or self.headers.get("X-Workbench") != "1":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size < 8192:
                raise ValueError("请求大小无效")
            q = json.loads(self.rfile.read(size))
            if self.path == "/api/mesh":
                d, c = identify(q)
                if q.get("reference"):
                    if d != "sample":
                        raise ValueError("初赛无参考模型")
                    path = DATA["sample"] / c / "reference.ifc"
                else:
                    path = find(q)
                return self.send(mesh.cached(path, LOCAL / "workbench_cache"), zipped=True)
            handlers = {
                "/api/catalog": catalog,
                "/api/case": lambda: detail(q),
                "/api/key": lambda: dict(ready=bool(read_api_key(key_name(q["name"])))),
                "/api/run": lambda: job.start(q),
                "/api/status": job.snapshot,
            }
            self.send(handlers[self.path]())
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.send({"error": str(exc) if type(exc) is ValueError else type(exc).__name__}, code=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--results-root", type=Path, help="Additional read-only output root")
    args = parser.parse_args()
    if args.results_root:
        EXTRA = args.results_root.resolve(strict=True)
        if EXTRA.name in DATA:
            EXTRA = EXTRA.parent
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        addr = f"http://127.0.0.1:{server.server_port}/"
        print(f"CAD2BIM  {addr}   Ctrl+C to stop", flush=True)
        if args.open:
            threading.Timer(0.4, webbrowser.open, args=(addr,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
