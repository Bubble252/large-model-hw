"""Loopback UI for the on-demand, single-GPU research assistant."""
import argparse
import json
import os
import subprocess
import re
from archive import Archive
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Handler(BaseHTTPRequestHandler):
    def send_body(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        files = {"/": ("index.html", "text/html"), "/desk.css": ("desk.css", "text/css"),
                 "/desk.js": ("desk.js", "text/javascript")}
        if self.path in files:
            file, mime = files[self.path]
            return self.send_body(200, (ROOT / "web" / file).read_bytes(), mime + "; charset=utf-8")
        match = re.fullmatch(r"/api/dossiers/(600519|301308)(?:/([0-9]{1,12}))?", self.path)
        if match:
            ticker, version = match.groups()
            store = self.server.archive
            data = store.read(ticker, int(version)) if version else store.history(ticker)
            if data is not None:
                return self.send_body(200, json.dumps(data).encode(), "application/json")
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/ask":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("查询大小超限")
            q = json.loads(self.rfile.read(size))
            if q["code"] not in ("600519", "301308") or not isinstance(q["question"], str) or not q["question"].strip():
                raise ValueError("请选择公司并填写问题")
            date.fromisoformat(q["cutoff"])
        except (KeyError, ValueError, TypeError) as err:
            self.send_body(400, json.dumps({"error": str(err)}).encode(), "application/json")
            return
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "-p", os.environ.get("G006_SSH_PORT", "22"), os.environ["G006_SSH_HOST"],
               f"bash {os.environ['G006_REMOTE_ROOT']}/src/{self.server.revision}/部署/web_query.sh"]
        try:
            proc = subprocess.run(cmd, input=json.dumps(q), text=True, capture_output=True, timeout=480)
            if proc.returncode:
                reason = proc.stderr.strip().splitlines() or ["远端服务启动失败"]
                raise RuntimeError(reason[-1])
            result = next(line[7:] for line in proc.stdout.splitlines() if line.startswith("RESULT "))
            record = self.server.archive.save(q, json.loads(result))
            self.send_body(200, json.dumps(record).encode(), "application/json; charset=utf-8")
        except (RuntimeError, OSError, subprocess.TimeoutExpired, StopIteration) as err:
            self.send_body(503, json.dumps({"error": str(err) or "缺少模型回执"}).encode(), "application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18652)
    parser.add_argument("--revision", help="deployed commit, defaults to last runtime change")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/dossiers.sqlite3")
    args = parser.parse_args()
    rev = args.revision or subprocess.check_output(["git", "-C", str(ROOT), "log", "-1",
        "--format=%h", "--", "agent", "部署"], text=True).strip()
    if not (7 <= len(rev) <= 40 and all(c in "0123456789abcdef" for c in rev)):
        parser.error("revision must be a commit hash")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.archive = Archive(args.archive)
    server.revision = rev
    server.serve_forever()
