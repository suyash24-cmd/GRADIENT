"""A loopback-only, fixed-route HTTP service for one shared laboratory."""
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import platform

import numpy as np

from .services import Digits, asset, diagram
from .training import Config, Conflict, Lab

STATIC = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"), "/plots.js": ("plots.js", "text/javascript"),
         "/views.js": ("views.js", "text/javascript"), "/mark.svg": ("mark.svg","image/svg+xml")}
EVIDENCE = {"/api/benchmarks": "benchmarks.json", "/api/optimizers": "optimizers.json"}
GRAPH_NAMES = ("shared-scalar", "branched-tensor", "mlp-loss")

class StudioServer(HTTPServer):
    allow_reuse_address = True
    request_queue_size = 8

    def __init__(self, port):
        self.lab = Lab(asset("reference.json"))
        self.digits = Digits()
        super().__init__(("127.0.0.1", port), Handler)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(3)
        return sock, addr

    def server_close(self):
        self.lab.close()
        super().server_close()


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return obj


class Handler(BaseHTTPRequestHandler):
    server_version = "GradientStudio"
    def log_message(self, *args):
        pass

    def reply(self, status, payload, kind="application/json"):
        if kind == "application/json":
            payload = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        elif isinstance(payload, str):
            payload = payload.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind+"; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def local(self, post=False):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update(("localhost", "127.0.0.1"))
        origins = self.headers.get_all("Origin", [])
        if (host not in allowed or len(self.headers.get_all("Host", [])) != 1 or
            ((origins or post) and origins != ["http://"+host])):
            self.reply(403, {"error":"Expected a local, same-origin request."})
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        path = self.path
        if path in FILES:
            file, mime = FILES[path]
            self.reply(200, (STATIC/file).read_bytes(), mime)
        elif path == "/api/state":
            self.reply(200, self.server.lab.snapshot())
        elif path == "/api/runtime":
            self.reply(200, dict(python=platform.python_version(), numpy=np.__version__, defaults=asdict(Config())))
        elif path == "/api/digits":
            self.reply(200, self.server.digits.info)
        elif path in EVIDENCE:
            self.reply(200, asset(EVIDENCE[path]))
        elif path in {"/api/graph/"+n for n in GRAPH_NAMES}:
            self.reply(200, diagram(path.split("/")[-1]), "image/svg+xml")
        else:
            self.reply(404, {"error":"Unknown route."})

    def do_POST(self):
        if not self.local(post=True):
            return
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error":"Use application/json."})
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit() or self.headers.get("Transfer-Encoding"):
            return self.reply(400, {"error":"Invalid request framing."})
        if len(lengths[0])>5 or int(lengths[0])>4096:
            return self.reply(413, {"error":"Request exceeds 4096 bytes."})
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw)!=int(lengths[0]):
                raise ValueError("Incomplete JSON body.")
            obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
            if type(obj) is not dict:
                raise ValueError("Expected a JSON object.")
            lab = self.server.lab
            if self.path in ("/api/start", "/api/preview"):
                result = lab.configure(Config.parse(obj), self.path == "/api/start")
            elif self.path in {"/api/"+a for a in ("pause","resume","stop","reset","reference")}:
                if obj:
                    raise ValueError("This action takes no arguments.")
                result = lab.control(self.path.split("/")[-1])
            elif self.path == "/api/infer":
                if set(obj) != {"pixels"}:
                    raise ValueError("Expected only the pixels field.")
                result = self.server.digits.infer(obj["pixels"])
            else:
                return self.reply(404, {"error":"Unknown route."})
        except Conflict as exc:
            return self.reply(409, {"error":str(exc)})
        except (ValueError, RecursionError, TimeoutError):
            return self.reply(400, {"error":"Invalid configuration, pixels, or JSON body."})
        self.reply(200, result)
