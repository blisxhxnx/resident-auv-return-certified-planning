"""Local HTTP/JSON service exposing the LiveMissionEngine to the 3D browser view.

Endpoints
---------
GET  /                    3D simulation page (app/static/sim3d.html)
GET  /static/<file>       Static assets (three.js is vendored locally - works offline)
GET  /api/graph           Lattice topology + scenario geometry (refetched when 'version' changes)
GET  /api/state           Live snapshot (vehicle, route, blocked vertices, certificate, health, ...)
POST /api/control         {"action": "start"|"pause"|"resume"|"reset"|"speed", "value": float}
POST /api/obstacles       {"op": "add", "x", "y", "radius"} | {"op": "remove", "x", "y"} | {"op": "clear"}
POST /api/edges           {"op": "block"|"unblock"|"toggle", "a": vertex_index, "b": vertex_index} | {"op": "clear"}
POST /api/faults          {"actuator": {...}, "battery": {...}, "sensor": {...}}
POST /api/config          {"scenario", "method", "seed", "env": {...}}  (reset with a new mission)
"""

from __future__ import annotations

import json
import mimetypes
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from resident_auv.live.engine import LiveMissionEngine, SCENARIOS, METHODS

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _make_handler(service: "LiveService"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # silence default access log
            pass

        # ---------------------------------------------------------- helpers
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, allow_nan=False).encode("utf-8"), "application/json")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception:
                return {}

        # ---------------------------------------------------------- routes
        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            eng = service.engine
            try:
                if path in ("/", "/index.html"):
                    return self._static("sim3d.html")
                if path.startswith("/static/"):
                    return self._static(path[len("/static/"):])
                if path == "/api/state":
                    return self._json(eng.snapshot())
                if path == "/api/graph":
                    return self._json(eng.graph_payload())
                if path == "/api/edge":
                    from urllib.parse import parse_qs, urlparse
                    q = parse_qs(urlparse(self.path).query)
                    return self._json(eng.edge_info(int(q["a"][0]), int(q["b"][0])))
                if path == "/api/meta":
                    return self._json({"scenarios": {k: v["label"] for k, v in SCENARIOS.items()},
                                       "methods": METHODS})
                return self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # pragma: no cover - reported to the client
                self._json({"error": str(exc)}, 500)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            eng = service.engine
            data = self._body()
            try:
                if path == "/api/control":
                    act = data.get("action")
                    if act in ("start", "resume"):
                        eng.start()
                    elif act == "pause":
                        eng.pause()
                    elif act == "reset":
                        eng.reset()
                    elif act == "speed":
                        eng.set_speed(float(data.get("value", 1.0)))
                    else:
                        return self._json({"ok": False, "error": f"unknown action {act}"}, 400)
                    return self._json({"ok": True})
                if path == "/api/obstacles":
                    op = data.get("op")
                    if op == "add":
                        return self._json(eng.add_obstacle(float(data["x"]), float(data["y"]),
                                                           float(data.get("radius", 1.5))))
                    if op == "remove":
                        if "id" in data:
                            return self._json(eng.remove_obstacle(obstacle_id=str(data["id"])))
                        return self._json(eng.remove_obstacle(x=float(data["x"]), y=float(data["y"])))
                    if op == "clear":
                        return self._json(eng.clear_obstacles())
                    return self._json({"ok": False, "error": f"unknown op {op}"}, 400)
                if path == "/api/edges":
                    op = data.get("op")
                    if op == "block":
                        return self._json(eng.block_edge(int(data["a"]), int(data["b"])))
                    if op == "unblock":
                        return self._json(eng.unblock_edge(int(data["a"]), int(data["b"])))
                    if op == "toggle":
                        a, b = int(data["a"]), int(data["b"])
                        closed = {frozenset(e) for e in eng.snapshot()["closed_edges"]}
                        return self._json(eng.unblock_edge(a, b) if frozenset((a, b)) in closed else eng.block_edge(a, b))
                    if op == "clear":
                        return self._json(eng.clear_edge_closures())
                    return self._json({"ok": False, "error": f"unknown op {op}"}, 400)
                if path == "/api/faults":
                    eng.apply_live_settings(data)
                    return self._json({"ok": True})
                if path == "/api/config":
                    eng.configure(str(data.get("scenario", eng.scenario)), str(data.get("method", eng.method)),
                                  int(data.get("seed", eng.seed)), data.get("env", eng.env_overrides))
                    return self._json({"ok": True})
                return self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)

        def _static(self, rel: str):
            rel = rel.replace("\\", "/")
            full = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if not full.startswith(os.path.normpath(STATIC_DIR)) or not os.path.isfile(full):
                return self._json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if full.endswith(".js"):
                ctype = "application/javascript"
            with open(full, "rb") as fh:
                return self._send(200, fh.read(), ctype)

    return Handler


def _find_free_port(preferred: int) -> int:
    for port in list(range(preferred, preferred + 30)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveService:
    """Engine + background stepping thread + HTTP server (all in-process)."""

    def __init__(self, scenario: str = "s1", method: str = "proposed", seed: int = 42,
                 port: int = 8765, host: str = "127.0.0.1"):
        self.engine = LiveMissionEngine(scenario, method, seed)
        # Warm up CasADi/IPOPT (first solve is slow) so 'Start' responds immediately
        for _ in range(6):
            self.engine.step_once()
        self.engine.reset()
        self.engine.start_background()
        self.port = _find_free_port(port)
        self.host = host
        self.httpd = ThreadingHTTPServer((host, self.port), _make_handler(self))
        self.httpd.daemon_threads = True
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="live-auv-http", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}/"

    def shutdown(self) -> None:
        self.engine.stop_background()
        self.httpd.shutdown()
        self.httpd.server_close()


_SERVICE: Optional[LiveService] = None


def get_service() -> LiveService:
    """Process-wide singleton (used by the Streamlit app)."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = LiveService()
    return _SERVICE


if __name__ == "__main__":  # Standalone: python -m app.live_server
    import time
    import webbrowser

    svc = LiveService()
    print(f"Resident AUV live 3D simulation at {svc.url}  (Ctrl+C to stop)")
    try:
        webbrowser.open(svc.url)
    except Exception:
        pass
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        svc.shutdown()
