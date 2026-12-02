"""General-Transistor - virtual display server (browser presentation)."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .display import snapshot_png
from .trace import encode as encode_trace

ASSETS = Path(__file__).resolve().parent / "assets"
TRACE_FRAMES = 240


class DisplayHub:
    """Owns the engine, advances it in a background thread, serves frames."""

    def __init__(self, engine, kind: str, fps: float = 8.0,
                 trace_frames: int = TRACE_FRAMES):
        self.engine = engine
        self.kind = kind
        self.fps = max(0.5, float(fps))
        self.lock = threading.Lock()
        self.running = True
        self.frame_no = 0
        self.trace: deque[tuple[list[float], list[float]]] = deque(
            maxlen=max(8, int(trace_frames)))
        self.metrics: dict[str, Any] = engine.metrics()
        self._record()
        self.png = snapshot_png(engine.frame(), engine.width, engine.height, self.metrics)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _record(self) -> None:
        """Keep the recent duty/temperature field for the trace download."""
        st = self.engine.state()
        self.trace.append((st["duty"], st["temp"]))

    def _loop(self) -> None:
        period = 1.0 / self.fps
        while self.running:
            t0 = time.time()
            try:
                with self.lock:
                    self.engine.step()
                    self.frame_no += 1
                    self.metrics = self.engine.metrics()
                    self._record()
                    self.png = snapshot_png(self.engine.frame(), self.engine.width,
                                            self.engine.height, self.metrics)
            except Exception as exc:  # pragma: no cover - keep serving
                print(f"[gt] display loop error: {exc}")
                self.running = False
            time.sleep(max(0.0, period - (time.time() - t0)))

    def stop(self) -> None:
        self.running = False
        # Join the display thread before the caller closes the engine: the
        # loop holds the engine lock and would otherwise step a freed handle.
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


def _handler(hub: DisplayHub, page: bytes):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # silence per request logging
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                # The desktop client aborts a superseded /frame.png poll when it
                # advances a frame; this is expected, not a server fault.
                pass

        def _json(self, payload: Any, code: int = 200) -> None:
            self._send(json.dumps(payload).encode(), "application/json", code)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            path = url.path
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}

            if path in ("/", "/index.html"):
                self._send(page, "text/html; charset=utf-8")
                return
            if path == "/control":
                self._control(q)
                return
            if path == "/fault":
                self._fault(q)
                return
            if path.startswith("/sector/"):
                self._sector(path)
                return
            if path == "/frame.png":
                with hub.lock:
                    png = hub.png
                self._send(png, "image/png")
                return
            if path == "/console.json":
                # Live serial console of the running guest (pop-os / vm).
                with hub.lock:
                    getter = getattr(hub.engine, "console", None)
                    text = getter() if callable(getter) else ""
                    wl = hub.metrics.get("workload")
                    m = dict(hub.metrics.get("workload_data", {}))
                self._json({"workload": wl, "console": text, "data": m})
                return
            if path == "/state.json":
                with hub.lock:
                    metrics = dict(hub.metrics)
                    frame_no = hub.frame_no
                    state = hub.engine.state()
                    controls = hub.engine.controls()
                metrics["frame_no"] = frame_no
                metrics["engine"] = hub.kind
                metrics["sectors"] = state
                metrics["controls"] = controls
                self._json(metrics)
                return
            if path == "/validate.json":
                with hub.lock:
                    report = hub.engine.validate()
                self._json(report)
                return
            if path == "/trace.bin":
                with hub.lock:
                    cols = int(hub.engine.params.get("sector_cols", 32))
                    rows = int(hub.engine.params.get("sector_rows", 16))
                    frames = list(hub.trace)
                body = encode_trace(cols, rows, frames)
                self._send(body, "application/octet-stream")
                return
            self._send(b"not found", "text/plain", 404)

        def _control(self, q: dict[str, str]) -> None:
            with hub.lock:
                if "key" in q and "value" in q:
                    try:
                        ok = hub.engine.set_control(q["key"], float(q["value"]))
                    except (TypeError, ValueError):
                        self._json({"ok": False, "error": "bad control value"}, 400)
                        return
                    self._json({"ok": ok, "controls": hub.engine.controls()})
                    return
                self._json(hub.engine.controls())

        def _fault(self, q: dict[str, str]) -> None:
            try:
                idx = int(q.get("index", "-1"))
            except ValueError:
                self._json({"ok": False, "error": "bad sector index"}, 400)
                return
            dead = q.get("dead", "1") not in ("0", "false", "no")
            with hub.lock:
                hub.engine.kill_sector(idx, dead)
                state = hub.engine.state()
                report = hub.engine.sector(idx)
            self._json({"ok": True, "index": idx, "dead": dead, "sector": report,
                        "dead_sectors": sum(state["dead"])})

        def _sector(self, path: str) -> None:
            tail = path[len("/sector/"):]
            if tail.endswith(".json"):
                tail = tail[:-len(".json")]
            try:
                idx = int(tail)
            except ValueError:
                self._json({"error": "bad sector index"}, 400)
                return
            with hub.lock:
                self._json(hub.engine.sector(idx))

    return Handler


def run_server(args: Any, engine_pair) -> int:
    engine, kind = engine_pair
    hub = DisplayHub(engine, kind, fps=getattr(args, "fps", 8.0))
    # Guest-console workloads (pop-os / vm) get the honest RV64 emulator console;
    # everything else shows the fabric telemetry display.
    wl = str(engine.metrics().get("workload") or "")
    if wl in ("pop-os", "vm"):
        page_name = "emulator_console.html"
    else:
        page_name = "display.html"
    page = (ASSETS / page_name).read_bytes()
    httpd = ThreadingHTTPServer((args.host, args.port), _handler(hub, page))
    url = f"http://{args.host}:{args.port}/"
    print(f"[gt] virtual display served at {url}  (ctrl-c to stop)")
    print(f"[gt] workload={engine.metrics().get('workload')} engine={kind}")
    if wl == "pop-os":
        print("[gt] NOTE: no real Pop!_OS is running - this workload is an RV64IM test")
        print("[gt]      program on the guest console. The window states this plainly.")
    print("[gt] endpoints: /state.json /frame.png /console.json /control "
          "/sector/<n>.json /validate.json /trace.bin /fault?index=N")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[gt] shutting down")
    finally:
        hub.stop()
        httpd.shutdown()
        engine.close()
    return 0
