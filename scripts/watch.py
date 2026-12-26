"""Watch a trained walker live, in the real simulator: uv run scripts/watch.py

Opens a page on this computer only. Press Control-C here to stop.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from supermimic_walker.body import DT, MAX_SPEED
from supermimic_walker.walker_view import WalkerView

PAGE = Path(__file__).parent.parent / "demo" / "live.html"


class Show:
    """Runs the walker in real time and keeps the latest picture of it."""

    def __init__(self, view: WalkerView):
        self.view, self.falls, self.push = view, 0, 0.0
        self.frame, self.ready = "", threading.Condition()

    def run(self) -> None:
        due = time.perf_counter()
        while True:
            push, self.push = self.push, 0.0
            self.falls += self.view.step(push)
            picture = {
                "limbs": self.view.limbs(),
                "asked": self.view.speed,
                "speed": float(self.view.data.qvel[0]),
                "falls": self.falls,
            }
            with self.ready:
                self.frame = json.dumps(picture)
                self.ready.notify_all()
            due = max(due + DT, time.perf_counter() - DT)
            time.sleep(max(0.0, due - time.perf_counter()))


def make_handler(show: Show):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._start("text/html; charset=utf-8")
                self.wfile.write(PAGE.read_bytes())
            elif self.path == "/frames":
                self._start("text/event-stream")
                try:
                    while True:
                        with show.ready:
                            show.ready.wait()
                            frame = show.frame
                        self.wfile.write(f"data: {frame}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the page was closed
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "speed" in body:
                show.view.speed = min(MAX_SPEED, max(0.0, float(body["speed"])))
            if "push" in body:
                show.push = min(1.0, max(-1.0, float(body["push"])))
            self.send_response(204)
            self.end_headers()

        def _start(self, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def log_message(self, *_) -> None:
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="runs/supermimic-0.pt")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    show = Show(WalkerView(args.controller, speed=1.0))
    threading.Thread(target=show.run, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(show))
    server.daemon_threads = True
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
