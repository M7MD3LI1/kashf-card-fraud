"""Minimal HTTP API using only the Python standard library.

  GET  /health   -> {"status": "ok", ...}
  POST /predict  -> transaction JSON (V1..V28, Amount)
                    returns fraud probability + decision at tuned threshold

Run:  python -m kashf serve --port 8001
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .features import TransactionError
from .model import load_model, predict_transaction


def make_handler(model, threshold: float):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (stdlib naming)
            if self.path == "/health":
                self._send_json({"status": "ok", "threshold": threshold})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self):  # noqa: N802
            if self.path != "/predict":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                result = predict_transaction(model, threshold, payload)
            except TransactionError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"bad request: {exc}"}, status=400)
                return
            self._send_json(result)

        def log_message(self, format, *args):
            pass

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8001) -> None:
    model, metadata = load_model()
    server = ThreadingHTTPServer(
        (host, port), make_handler(model, metadata["threshold"]))
    print(f"listening on http://{host}:{port}  (POST /predict, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
