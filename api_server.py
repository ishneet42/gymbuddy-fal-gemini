"""
REST API server wrapping the fal pipeline.

Endpoints:
    POST /generate  — full pipeline (equipment image → 2D trainer → 3D scene)
        Body: JSON with base64-encoded image
        {
            "image": "<base64 string>",
            "equipment_prompt": "lat pulldown machine"  (optional)
        }
        Returns: JSON with body_mesh_url, scene_url, focal_length, timings, etc.

    GET  /health     — health check

Usage:
    python3 api_server.py                  # http://localhost:8000
    python3 api_server.py --port 9000      # http://localhost:9000
"""

import argparse
import base64
import http.server
import json
import os
import sys
import tempfile
import traceback

from pipeline import run_pipeline


class APIHandler(http.server.BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path == "/health":
            self._json_response(200, {"status": "ok"})
        else:
            self._json_response(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/generate":
            self._handle_generate()
        else:
            self._json_response(404, {"error": "Not found"})

    # ── /generate ───────────────────────────────────────────────────
    def _handle_generate(self):
        content_type = self.headers.get("Content-Type", "")

        if "application/json" not in content_type:
            self._json_response(400, {"error": "Content-Type must be application/json"})
            return

        try:
            content_length = int(self.headers["Content-Length"])
            raw = self.rfile.read(content_length)
            data = json.loads(raw)

            image_b64 = data.get("image")
            if not image_b64:
                self._json_response(400, {"error": "Missing 'image' field (base64-encoded)"})
                return

            equipment_prompt = data.get("equipment_prompt", "gym equipment")

            # Decode base64 → image bytes
            image_bytes = base64.b64decode(image_b64)

            # Save to temp file
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            try:
                result = run_pipeline(tmp_path, equipment_prompt)
                self._json_response(200, {
                    "body_mesh_url": result["body_mesh_url"],
                    "scene_url": result["scene_url"],
                    "focal_length": result.get("focal_length"),
                    "cost": result.get("cost"),
                    "processing_time": result.get("processing_time"),
                    "total_pipeline_time": result.get("total_pipeline_time"),
                })
            finally:
                os.unlink(tmp_path)

        except json.JSONDecodeError:
            self._json_response(400, {"error": "Invalid JSON"})
        except base64.binascii.Error:
            self._json_response(400, {"error": "Invalid base64 in 'image' field"})
        except Exception as e:
            traceback.print_exc()
            self._json_response(500, {"error": str(e)})

    # ── JSON response helper ────────────────────────────────────────
    def _json_response(self, status_code, data):
        body = json.dumps(data, indent=2).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"  [{self.log_date_time_string()}] {args[0]}\n")


def main():
    parser = argparse.ArgumentParser(description="REST API for gym trainer pipeline")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    args = parser.parse_args()

    server = http.server.HTTPServer(("0.0.0.0", args.port), APIHandler)

    print(f"API server running at http://localhost:{args.port}/")
    print()
    print("Endpoints:")
    print(f"  POST http://localhost:{args.port}/generate")
    print(f"  GET  http://localhost:{args.port}/health")
    print()
    print("Example (Terminal 2):")
    print(f'  BASE64=$(base64 -i equipment.png)')
    print(f'  curl -X POST http://localhost:{args.port}/generate \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"image": "\'$BASE64\'", "equipment_prompt": "lat pulldown machine"}}\'')
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
