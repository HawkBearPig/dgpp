#!/usr/bin/env python3
"""Check where the prompts sent by the agentic stream benchmark diverge."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve_agentic_streams.py"


class AgenticStreamsTest(unittest.TestCase):
    def test_first_turn(self):
        bodies = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
                                 b'"usage":{"prompt_tokens":100,"completion_tokens":1}}\n\ndata: [DONE]\n\n')

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as out:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for mode in ("tools", "essay"):
                    for where in ("all", "start", "end", "user"):
                        with self.subTest(mode=mode, where=where):
                            bodies.clear()
                            subprocess.run(
                                [sys.executable, str(SCRIPT), *map(str, server.server_address),
                                 "--model", "fixture", "--out", out, "--system-words", "16",
                                 "--prompt-mode", mode, "--differ-at", where, "--tool-list", "4",
                                 "--streams", "2", "--turns", "1"],
                                check=True, timeout=15, stdout=subprocess.DEVNULL)
                            a, b = bodies
                            self.assertEqual(a.get("tools"), b.get("tools"))
                            self.assertEqual(len(a.get("tools", [])), 4 if mode == "tools" else 0)
                            self.assertEqual(a["messages"][0] == b["messages"][0], where == "user")
                            users = [body["messages"][1]["content"] for body in bodies]
                            self.assertEqual(users[0] != users[1], where == "user")
                            for user in users:
                                self.assertIn("essay" if mode == "essay" else "Begin the plan", user)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
