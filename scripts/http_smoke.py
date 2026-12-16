"""Exercise the real loopback socket and checkpoint, then stop this server."""

import json
import socket
import sys
import threading
import time
from pathlib import Path

import requests
import uvicorn

from diffusionserve.models import Adapter
from diffusionserve.profile import save
from diffusionserve.service import create_app


def main():
    key = "tiny-a2d-mdlm"
    table = json.loads(Path("results/raw/pilot/table.json").read_text())
    app = create_app(Adapter(key), key, table=table)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        base = f"http://{host}:{port}"
        server = uvicorn.Server(uvicorn.Config(app, access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            evidence = {}
            for path in ("health", "v1/models", "v1/capabilities", "v1/runtime/status"):
                result = requests.get(base + "/" + path, timeout=5)
                result.raise_for_status()
                evidence[path] = result.json()
            for label, body in [
                (
                    "generate",
                    dict(
                        prompt="Answer only with a number. What is 2 + 5?",
                        policy="auto",
                        task="qa",
                        max_new_tokens=16,
                    ),
                ),
                (
                    "infilling",
                    dict(prompt="return ", suffix="\n", max_new_tokens=4, steps=4),
                ),
                ("cancel", dict(prompt="Write a poem.", max_new_tokens=64, steps=64)),
            ]:
                path = label if label != "cancel" else "generate"
                res = requests.post(base + "/v1/" + path, json=body, timeout=10)
                assert res.status_code == 202, res.text
                url = base + "/v1/requests/" + res.json()["request_id"]
                if label == "cancel":
                    requests.post(url + "/cancel", timeout=5).raise_for_status()
                for _ in range(600):
                    state = requests.get(url, timeout=5).json()
                    if state["status"] in (
                        "COMPLETED",
                        "CANCELLED",
                        "FAILED",
                        "REJECTED",
                    ):
                        break
                    time.sleep(0.05)
                assert state["status"] == (
                    "CANCELLED" if label == "cancel" else "COMPLETED"
                ), state
                evidence[label] = state
            save(sys.argv[1], evidence)
        finally:
            server.should_exit = True
            thread.join(timeout=15)


if __name__ == "__main__":
    main()
