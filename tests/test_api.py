import time

from fastapi.testclient import TestClient

from diffusionserve.models import Synthetic
from diffusionserve.service import create_app


def test_api():
    with TestClient(create_app(Synthetic())) as c:
        assert c.get("/health").json()["ready"]
        assert c.post("/v1/generate", json={"prompt": ""}).status_code == 422
        assert c.get("/v1/requests/missing").status_code == 404
        resp = c.post(
            "/v1/infilling",
            json={"prompt": "x", "suffix": "z", "policy": "auto", "max_new_tokens": 3},
        )
        assert resp.status_code == 202
        url = "/v1/requests/" + resp.json()["request_id"]
        for _ in range(200):
            data = c.get(url).json()
            if data["status"] == "COMPLETED":
                break
            time.sleep(0.01)
        assert len(data["output"]) == 3 and data["fallback"]
        job = c.post("/v1/generate", json={"prompt": "cancel"})
        url = "/v1/requests/" + job.json()["request_id"]
        c.post(url + "/cancel")
        time.sleep(0.05)
        assert c.get(url).json()["status"] == "CANCELLED"
