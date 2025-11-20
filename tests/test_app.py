# tests/test_app.py
import os
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
API_KEY = os.getenv("SOC_API_KEY", "test_key_not_set")

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_ask_unauthorized():
    r = client.post("/ask", json={"question": "What is lateral movement?"})
    assert r.status_code in (401, 500)  # 500 if SOC_API_KEY not set

def test_ask_smoke_if_configured():
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("INDEX_DIR"):
        return
    r = client.post("/ask", headers={"X-API-Key": API_KEY}, json={"question": "Map credential dumping"})
    assert r.status_code == 200
    body = r.json()
    assert "answer" in body
    assert isinstance(body.get("top_context"), list)
