from fastapi.testclient import TestClient

from dxai.api import app


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert set(response.json()["artifacts"]) == {"risk_model", "sentiment_model", "review_index"}


def test_ask_validates_input():
    response = TestClient(app).post("/ask", json={"question": "a", "k": 100})
    assert response.status_code == 422
