"""Тесты API. Агент замокан — обращений к LLM и трат токенов нет.

TestClient создаётся без контекстного менеджера, поэтому lifespan не запускается
и модель эмбеддингов не грузится.
"""
import pytest
from fastapi.testclient import TestClient
from langgraph.errors import GraphRecursionError

from src.api import main as api


@pytest.fixture
def client():
    return TestClient(api.app)


def test_empty_question_rejected(client):
    assert client.post("/chat", json={"question": "   "}).status_code == 400


def test_too_long_question_rejected(client):
    r = client.post("/chat", json={"question": "а" * 2500})
    assert r.status_code == 413


def test_missing_field_rejected(client):
    assert client.post("/chat", json={}).status_code == 422


def test_successful_answer(client, monkeypatch):
    monkeypatch.setattr(api, "run_agent", lambda q: "Ответ. [источник: async.md#1]")
    r = client.post("/chat", json={"question": "Чем async отличается от def?"})
    assert r.status_code == 200
    assert "источник:" in r.json()["answer"]


def test_recursion_error_becomes_503(client, monkeypatch):
    """Агентная петля недетерминирована по длине; срабатывание предохранителя
    не должно выглядеть как поломка сервиса."""
    def boom(q):
        raise GraphRecursionError("limit reached")

    monkeypatch.setattr(api, "run_agent", boom)
    assert client.post("/chat", json={"question": "вопрос"}).status_code == 503


def test_rate_limit_becomes_429(client, monkeypatch):
    def boom(q):
        raise RuntimeError("Error code: 429 - rate_limit_exceeded")

    monkeypatch.setattr(api, "run_agent", boom)
    assert client.post("/chat", json={"question": "вопрос"}).status_code == 429


def test_unexpected_error_hides_internals(client, monkeypatch):
    """Наружу не должны утекать пути, имена моделей и трейсбеки."""
    def boom(q):
        raise RuntimeError("C:/Users/User/secret/path failed with key sk-abc123")

    monkeypatch.setattr(api, "run_agent", boom)
    r = client.post("/chat", json={"question": "вопрос"})
    assert r.status_code == 500
    body = r.text.lower()
    assert "sk-abc123".lower() not in body
    assert "users" not in body


@pytest.mark.integration
def test_health_reports_chunks(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] > 0