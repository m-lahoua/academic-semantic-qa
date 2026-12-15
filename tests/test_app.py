"""Tests of the app (real models, so the first run takes about 30 s).
Run from the project root:   python -m pytest tests -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # starts the app: loads the models once for all tests
        yield c


def ask(client, **body):
    return client.post("/search", json=body)


# ---------------------------------------------------------------- normal use
def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_french_question(client):
    r = ask(client, query="Qu'est-ce que HDFS ?", k=5)
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) == 5
    assert data["answer"]
    assert any("hdfs" in x["text"].lower() for x in data["results"][:3])


def test_english_question(client):
    r = ask(client, query="What is a data warehouse?", k=3)
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) == 3
    assert data["answer"]


def test_results_are_ranked(client):
    results = ask(client, query="Qu'est-ce que HDFS ?", k=10).json()["results"]
    scores = [x["score"] for x in results]
    assert scores == sorted(scores, reverse=True)
    assert [x["rank"] for x in results] == list(range(1, 11))


def test_result_fields(client):
    first = ask(client, query="Qu'est-ce que HDFS ?").json()["results"][0]
    for key in ("rank", "passage_id", "score", "file_name", "semester", "subject", "lang", "text"):
        assert key in first


def test_default_k_is_5(client):
    assert len(ask(client, query="Qu'est-ce que HDFS ?").json()["results"]) == 5


# ---------------------------------------------------------------- filters
def test_semester_filter(client):
    results = ask(client, query="Qu'est-ce que HDFS ?", semester="S5").json()["results"]
    assert results and all(x["semester"] == "S5" for x in results)


def test_language_filter(client):
    results = ask(client, query="What is a data warehouse?", lang="en", k=5).json()["results"]
    assert results and all(x["lang"] == "en" for x in results)


def test_empty_filters_are_ignored(client):
    r = ask(client, query="Qu'est-ce que HDFS ?", semester="", lang=None)
    assert r.status_code == 200 and len(r.json()["results"]) == 5


# ---------------------------------------------------------------- invalid inputs
@pytest.mark.parametrize("body", [
    {"query": ""},                                   # empty
    {"query": "     "},                              # spaces only
    {"query": "?!?! 123 ..."},                       # no words
    {"query": "a" * 400},                            # too long
    {"query": 12345},                                # not text
    {"query": None},                                 # no text
    {},                                              # query missing
    {"query": "hdfs", "k": 0},                       # k too small
    {"query": "hdfs", "k": 100},                     # k too big
    {"query": "hdfs", "k": "five"},                  # k not a number
    {"query": "hdfs", "semester": "S9"},             # unknown semester
    {"query": "hdfs", "lang": "de"},                 # unsupported language
])
def test_invalid_input_gives_400_with_message(client, body):
    r = client.post("/search", json=body)
    assert r.status_code == 400
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_body_that_is_not_json(client):
    r = client.post("/search", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_unknown_page(client):
    assert client.get("/nothing-here").status_code == 404