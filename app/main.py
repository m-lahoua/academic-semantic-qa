"""Backend of the app.  Run from the project root:   uvicorn app.main:app
Then open http://127.0.0.1:8000
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.search import SearchEngine

engine = {}          # filled once at startup


@asynccontextmanager
async def lifespan(app):
    engine["search"] = SearchEngine()       # loads the models and the embeddings (about 20-30 s)
    yield


app = FastAPI(title="Semantic search over my course material", lifespan=lifespan)


class Query(BaseModel):
    # Any: wrong types reach SearchEngine.check(), which answers with a readable message
    query: Any = None
    k: Any = 5
    semester: Any = None
    lang: Any = None


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/search")
def search(q: Query):
    try:
        return engine["search"].search(q.query, q.k, q.semester, q.lang)
    except ValueError as e:                  # invalid input -> 400 with the message
        raise HTTPException(status_code=400, detail=str(e))