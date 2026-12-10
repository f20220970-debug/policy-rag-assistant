"""FastAPI service: POST /ask {"question": "..."}"""
import os

from fastapi import FastAPI
from pydantic import BaseModel

from .answer import Answerer
from .pipeline import Pipeline

app = FastAPI(title="Policy wording assistant")
pipeline = Pipeline(os.getenv("CORPUS_DIR", "corpus/docs"), answerer=Answerer())


class Query(BaseModel):
    question: str


@app.post("/ask")
def ask(q: Query):
    ans, hits = pipeline.ask(q.question)
    return {"answer": ans.text, "citations": ans.citations, "refused": ans.refused,
            "retrieved": [{"id": c.chunk_id, "title": c.title, "heading": c.heading} for c, _ in hits]}
