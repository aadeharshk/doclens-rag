"""DocLens RAG as a REST API (FastAPI).

Endpoints
  GET  /health          liveness check + index size
  POST /documents       upload PDF/DOCX/TXT/MD files and (re)build the index
  POST /query           ask a question -> grounded answer with citations
  GET  /metrics         monitoring: request count, latency percentiles, refusal and error rates

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.core import HybridIndex, build_prompt, chunk_pages, cited_numbers, generate, load_file
from rag.monitoring import Monitor

SAMPLE = Path(__file__).parent / "sample_docs" / "northwind_employee_handbook.md"
REFUSAL = "I couldn't find that in the uploaded documents."

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("doclens")

app = FastAPI(title="DocLens RAG API", version="1.1.0",
              description="Retrieval-augmented question answering over your documents, with citations.")
monitor = Monitor()
state: dict = {}


def _index_files(files: list[tuple[str, bytes]]) -> HybridIndex:
    pages = [p for name, data in files for p in load_file(name, data)]
    index = HybridIndex(chunk_pages(pages))
    state.update(index=index, files=[n for n, _ in files])
    log.info("indexed files=%s chunks=%d", state["files"], len(index.chunks))
    return index


def get_index() -> HybridIndex:
    if "index" not in state:
        _index_files([(SAMPLE.name, SAMPLE.read_bytes())])
    return state["index"]


class QueryIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    k: int = Field(4, ge=1, le=10, description="Passages sent to the LLM")
    mode: str = Field("vector", pattern="^(vector|hybrid|keyword)$")
    generate_answer: bool = Field(True, description="False = retrieval only (no LLM call)")


class Source(BaseModel):
    n: int
    label: str
    text: str
    cited: bool


class QueryOut(BaseModel):
    answer: str | None
    provider: str | None
    sources: list[Source]
    retrieval_ms: float
    total_ms: float


@app.get("/health")
def health():
    index = get_index()
    return {"status": "ok", "files": state["files"], "chunks": len(index.chunks)}


@app.post("/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    payload = [(f.filename, await f.read()) for f in files]
    try:
        index = _index_files(payload)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    return {"files": state["files"], "chunks": len(index.chunks)}


@app.post("/query", response_model=QueryOut)
def query(body: QueryIn):
    t0 = time.perf_counter()
    hits = get_index().search(body.question, k=body.k, mode=body.mode)
    t_ret = (time.perf_counter() - t0) * 1000
    answer = provider = None
    error = False
    if body.generate_answer:
        try:
            answer, provider = generate(build_prompt(body.question, hits))
        except RuntimeError as exc:
            error = True
            monitor.record(t_ret, (time.perf_counter() - t0) * 1000, refused=False, error=True)
            log.warning("llm_error question=%r err=%s", body.question, exc)
            raise HTTPException(status_code=503, detail=str(exc))
    used = cited_numbers(answer or "")
    total = (time.perf_counter() - t0) * 1000
    refused = bool(answer) and REFUSAL.lower() in answer.lower()
    if not error:
        monitor.record(t_ret, total, refused=refused, error=False)
    log.info("query mode=%s k=%d retrieval_ms=%.1f total_ms=%.1f cited=%s refused=%s",
             body.mode, body.k, t_ret, total, sorted(used), refused)
    return QueryOut(
        answer=answer, provider=provider, retrieval_ms=round(t_ret, 1), total_ms=round(total, 1),
        sources=[Source(n=i, label=c.label(), text=c.text, cited=i in used) for i, c in enumerate(hits, 1)])


@app.get("/metrics")
def metrics():
    return monitor.snapshot()
