"""
FastAPI application entry point.

Launch with:
    uvicorn backend.main:app --reload --port 8000

Interactive API docs:
    http://localhost:8000/docs   (Swagger UI)
    http://localhost:8000/redoc  (ReDoc)
"""

from __future__ import annotations

import os
import sys

# Ensure the project root (parent of this file's directory) is on sys.path
# so that `import generator` works regardless of how uvicorn is invoked.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import files, generate, jobs, ofat

app = FastAPI(
    title="TER Synthetic Dataset Generator API",
    description=(
        "REST API for the Hybrid-model synthetic transactional dataset generator. "
        "Supports FIM (Frequent Itemset Mining) and HUIM (High Utility Itemset Mining) modes."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow the Vite dev server (port 5173) and any localhost origin
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(generate.router, prefix="/api", tags=["Generation"])
app.include_router(jobs.router,     prefix="/api", tags=["Jobs"])
app.include_router(files.router,    prefix="/api", tags=["Files"])
app.include_router(ofat.router,     prefix="/api", tags=["OFAT"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/api/health", tags=["Meta"])
async def health() -> dict:
    """Quick liveness check."""
    return {"status": "ok"}
