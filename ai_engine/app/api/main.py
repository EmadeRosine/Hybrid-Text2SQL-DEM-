from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ai_engine.app.routing.complexity_classifier import QueryComplexityClassifier
from ai_engine.app.routing.hybrid_router import HybridQueryRouter


class ClassifyRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question")
    linked_tables: Optional[List[str]] = Field(
        default=None,
        description="Optional list of linked table names from schema linking",
    )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question")
    db_id: str = Field(..., min_length=1, description="Spider database identifier")
    linked_tables: Optional[List[str]] = Field(default=None)
    force_target: Optional[str] = Field(
        default=None,
        description="Optional override: 'local' or 'cloud'",
    )


def create_app(
    *,
    router: Optional[HybridQueryRouter] = None,
    classifier: Optional[QueryComplexityClassifier] = None,
    local_fn: Optional[Callable[[str, str], Any]] = None,
    cloud_fn: Optional[Callable[[str, str], Any]] = None,
) -> FastAPI:
    """
    Factory for the Hybrid Text-to-SQL FastAPI service.
    Pass a custom `router` or `local_fn`/`cloud_fn` for testing or production wiring.
    """
    app = FastAPI(
        title="Hybrid Text-to-SQL AI Engine",
        version="0.1.0",
        description="Low-resource hybrid edge-cloud Text-to-SQL API.",
    )

    active_classifier = classifier or QueryComplexityClassifier()
    active_router = router
    if active_router is None and local_fn is not None:
        active_router = HybridQueryRouter(
            local_fn=local_fn,
            cloud_fn=cloud_fn,
            classifier=active_classifier,
            cloud_available=cloud_fn is not None,
        )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "router_ready": active_router is not None,
            "cloud_configured": bool(
                active_router is not None and active_router.cloud_fn is not None
            ),
        }

    @app.post("/classify")
    def classify(payload: ClassifyRequest) -> Dict[str, Any]:
        result = active_classifier.classify(
            payload.question,
            linked_tables=payload.linked_tables,
        )
        return result.to_dict()

    @app.post("/query")
    def query(payload: QueryRequest) -> Dict[str, Any]:
        if active_router is None:
            raise HTTPException(
                status_code=503,
                detail="HybridQueryRouter is not configured on this server instance.",
            )
        if payload.force_target not in (None, "local", "cloud"):
            raise HTTPException(
                status_code=400,
                detail="force_target must be 'local', 'cloud', or omitted.",
            )
        result = active_router.route(
            question=payload.question,
            db_id=payload.db_id,
            linked_tables=payload.linked_tables,
            force_target=payload.force_target,
        )
        return result.to_dict()

    return app


app = create_app()