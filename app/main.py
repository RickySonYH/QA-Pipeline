"""FastAPI 엔트리포인트"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as eval_router
from app.api.admin_routes import router as admin_router

app = FastAPI(
    title="QA Pipeline API",
    description="상담 QA 자동 채점 파이프라인 (NLP + LLM + 수동평가)",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(eval_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1/admin")


@app.get("/api/v1/health")
async def health_check():
    return {"status": "ok", "version": "0.1.0"}
