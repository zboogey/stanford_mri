from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import downgrader, field_translation, tumor_segmentation

app = FastAPI(
    title="Unified MRI Toolkit API",
    description=(
        "Three MRI tools behind one API: field-strength translation (3T/7T/11.7T), "
        "BraTS brain tumor segmentation (Swin UNETR), and a 7T/11.7T→3T downgrade "
        "simulator. Stateless — uploaded/derived volumes are cached in memory only "
        "for the duration of a session (see the `volume_id` fields) and are never "
        "persisted to a database."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(field_translation.router)
app.include_router(tumor_segmentation.router)
app.include_router(downgrader.router)


@app.get("/api/health", tags=["health"], summary="Liveness check")
def health():
    return {"status": "ok"}
