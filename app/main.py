from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import landing, dashboard

app = FastAPI(
    title="FotosFollio Chat API",
    version="1.0.0",
    description="AI chatbot for FotosFollio photography platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(landing.router, prefix="/api")
app.include_router(dashboard.router, prefix="/api")


@app.get("/")
async def root():
    return {
        "service": "FotosFollio Chat API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}