from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import dataset, auditor

app = FastAPI(
    title="VisionAudit AI",
    description="AI-powered PCB Dataset Analysis and Auditing System",
    version="1.0.0"
)

# Frontend CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(dataset.router)
app.include_router(auditor.router)


@app.get("/")
def home():
    return {
        "project": "VisionAudit AI",
        "status": "Backend Running Successfully"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "message": "VisionAudit AI API is working"
    }