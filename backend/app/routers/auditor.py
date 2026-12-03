from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/auditor", tags=["AI Auditor"])


class AuditorRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


@router.post("/ask")
def ask_ai_auditor(request: AuditorRequest):
    try:
        from llm_auditor import ask_auditor

        answer = ask_auditor(request.question)

        return {
            "status": "success",
            "question": request.question,
            "answer": answer
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"AI Auditor failed: {str(error)}"
        )


@router.get("/dataset-report")
def get_dataset_report():
    try:
        from llm_auditor import analyze_dataset

        return analyze_dataset()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@router.get("/training-report")
def get_training_report():
    try:
        from llm_auditor import analyze_training

        return analyze_training()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )