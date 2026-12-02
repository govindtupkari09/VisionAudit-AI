from fastapi import APIRouter, BackgroundTasks
from app.services.collector import collect_pcb_dataset

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])

collection_status = {
    "running": False,
    "result": None,
    "error": None
}


def run_collection():
    collection_status["running"] = True
    collection_status["error"] = None

    try:
        result = collect_pcb_dataset()
        collection_status["result"] = result

    except Exception as error:
        collection_status["error"] = str(error)

    finally:
        collection_status["running"] = False


@router.post("/collect")
def start_collection(background_tasks: BackgroundTasks):

    if collection_status["running"]:
        return {
            "message": "Collection is already running"
        }

    collection_status["result"] = None
    collection_status["error"] = None

    background_tasks.add_task(run_collection)

    return {
        "message": "PCB image collection started",
        "status": "running"
    }


@router.get("/status")
def get_collection_status():
    return collection_status