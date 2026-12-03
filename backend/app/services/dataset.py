from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from app.services.collector import collect_images, CATEGORIES, TARGETS

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])

collection_status = {
    "running": False,
    "result": None,
    "error": None
}


class CollectionRequest(BaseModel):
    category: str
    target: int = Field(default=150, ge=1, le=500)


def run_collection(category: str, target: int):
    collection_status["running"] = True
    collection_status["error"] = None

    try:
        if category == "all":
            results = []

            for item, query in CATEGORIES.items():
                result = collect_images(
                    category=item,
                    search_query=query,
                    limit=TARGETS[item]
                )
                results.append(result)

            collection_status["result"] = {
                "results": results,
                "total_downloaded": sum(
                    item["downloaded"] for item in results
                ),
                "target": sum(TARGETS.values())
            }

        else:
            result = collect_images(
                category=category,
                search_query=CATEGORIES[category],
                limit=target
            )

            collection_status["result"] = result

    except Exception as error:
        collection_status["error"] = str(error)

    finally:
        collection_status["running"] = False


@router.post("/collect")
def start_collection(
    request: CollectionRequest,
    background_tasks: BackgroundTasks
):
    if collection_status["running"]:
        raise HTTPException(
            status_code=409,
            detail="Collection is already running"
        )

    category = request.category.lower()

    if category not in CATEGORIES and category != "all":
        raise HTTPException(
            status_code=400,
            detail="Invalid image category"
        )

    collection_status["result"] = None
    collection_status["error"] = None

    background_tasks.add_task(
        run_collection,
        category,
        request.target
    )

    return {
        "message": "Image collection started",
        "status": "running",
        "category": category,
        "target": request.target
    }


@router.get("/status")
def get_collection_status():
    return collection_status