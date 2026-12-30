from fastapi import APIRouter

from app.api.v1 import backup, datasets, experiments, predictions, registry

api_router = APIRouter()
api_router.include_router(datasets.router)
api_router.include_router(experiments.router)
api_router.include_router(predictions.router)
api_router.include_router(registry.router)
api_router.include_router(backup.router)
