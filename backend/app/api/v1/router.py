from fastapi import APIRouter

from app.api.v1 import datasets, experiments

api_router = APIRouter()
api_router.include_router(datasets.router)
api_router.include_router(experiments.router)
