from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .inference import (
    MAX_TOP_K,
    ImageSearchEngine,
)


class SearchEngine(Protocol):
    model_name: str
    device_name: str
    gallery_size: int
    test_image_count: int
    class_count: int
    embedding_dimension: int
    parameter_count: int

    def image_path(self, image_id: int) -> Path: ...

    def test_image_path(self, image_id: int) -> Path: ...

    def test_image_info(self, image_id: int) -> dict[str, Any]: ...

    def search(self, test_image_id: int, top_k: int) -> dict[str, Any]: ...


class SearchResult(BaseModel):
    image_id: int
    landmark_id: str
    landmark_name: str
    similarity: float
    relevant: bool
    image_url: str


class LandmarkLabel(BaseModel):
    landmark_id: str
    landmark_name: str


class RecognitionPrediction(BaseModel):
    landmark_id: str
    landmark_name: str
    score: float


class RecognitionEvaluation(BaseModel):
    predictions: list[RecognitionPrediction]
    top_1_accuracy: float
    top_k_accuracy: float


class RetrievalEvaluation(BaseModel):
    precision_at_k: float
    recall_at_k: float
    average_precision_at_k: float
    relevant_gallery_images: int


class TestImage(BaseModel):
    image_id: int
    landmark_id: str
    landmark_name: str
    image_url: str


class SearchResponse(BaseModel):
    model: str
    top_k: int
    test_image: TestImage
    true_label: LandmarkLabel
    recognition: RecognitionEvaluation
    retrieval: RetrievalEvaluation
    results: list[SearchResult]


class HealthResponse(BaseModel):
    status: str
    model: str
    gallery_images: int


class ModelInfoResponse(BaseModel):
    model: str
    device: str
    training_images: int
    gallery_images: int
    test_images: int
    landmark_classes: int
    embedding_dimension: int
    parameter_count: int


class TestImagesResponse(BaseModel):
    total: int
    images: list[TestImage]


class SearchRequest(BaseModel):
    test_image_id: int = Field(ge=0)
    top_k: int = Field(default=10, ge=1, le=MAX_TOP_K)


def create_app(
    engine_loader: Callable[[], SearchEngine] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    app_settings = settings or Settings.from_env()
    load_engine = engine_loader or (
        lambda: ImageSearchEngine.from_settings(app_settings)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = load_engine()
        yield
        app.state.engine = None

    app = FastAPI(
        title="Landmark Recognition and Retrieval API",
        description="Find visually similar landmark images using the DELG-variant model.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def get_engine(request: Request) -> SearchEngine:
        engine = getattr(request.app.state, "engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="The model is not ready.")
        return engine

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(request: Request) -> HealthResponse:
        engine = get_engine(request)
        return HealthResponse(
            status="ok",
            model=engine.model_name,
            gallery_images=engine.gallery_size,
        )

    @app.get("/api/v1/info", response_model=ModelInfoResponse, tags=["model"])
    def model_info(request: Request) -> ModelInfoResponse:
        engine = get_engine(request)
        return ModelInfoResponse(
            model=engine.model_name,
            device=engine.device_name,
            training_images=engine.gallery_size,
            gallery_images=engine.gallery_size,
            test_images=engine.test_image_count,
            landmark_classes=engine.class_count,
            embedding_dimension=engine.embedding_dimension,
            parameter_count=engine.parameter_count,
        )

    @app.get(
        "/api/v1/test-images",
        response_model=TestImagesResponse,
        tags=["test dataset"],
    )
    def test_images(request: Request) -> TestImagesResponse:
        engine = get_engine(request)
        images = [
            engine.test_image_info(image_id)
            for image_id in range(engine.test_image_count)
        ]
        return TestImagesResponse(total=len(images), images=images)

    @app.get(
        "/api/v1/test-images/{image_id}/image",
        tags=["test dataset"],
        responses={404: {"description": "Test image not found"}},
    )
    def test_image(image_id: int, request: Request) -> FileResponse:
        engine = get_engine(request)
        try:
            image_path = engine.test_image_path(image_id)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail="Test image not found.") from exc
        return FileResponse(image_path)

    @app.post(
        "/api/v1/search",
        response_model=SearchResponse,
        tags=["retrieval"],
        description=(
            "Search using a test_image_id from GET /api/v1/test-images. "
            "Recognition and retrieval metrics are computed for this image only."
        ),
    )
    async def search(
        request: Request,
        search_request: SearchRequest,
    ) -> SearchResponse:
        engine = get_engine(request)
        try:
            test_image = engine.test_image_info(search_request.test_image_id)
            outcome = engine.search(search_request.test_image_id, search_request.top_k)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail="Test image not found.") from exc
        return SearchResponse(
            model=engine.model_name,
            top_k=search_request.top_k,
            test_image=test_image,
            **outcome,
        )

    @app.get(
        "/api/v1/gallery/{image_id}/image",
        tags=["retrieval"],
        responses={404: {"description": "Gallery image not found"}},
    )
    def gallery_image(image_id: int, request: Request) -> FileResponse:
        engine = get_engine(request)
        try:
            image_path = engine.image_path(image_id)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail="Gallery image not found.") from exc
        return FileResponse(image_path)

    frontend_directory = Path(__file__).resolve().parents[1] / "frontend"
    app.mount(
        "/",
        StaticFiles(directory=frontend_directory, html=True),
        name="frontend",
    )

    return app


app = create_app()
