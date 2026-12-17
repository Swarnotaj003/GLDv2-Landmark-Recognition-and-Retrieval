import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from webapp.backend.config import Settings
from webapp.backend.inference import (
    MAX_TOP_K,
    rank_similarities,
    single_query_retrieval_metrics,
)
from webapp.backend.main import create_app
from webapp.backend.model import OurDELGVariant


def png_bytes() -> bytes:
    image = Image.new("RGB", (16, 12), color=(40, 80, 120))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class StubEngine:
    model_name = "Test model"
    device_name = "cpu"
    gallery_size = 2
    test_image_count = 2
    class_count = 1
    embedding_dimension = 128
    parameter_count = 42

    def __init__(self, image_path: Path) -> None:
        self._image_path = image_path

    def image_path(self, image_id: int) -> Path:
        if image_id not in (0, 1):
            raise IndexError
        return self._image_path

    def test_image_path(self, image_id: int) -> Path:
        if image_id not in (0, 1):
            raise IndexError
        return self._image_path

    def test_image_info(self, image_id: int) -> dict[str, object]:
        self.test_image_path(image_id)
        return {
            "image_id": image_id,
            "landmark_id": "677",
            "landmark_name": "Fort Sumter",
            "image_url": f"/api/v1/test-images/{image_id}/image",
        }

    def search(self, test_image_id: int, top_k: int) -> dict[str, object]:
        self.test_image_path(test_image_id)
        results = [
            {
                "image_id": 0,
                "landmark_id": "677",
                "landmark_name": "Fort Sumter",
                "similarity": 0.91,
                "relevant": True,
                "image_url": "/api/v1/gallery/0/image",
            },
            {
                "image_id": 1,
                "landmark_id": "999",
                "landmark_name": "Other landmark",
                "similarity": 0.82,
                "relevant": False,
                "image_url": "/api/v1/gallery/1/image",
            },
        ][:top_k]
        relevant_count = sum(result["relevant"] for result in results)
        return {
            "true_label": {
                "landmark_id": "677",
                "landmark_name": "Fort Sumter",
            },
            "recognition": {
                "predictions": [
                    {
                        "landmark_id": "677",
                        "landmark_name": "Fort Sumter",
                        "score": 12.0,
                    }
                ],
                "top_1_accuracy": 1.0,
                "top_k_accuracy": 1.0,
            },
            "retrieval": {
                "precision_at_k": relevant_count / len(results),
                "recall_at_k": 0.5,
                "average_precision_at_k": 1.0,
                "relevant_gallery_images": 2,
            },
            "results": results,
        }


class BackendTests(unittest.TestCase):
    def test_rank_similarities_restricts_top_k_to_one_through_ten(self) -> None:
        scores = np.arange(20, dtype=np.float32)
        self.assertEqual(rank_similarities(scores, 1).tolist(), [19])
        self.assertEqual(len(rank_similarities(scores, MAX_TOP_K)), MAX_TOP_K)
        with self.assertRaises(ValueError):
            rank_similarities(scores, MAX_TOP_K + 1)

    def test_single_query_retrieval_metrics_use_the_true_label(self) -> None:
        metrics = single_query_retrieval_metrics(
            np.asarray([3, 4, 3, 3, 4]),
            np.asarray([1, 0, 2]),
            true_label=3,
        )
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["average_precision_at_k"], 7 / 18)
        self.assertEqual(metrics["relevant_gallery_images"], 3)

    def test_model_forward_returns_normalized_global_descriptor(self) -> None:
        model = OurDELGVariant(classes=2).eval()
        with torch.inference_mode():
            output = model(torch.zeros((1, 3, 224, 224)))
        self.assertEqual(tuple(output["global_embedding"].shape), (1, 128))
        self.assertEqual(tuple(output["global_logits"].shape), (1, 2))
        self.assertAlmostEqual(
            output["global_embedding"].norm(dim=1).item(),
            1.0,
            places=5,
        )

    def test_api_lists_and_serves_test_images_and_searches_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "query.png"
            image_path.write_bytes(png_bytes())
            engine = StubEngine(image_path)
            settings = Settings(
                dataset_root=Path(temporary_directory),
                checkpoint_path=Path(temporary_directory) / "checkpoint.pth",
                index_cache_path=Path(temporary_directory) / "index.npz",
                cors_origins=("http://localhost:3000",),
                device="cpu",
                batch_size=1,
                num_workers=0,
            )
            with TestClient(create_app(lambda: engine, settings)) as client:
                page = client.get("/")
                self.assertEqual(page.status_code, 200)
                self.assertIn("GLDv2 Landmark Recognition &amp; Retrieval", page.text)
                self.assertEqual(client.get("/app.js").status_code, 200)
                self.assertEqual(client.get("/styles.css").status_code, 200)
                self.assertIn("CLASSIFIER TOP-K", page.text)
                self.assertIn("RETRIEVAL PRECISION@K", page.text)
                self.assertIn("AI61201 Visual Computing with AI/ML", page.text)
                self.assertIn("TOP-1", page.text)
                self.assertIn("SWARNOTAJ", page.text.upper())

                info = client.get("/api/v1/info")
                self.assertEqual(info.status_code, 200)
                self.assertEqual(info.json()["training_images"], 2)
                self.assertEqual(info.json()["gallery_images"], 2)
                self.assertEqual(info.json()["test_images"], 2)

                listing = client.get("/api/v1/test-images")
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(listing.json()["total"], 2)
                self.assertEqual(listing.json()["images"][0]["image_id"], 0)

                selected_image = client.get("/api/v1/test-images/0/image")
                self.assertEqual(selected_image.status_code, 200)
                self.assertEqual(selected_image.content, png_bytes())

                search = client.post(
                    "/api/v1/search",
                    json={"test_image_id": 0, "top_k": 1},
                )
                self.assertEqual(search.status_code, 200)
                response = search.json()
                self.assertEqual(response["test_image"]["image_id"], 0)
                self.assertEqual(response["true_label"]["landmark_id"], "677")
                self.assertEqual(response["recognition"]["top_1_accuracy"], 1.0)
                self.assertEqual(response["retrieval"]["precision_at_k"], 1.0)
                self.assertEqual(len(response["results"]), 1)
                self.assertTrue(response["results"][0]["relevant"])

                top_two_search = client.post(
                    "/api/v1/search",
                    json={"test_image_id": 0, "top_k": 2},
                )
                top_two_response = top_two_search.json()
                self.assertEqual(
                    [item["relevant"] for item in top_two_response["results"]],
                    [True, False],
                )
                self.assertEqual(
                    top_two_response["retrieval"]["precision_at_k"],
                    0.5,
                )

                self.assertEqual(
                    client.post(
                        "/api/v1/search",
                        json={"test_image_id": 2, "top_k": 1},
                    ).status_code,
                    404,
                )
                self.assertEqual(
                    client.post(
                        "/api/v1/search",
                        json={"test_image_id": 0, "top_k": 11},
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.get("/api/v1/test-images/2/image").status_code,
                    404,
                )


if __name__ == "__main__":
    unittest.main()
