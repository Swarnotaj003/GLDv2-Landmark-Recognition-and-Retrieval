import csv
import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import Settings
from .model import EMBEDDING_DIMENSION, OurDELGVariant, state_dict_from_checkpoint


logger = logging.getLogger(__name__)
MODEL_NAME = "our_delg_variant"
MODEL_DISPLAY_NAME = "Our DELG variant"
CACHE_VERSION = "1"
MAX_TOP_K = 10

ImageFile.LOAD_TRUNCATED_IMAGES = True

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
        ),
    ]
)


def rank_similarities(similarities: np.ndarray, top_k: int) -> np.ndarray:
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= MAX_TOP_K
    ):
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    if similarities.ndim != 1:
        raise ValueError("Similarities must be a one-dimensional array.")
    return np.argsort(-similarities, kind="stable")[:top_k]


def single_query_retrieval_metrics(
    gallery_labels: np.ndarray,
    ranked_indices: np.ndarray,
    true_label: int,
) -> dict[str, float | int]:
    relevant_total = int(np.count_nonzero(gallery_labels == true_label))
    relevant = gallery_labels[ranked_indices] == true_label
    retrieved_count = len(ranked_indices)
    relevant_retrieved = int(np.count_nonzero(relevant))
    precision_curve = np.cumsum(relevant) / np.arange(1, retrieved_count + 1)
    denominator = min(relevant_total, retrieved_count)
    average_precision = (
        float(np.sum(precision_curve[relevant]) / denominator)
        if denominator
        else 0.0
    )
    return {
        "precision_at_k": relevant_retrieved / retrieved_count,
        "recall_at_k": relevant_retrieved / relevant_total if relevant_total else 0.0,
        "average_precision_at_k": average_precision,
        "relevant_gallery_images": relevant_total,
    }


class ImageSearchEngine:
    def __init__(
        self,
        model: OurDELGVariant,
        device: torch.device,
        settings: Settings,
        class_names: list[str],
        gallery_paths: list[Path],
        gallery_labels: np.ndarray,
        gallery_embeddings: np.ndarray,
        label_names: dict[str, str],
        test_paths: list[Path],
        test_labels: np.ndarray,
    ) -> None:
        self.model = model
        self.device = device
        self.settings = settings
        self.class_names = class_names
        self.gallery_paths = gallery_paths
        self.gallery_labels = gallery_labels
        self.gallery_embeddings = gallery_embeddings
        self.label_names = label_names
        self.test_paths = test_paths
        self.test_labels = test_labels
        self.parameter_count = sum(parameter.numel() for parameter in model.parameters())

    @classmethod
    def from_settings(cls, settings: Settings) -> "ImageSearchEngine":
        train_root = settings.dataset_root / "train"
        test_root = settings.dataset_root / "test"
        if not train_root.is_dir():
            raise FileNotFoundError(f"Training gallery folder not found: {train_root}")
        if not test_root.is_dir():
            raise FileNotFoundError(f"Test query folder not found: {test_root}")
        if not settings.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {settings.checkpoint_path}"
            )

        dataset = datasets.ImageFolder(str(train_root), EVAL_TRANSFORM)
        if not dataset.samples:
            raise ValueError(f"No gallery images found in {train_root}.")
        test_dataset = datasets.ImageFolder(str(test_root), EVAL_TRANSFORM)
        if not test_dataset.samples:
            raise ValueError(f"No test images found in {test_root}.")
        if test_dataset.class_to_idx != dataset.class_to_idx:
            raise ValueError("Test split classes do not match the gallery classes.")
        device = cls._resolve_device(settings.device)
        model = OurDELGVariant(len(dataset.classes))
        checkpoint = torch.load(
            settings.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        saved_mapping = (
            checkpoint.get("class_to_idx")
            if isinstance(checkpoint, dict)
            else None
        )
        if saved_mapping is not None and saved_mapping != dataset.class_to_idx:
            raise ValueError("Checkpoint class mapping does not match the gallery.")
        model.load_state_dict(state_dict_from_checkpoint(checkpoint), strict=True)
        model.to(device)
        model.eval()

        paths = [Path(path) for path, _ in dataset.samples]
        labels = np.asarray([label for _, label in dataset.samples], dtype=np.int64)
        fingerprint = cls._gallery_fingerprint(
            settings.checkpoint_path,
            settings.dataset_root,
            dataset.samples,
        )
        embeddings = cls._load_cached_embeddings(
            settings.index_cache_path,
            fingerprint,
            len(paths),
        )
        if embeddings is None:
            embeddings = cls._compute_gallery_embeddings(
                model,
                device,
                dataset,
                settings.batch_size,
                settings.num_workers,
            )
            cls._save_cached_embeddings(
                settings.index_cache_path,
                fingerprint,
                embeddings,
            )

        return cls(
            model=model,
            device=device,
            settings=settings,
            class_names=dataset.classes,
            gallery_paths=paths,
            gallery_labels=labels,
            gallery_embeddings=embeddings,
            label_names=cls._load_label_names(settings.dataset_root),
            test_paths=[Path(path) for path, _ in test_dataset.samples],
            test_labels=np.asarray(
                [label for _, label in test_dataset.samples],
                dtype=np.int64,
            ),
        )

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device(requested)

    @staticmethod
    def _compute_gallery_embeddings(
        model: OurDELGVariant,
        device: torch.device,
        dataset: datasets.ImageFolder,
        batch_size: int,
        num_workers: int,
    ) -> np.ndarray:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        features: list[torch.Tensor] = []
        with torch.inference_mode():
            for images, _ in loader:
                images = images.to(
                    device,
                    non_blocking=device.type == "cuda",
                )
                output = model(images)
                features.append(output["global_embedding"].cpu())
        if not features:
            raise ValueError("The gallery did not produce any image embeddings.")
        return torch.cat(features).numpy().astype(np.float32, copy=False)

    @staticmethod
    def _gallery_fingerprint(
        checkpoint_path: Path,
        dataset_root: Path,
        samples: list[tuple[str, int]],
    ) -> str:
        digest = hashlib.sha256()
        checkpoint_stat = checkpoint_path.stat()
        digest.update(
            f"{CACHE_VERSION}:{checkpoint_stat.st_size}:"
            f"{checkpoint_stat.st_mtime_ns}\n".encode("utf-8")
        )
        for path, label in samples:
            image_path = Path(path)
            stat = image_path.stat()
            digest.update(
                f"{image_path.relative_to(dataset_root)}:{label}:"
                f"{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8")
            )
        return digest.hexdigest()

    @staticmethod
    def _load_cached_embeddings(
        cache_path: Path,
        fingerprint: str,
        expected_count: int,
    ) -> np.ndarray | None:
        if not cache_path.is_file():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                cached_fingerprint = str(cache["fingerprint"].item())
                embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable gallery index cache %s: %s", cache_path, exc)
            return None

        expected_shape = (expected_count, EMBEDDING_DIMENSION)
        if (
            cached_fingerprint != fingerprint
            or embeddings.shape != expected_shape
            or not np.isfinite(embeddings).all()
        ):
            logger.info("Gallery index cache is stale or invalid; rebuilding it.")
            return None
        return embeddings

    @staticmethod
    def _save_cached_embeddings(
        cache_path: Path,
        fingerprint: str,
        embeddings: np.ndarray,
    ) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=cache_path.parent,
                prefix=f"{cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                np.savez(
                    temporary_file,
                    fingerprint=np.asarray(fingerprint),
                    embeddings=embeddings,
                )
            os.replace(temporary_path, cache_path)
        except OSError as exc:
            logger.warning("Could not save gallery index cache %s: %s", cache_path, exc)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    @staticmethod
    def _load_label_names(dataset_root: Path) -> dict[str, str]:
        summary_path = dataset_root / "dataset_split_summary.csv"
        if not summary_path.is_file():
            return {}
        with summary_path.open("r", encoding="utf-8", newline="") as summary_file:
            return {
                row["landmark_id"]: row["label_name"]
                for row in csv.DictReader(summary_file)
                if row.get("landmark_id") and row.get("label_name")
            }

    @property
    def gallery_size(self) -> int:
        return len(self.gallery_paths)

    @property
    def class_count(self) -> int:
        return len(self.class_names)

    @property
    def test_image_count(self) -> int:
        return len(self.test_paths)

    @property
    def embedding_dimension(self) -> int:
        return EMBEDDING_DIMENSION

    @property
    def model_name(self) -> str:
        return MODEL_DISPLAY_NAME

    @property
    def device_name(self) -> str:
        return str(self.device)

    def image_path(self, image_id: int) -> Path:
        if image_id < 0 or image_id >= self.gallery_size:
            raise IndexError("Gallery image ID is out of range.")
        return self.gallery_paths[image_id]

    def test_image_path(self, image_id: int) -> Path:
        if image_id < 0 or image_id >= self.test_image_count:
            raise IndexError("Test image ID is out of range.")
        return self.test_paths[image_id]

    def test_image_info(self, image_id: int) -> dict[str, Any]:
        self.test_image_path(image_id)
        landmark_id = self.class_names[int(self.test_labels[image_id])]
        return {
            "image_id": image_id,
            "landmark_id": landmark_id,
            "landmark_name": self.label_names.get(landmark_id, landmark_id),
            "image_url": f"/api/v1/test-images/{image_id}/image",
        }

    def search(self, test_image_id: int, top_k: int) -> dict[str, Any]:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or not 1 <= top_k <= MAX_TOP_K
        ):
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
        image_path = self.test_image_path(test_image_id)
        with Image.open(image_path) as image:
            tensor = EVAL_TRANSFORM(image.convert("RGB"))
        true_label_index = int(self.test_labels[test_image_id])
        with torch.inference_mode():
            output = self.model(tensor.unsqueeze(0).to(self.device))
        query_embedding = output["global_embedding"][0].cpu().numpy()
        similarities = self.gallery_embeddings @ query_embedding
        result_indices = rank_similarities(similarities, top_k)
        logits = output["global_logits"][0].cpu()
        recognition_indices = logits.topk(min(top_k, self.class_count)).indices.tolist()

        true_label = self.class_names[true_label_index]
        true_label_name = self.label_names.get(true_label, true_label)
        predictions = [
            {
                "landmark_id": self.class_names[index],
                "landmark_name": self.label_names.get(
                    self.class_names[index],
                    self.class_names[index],
                ),
                "score": float(logits[index]),
            }
            for index in recognition_indices
        ]
        recognition = {
            "predictions": predictions,
            "top_1_accuracy": float(recognition_indices[0] == true_label_index),
            "top_k_accuracy": float(true_label_index in recognition_indices),
        }

        results: list[dict[str, Any]] = []
        for result_index in result_indices:
            image_id = int(result_index)
            landmark_id = self.class_names[int(self.gallery_labels[image_id])]
            results.append(
                {
                    "image_id": image_id,
                    "landmark_id": landmark_id,
                    "landmark_name": self.label_names.get(landmark_id, landmark_id),
                    "similarity": float(similarities[image_id]),
                    "relevant": int(self.gallery_labels[image_id]) == true_label_index,
                    "image_url": f"/api/v1/gallery/{image_id}/image",
                }
            )
        retrieval = single_query_retrieval_metrics(
            self.gallery_labels,
            result_indices,
            true_label_index,
        )
        return {
            "true_label": {
                "landmark_id": true_label,
                "landmark_name": true_label_name,
            },
            "recognition": recognition,
            "retrieval": retrieval,
            "results": results,
        }
