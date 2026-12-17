import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_path(name: str, default: Path) -> Path:
    value = Path(os.environ.get(name, str(default))).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def _read_positive_int(name: str, default: int, *, allow_zero: bool = False) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


@dataclass(frozen=True)
class Settings:
    dataset_root: Path
    checkpoint_path: Path
    index_cache_path: Path
    cors_origins: tuple[str, ...]
    device: str
    batch_size: int
    num_workers: int

    @classmethod
    def from_env(cls) -> "Settings":
        default_checkpoint = (
            PROJECT_ROOT
            / "transfer_learning_models"
            / "pytorch"
            / "our_delg_variant"
            / "trained_pretrained_transfer_learning"
            / "our_delg_variant_transfer_learned.pth"
        )
        device = os.environ.get("LANDMARK_DEVICE", "auto").lower()
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("LANDMARK_DEVICE must be one of: auto, cpu, cuda.")

        return cls(
            dataset_root=_read_path(
                "LANDMARK_DATASET_ROOT",
                PROJECT_ROOT / "GLDv2_subset_224x224",
            ),
            checkpoint_path=_read_path(
                "LANDMARK_CHECKPOINT_PATH",
                default_checkpoint,
            ),
            index_cache_path=_read_path(
                "LANDMARK_INDEX_CACHE_PATH",
                PROJECT_ROOT / ".cache" / "landmark-backend" / "gallery.npz",
            ),
            cors_origins=tuple(
                origin.strip()
                for origin in os.environ.get(
                    "LANDMARK_CORS_ORIGINS",
                    "http://localhost:3000,http://127.0.0.1:3000,"
                    "http://localhost:5173,http://127.0.0.1:5173",
                ).split(",")
                if origin.strip()
            ),
            device=device,
            batch_size=_read_positive_int("LANDMARK_BATCH_SIZE", 16),
            num_workers=_read_positive_int(
                "LANDMARK_NUM_WORKERS",
                0,
                allow_zero=True,
            ),
        )
