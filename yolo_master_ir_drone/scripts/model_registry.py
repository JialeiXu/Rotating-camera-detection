"""Model registry: resolve pretrained weights and run dirs for quick backend switching."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY_PATH = _REPO_ROOT / "configs" / "models.yaml"
_CACHE: dict[str, Any] | None = None


def repo_root() -> Path:
    return _REPO_ROOT


def _load_registry() -> dict[str, Any]:
    global _CACHE
    if _CACHE is None:
        with _REGISTRY_PATH.open(encoding="utf-8") as handle:
            _CACHE = yaml.safe_load(handle)
    return _CACHE


def default_model_key() -> str:
    return _load_registry()["default_model"]


def list_models() -> list[str]:
    return list(_load_registry()["models"].keys())


def get_model_config(model_key: str | None = None) -> dict[str, Any]:
    key = model_key or default_model_key()
    models = _load_registry()["models"]
    if key not in models:
        raise ValueError(
            f"Unknown model '{key}'. Available: {', '.join(models.keys())}"
        )
    return {"key": key, **models[key]}


def resolve_pretrained(model_key: str | None = None) -> Path:
    cfg = get_model_config(model_key)
    path = _REPO_ROOT / cfg["pretrained"]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing pretrained weights for '{cfg['key']}': {path}\n"
            "Run: bash scripts/setup_env.sh"
        )
    return path


def resolve_run_name(model_key: str | None = None, name: str | None = None) -> str:
    if name:
        return name
    return get_model_config(model_key)["default_run_name"]


def resolve_run_dir(
    model_key: str | None = None,
    name: str | None = None,
    *,
    root: Path | None = None,
) -> Path:
    base = root or _REPO_ROOT
    run_name = resolve_run_name(model_key, name)
    return base / "runs" / run_name


def resolve_infer_test_dir(model_key: str | None = None, *, root: Path | None = None) -> Path:
    cfg = get_model_config(model_key)
    base = root or _REPO_ROOT
    return base / cfg["infer_test_dir"]


def resolve_best_weights(
    run_dir: Path,
    *,
    prefer_fixed: bool | None = None,
    model_key: str | None = None,
) -> Path:
    cfg = get_model_config(model_key)
    use_fixed = cfg["prefer_fixed_weights"] if prefer_fixed is None else prefer_fixed
    weights_dir = run_dir / "weights"
    if use_fixed:
        fixed = weights_dir / "best_fixed.pt"
        if fixed.exists():
            return fixed
    for name in ("best.pt", "last.pt"):
        candidate = weights_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No checkpoint found under: {weights_dir}")


def resolve_inference_weights(
    model_key: str | None = None,
    weights_override: str | Path | None = None,
    run_name: str | None = None,
) -> Path:
    if weights_override:
        path = Path(weights_override)
        if not path.is_absolute():
            path = (_REPO_ROOT / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Missing weights: {path}")
        return path
    run_dir = resolve_run_dir(model_key, run_name)
    return resolve_best_weights(run_dir, model_key=model_key)


def load_yolo(model_key: str | None = None, weights_override: str | Path | None = None):
    from ultralytics import YOLO

    if weights_override:
        path = Path(weights_override)
        if not path.is_absolute():
            path = (_REPO_ROOT / path).resolve()
    else:
        path = resolve_pretrained(model_key)
    if not path.exists():
        raise FileNotFoundError(f"Missing weights: {path}")
    return YOLO(str(path))


def add_model_argument(parser, *, default: str | None = None) -> None:
    import argparse

    parser.add_argument(
        "--model",
        type=str,
        default=default or default_model_key(),
        choices=list_models(),
        help="Model backend (see configs/models.yaml)",
    )
