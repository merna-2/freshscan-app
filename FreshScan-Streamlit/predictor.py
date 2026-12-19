"""
FreshScan - inference engine.

Loads the trained multi-output CNN and returns the fruit type and the freshness stage.

Two interchangeable back-ends, picked automatically:
  1. TFLite  (server/model/best_model.tflite)  - light, no TensorFlow needed (ai-edge-litert).
  2. Keras   (server/model/best_model.keras)   - needs TensorFlow.
Both files come from the same trained network; on the 24 sample images the probabilities
differ by less than 1e-6.

Preprocessing is identical to training: RGB -> 160x160 (bilinear) -> float32 / 255.
(The only addition is EXIF auto-rotation, so phone photos are not fed in sideways.)
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("freshscan.predictor")

SERVER_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("FRESHSCAN_MODEL_DIR", SERVER_DIR / "model"))
LABELS = json.loads((SERVER_DIR / "labels.json").read_text(encoding="utf-8"))
FRUIT_CLASSES: list[str] = LABELS["fruit_classes"]
FRESHNESS_CLASSES: list[str] = LABELS["freshness_classes"]
IMG_SIZE: int = int(LABELS["input_size"])


class PredictorError(Exception):
    """Base class."""


class InvalidImageError(PredictorError):
    """The bytes are not a readable image."""


class ModelUnavailableError(PredictorError):
    """No usable model file / runtime."""


class PredictionError(PredictorError):
    """Inference failed."""


def preprocess(data: bytes) -> np.ndarray:
    """bytes -> float32 array (1, 160, 160, 3) in [0, 1]."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = np.asarray(im, dtype="float32") / 255.0
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Could not read the image: {exc}") from exc
    return arr[np.newaxis]


class _TFLiteBackend:
    name = "tflite"

    def __init__(self, path: Path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter  # type: ignore
            except ImportError:
                import tensorflow as tf  # last resort
                Interpreter = tf.lite.Interpreter
        self._it = Interpreter(model_path=str(path))
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]["index"]
        # TFLite renames outputs, so identify the heads by their size (8 fruits / 3 freshness stages).
        self._out = {}
        for d in self._it.get_output_details():
            self._out[int(d["shape"][-1])] = d["index"]
        if set(self._out) != {len(FRUIT_CLASSES), len(FRESHNESS_CLASSES)}:
            raise ModelUnavailableError(f"Unexpected TFLite output sizes {sorted(self._out)}")

    def __call__(self, batch):
        self._it.set_tensor(self._in, batch)
        self._it.invoke()
        return (self._it.get_tensor(self._out[len(FRUIT_CLASSES)])[0],
                self._it.get_tensor(self._out[len(FRESHNESS_CLASSES)])[0])


class _KerasBackend:
    name = "keras"

    def __init__(self, path: Path):
        import tensorflow as tf
        self._m = tf.keras.models.load_model(path, compile=False)

    def __call__(self, batch):
        out = self._m(batch, training=False)
        if not isinstance(out, dict):
            out = dict(zip(self._m.output_names, out))
        return np.asarray(out["fruit"])[0], np.asarray(out["freshness"])[0]


_backend = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def is_loaded() -> bool:
    return _backend is not None


def backend_name() -> str | None:
    return _backend.name if _backend else None


def load() -> None:
    """Load the model once (idempotent). Raises ModelUnavailableError."""
    global _backend
    with _load_lock:
        if _backend is not None:
            return
        errors = []
        for cls, fname in ((_TFLiteBackend, "best_model.tflite"), (_KerasBackend, "best_model.keras")):
            path = MODEL_DIR / fname
            if not path.is_file() or path.stat().st_size < 1000:
                errors.append(f"{fname}: file not found")
                continue
            try:
                _backend = cls(path)
                logger.info("Model loaded: %s (%s)", path, _backend.name)
                return
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{fname}: {exc}")
                logger.warning("Could not load %s: %s", path, exc)
        raise ModelUnavailableError("No usable model. " + " | ".join(errors))


def predict(data: bytes) -> dict:
    load()
    batch = preprocess(data)
    try:
        with _run_lock:
            fruit_p, fresh_p = _backend(batch)
    except Exception as exc:  # noqa: BLE001
        raise PredictionError(f"Model inference failed: {exc}") from exc
    fruit_p = np.asarray(fruit_p, dtype="float64")
    fresh_p = np.asarray(fresh_p, dtype="float64")
    fi, si = int(fruit_p.argmax()), int(fresh_p.argmax())
    return {
        "fruit": FRUIT_CLASSES[fi],
        "fruit_confidence": float(fruit_p[fi]),
        "freshness": FRESHNESS_CLASSES[si],
        "freshness_confidence": float(fresh_p[si]),
        # extra detail for the UI (additive: the original 4 keys are unchanged)
        "fruit_probabilities": {n: float(p) for n, p in zip(FRUIT_CLASSES, fruit_p)},
        "freshness_probabilities": {n: float(p) for n, p in zip(FRESHNESS_CLASSES, fresh_p)},
    }
