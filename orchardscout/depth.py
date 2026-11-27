"""Monocular metric depth from a single RGB frame.

Default model: Depth Anything V2, metric outdoor head, Small backbone (~25 M parameters).
It predicts depth in metres directly, but its scale is wrong for a low drone camera, so
the agent rescales it with :mod:`orchardscout.scale`. Any Hugging Face model with
``AutoModelForDepthEstimation`` can be swapped in via ``model_id``.

Speed on a GTX 1650 (4 GB), 640x480 frames, fp32: 136 ms at input 518, 71 ms at 392,
33 ms at 266. fp16 is 3-4x *slower* on that card (no tensor cores); on the RTX 2060 SUPER
(tensor cores) fp16 halves the time and is the default in the run scripts.

Other models (:func:`make_depth`): Depth Anything V2 metric outdoor Base / Large, and
Depth Anything 3 Metric Large (ICLR 2026; Apache 2.0; 0.35 B parameters; also predicts
sky), loaded through the ``depth_anything_3`` package without its export extras.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
MODELS = {
    "da2-small": DEFAULT_MODEL,
    "da2-base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "da2-large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    "da3-metric-large": "depth-anything/DA3METRIC-LARGE",
}
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MODEL_CACHE = "D:/Cache/models"  # local copies from tools/fetch_model.sh (resumable)


def local_model(repo: str) -> str:
    """A local copy of a Hugging Face repo if tools/fetch_model.sh made one, else the id."""
    import os
    from pathlib import Path

    d = Path(os.environ.get("MODEL_CACHE", MODEL_CACHE)) / repo.replace("/", "__")
    return str(d) if (d / "config.json").exists() else repo
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CachedDepth:
    """Per-frame disk cache around a depth function, for deterministic scripted flights.

    When the flight is steered with simulator ground truth, the same frames come back on
    every run, so expensive network depth can be computed once and reused while other
    parts of the pipeline are being compared. Stored as float16 .npy files.
    """

    def __init__(self, fn, cache_dir) -> None:
        from pathlib import Path

        self.fn = fn
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.i = 0

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        f = self.dir / f"{self.i:05d}.npy"
        self.i += 1
        if f.exists():
            return np.load(f).astype(np.float32)
        d = self.fn(rgb).astype(np.float16)
        np.save(f, d)
        return d.astype(np.float32)


class MonoDepth:
    """Wraps a metric monocular depth network: ``depth_m = MonoDepth()(rgb_uint8)``."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
        fp16: bool = False,
        input_size: int = 518,
    ) -> None:
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = fp16 and self.device.startswith("cuda")
        model = AutoModelForDepthEstimation.from_pretrained(local_model(model_id))
        self.model = (model.half() if self.half else model).to(self.device).eval()
        self.model_id = model_id
        self.input_size = input_size

    def _input_shape(self, h: int, w: int) -> tuple[int, int]:
        # Short side -> input_size, both sides multiples of 14 (the ViT patch size).
        s = self.input_size / min(h, w)
        return max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Predict planar depth in metres for an (H, W, 3) uint8 RGB image."""
        torch = self.torch
        h, w = rgb.shape[:2]
        nh, nw = self._input_shape(h, w)
        x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        t = t.half() if self.half else t
        with torch.inference_mode():
            pred = self.model(pixel_values=t).predicted_depth  # (1, nh, nw)
            pred = torch.nn.functional.interpolate(
                pred[:, None].float(), size=(h, w), mode="bilinear", align_corners=False
            )[0, 0]
        return pred.cpu().numpy()


class DA3Depth:
    """Depth Anything 3 (monocular metric model): ``depth_m = DA3Depth(K)(rgb_uint8)``.

    The network predicts depth for a canonical focal length of 300 px at its input
    resolution; with the camera's focal length the output is in metres. ``last_sky`` holds
    the network's sky probability for the last frame (None if not predicted).
    """

    def __init__(self, K: np.ndarray, repo: str = MODELS["da3-metric-large"],
                 name: str = "da3metric-large", device: str | None = None,
                 fp16: bool = True, input_size: int = 504) -> None:
        import torch
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = fp16 and self.device.startswith("cuda")
        net = create_object(load_config(MODEL_REGISTRY[name]))
        local = local_model(repo)
        weights = (f"{local}/model.safetensors" if local != repo
                   else hf_hub_download(repo, "model.safetensors"))
        state = load_file(weights)
        state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
        missing, unexpected = net.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"DA3 weights missing {len(missing)} tensors, e.g. {missing[:3]}")
        self.net = net.to(self.device).eval()
        self.K = np.asarray(K, float)
        self.input_size = input_size
        self.model_id = repo
        self.last_sky: np.ndarray | None = None

    def _input_shape(self, h: int, w: int) -> tuple[int, int]:
        s = self.input_size / max(h, w)  # long side -> input_size, multiples of 14
        return max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = rgb.shape[:2]
        nh, nw = self._input_shape(h, w)
        x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        t = torch.from_numpy(x.transpose(2, 0, 1))[None, None].to(self.device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                    enabled=self.half):
            out = self.net(t, None, None, [], False, False, "first")
        d = out["depth"].float().reshape(1, 1, nh, nw)
        focal = 0.5 * (self.K[0, 0] + self.K[1, 1]) * nw / w
        d = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear",
                                           align_corners=False)[0, 0] * focal / 300.0
        sky = out.get("sky") if hasattr(out, "get") else None
        if sky is not None:
            sky = torch.nn.functional.interpolate(sky.float().reshape(1, 1, nh, nw),
                                                  size=(h, w), mode="bilinear",
                                                  align_corners=False)[0, 0]
            self.last_sky = sky.cpu().numpy()
        return d.cpu().numpy()


def make_depth(name: str, K: np.ndarray, fp16: bool = True, input_size: int | None = None):
    """A depth function by short name (see ``MODELS``)."""
    if name not in MODELS:
        raise ValueError(f"unknown depth model {name!r}; choose from {sorted(MODELS)}")
    if name.startswith("da3"):
        return DA3Depth(K, MODELS[name], fp16=fp16, input_size=input_size or 504)
    return MonoDepth(MODELS[name], fp16=fp16, input_size=input_size or 518)
