"""NibblitSeg v1 inference wrapper — loads weights from the Hugging Face Hub (or a local folder) and segments sprites."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import PixelSegNet
from .text_encoder import SigLIPPartEncoder

DEFAULT_REPO = "Angais/NibblitSeg-v1"
ImageLike = Union[np.ndarray, Image.Image, str, Path]


def load_rgba(image: ImageLike) -> np.ndarray:
    """Return an (H, W, 4) uint8 array from a path, PIL image, or RGB/RGBA array."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGBA"), dtype=np.uint8)
    rgba = np.asarray(image, dtype=np.uint8)
    if rgba.ndim == 3 and rgba.shape[2] == 3:
        rgba = np.concatenate([rgba, np.full((*rgba.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    return rgba


class NibblitSeg:
    """Text-prompted part segmenter for pixel-art sprites (SigLIP text tower + PixelSegNet)."""

    def __init__(self, model: PixelSegNet, encoder: SigLIPPartEncoder, device: torch.device):
        self.model = model.eval()
        self.encoder = encoder
        self.device = device
        self._text_cache: Dict[str, torch.Tensor] = {}

    @classmethod
    def from_pretrained(cls, repo_or_path: str = DEFAULT_REPO, device: Optional[str] = None) -> "NibblitSeg":
        """Load from a Hub repo id (default ``Angais/NibblitSeg-v1``) or a local folder with
        ``config.json`` + ``model.safetensors``. ``device`` defaults to CUDA when available."""
        from safetensors.torch import load_file

        local = Path(repo_or_path)
        if local.is_dir():
            cfg_path, w_path = local / "config.json", local / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(repo_or_path, "config.json")
            w_path = hf_hub_download(repo_or_path, "model.safetensors")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = PixelSegNet(**cfg["arch"])
        model.load_state_dict({k: v.float() for k, v in load_file(str(w_path)).items()})
        model = model.to(dev).eval()
        enc = SigLIPPartEncoder(
            model_name=cfg["siglip_model"],
            device=str(dev),
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        )
        return cls(model, enc, dev)

    def _encode_cached(self, texts: List[str]) -> torch.Tensor:
        keys = [t.strip().lower() for t in texts]
        missing = [k for k in set(keys) if k not in self._text_cache]
        if missing:
            embs = self.encoder.encode(missing, batch_size=256)
            for k, e in zip(missing, embs):
                self._text_cache[k] = e.to(self.device)
        return torch.stack([self._text_cache[k] for k in keys], dim=0)

    @torch.inference_mode()
    def segment(
        self,
        image: ImageLike,
        parts: List[str],
        subject: Optional[str] = None,
        force_assign_foreground: bool = False,
        alpha_threshold: int = 128,
    ) -> dict:
        """Segment a pixel-art sprite into open-vocabulary part masks.

        Args:
            image: path, PIL image, or (H, W, 3|4) uint8 array. Trained on 32x32 sprites.
            parts: part names, e.g. ["blade", "guard", "grip"] or just ["eye"].
            subject: optional hint such as "sword". Not required.
            force_assign_foreground: if True, every opaque pixel goes to one of ``parts``
                (use when you list all the parts). If False, unqueried parts and background
                go to class 0 ("other"), and absent parts come back empty.
        Returns:
            dict with ``part_map`` (H, W) int32 (0 = other, 1..K = index into parts),
            ``probs`` (K+1, H, W), ``masks`` {part: bool mask}, ``pixel_counts`` {part: int}.
        """
        rgba = load_rgba(image)
        rgba_t = torch.from_numpy(np.transpose(rgba.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(self.device)
        part_embs = self._encode_cached(parts).unsqueeze(0)
        part_mask = torch.ones((1, len(parts)), dtype=torch.bool, device=self.device)
        subj_emb = self._encode_cached([subject]) if (subject and subject.strip()) else None

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.model(rgba_t, part_embs, part_mask=part_mask, subject_emb=subj_emb)[0].float()

        probs = F.softmax(logits, dim=0).cpu().numpy()
        opaque = rgba[..., 3] >= alpha_threshold
        if force_assign_foreground:
            logits_fg = logits.clone()
            logits_fg[0] = -1e4
            pred = logits_fg.argmax(dim=0).cpu().numpy().astype(np.int32)
            pred[~opaque] = 0
        else:
            pred = logits.argmax(dim=0).cpu().numpy().astype(np.int32)
            if not opaque.all():  # keep transparent pixels as "other" unless the sprite is fully opaque
                pred[~opaque] = 0

        masks = {p: (pred == i + 1) for i, p in enumerate(parts)}
        return {
            "part_map": pred,
            "probs": probs,
            "masks": masks,
            "pixel_counts": {p: int(m.sum()) for p, m in masks.items()},
        }


PALETTE = [(255, 106, 90), (76, 200, 240), (255, 200, 86), (122, 224, 172), (176, 148, 255), (255, 145, 190),
           (190, 230, 90), (60, 200, 190), (255, 150, 60), (130, 160, 255), (240, 120, 140), (220, 200, 160)]


def colorize(image: ImageLike, part_map: np.ndarray, scale: int = 8) -> Image.Image:
    """Shade-preserving colour overlay of a part map, upscaled with nearest-neighbour."""
    rgba = load_rgba(image).astype(np.float32)
    lum = (rgba[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
    out = rgba.copy()
    for k in range(1, int(part_map.max()) + 1):
        m = part_map == k
        out[m, :3] = np.array(PALETTE[(k - 1) % len(PALETTE)], np.float32) * (0.5 + 0.62 * lum[m, None])
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)
