"""Frozen SigLIP text tower that turns part names into 768-d embeddings for NibblitSeg."""
from typing import List

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, SiglipTextModel


DEFAULT_SIGLIP_MODEL = "google/siglip-base-patch16-224"


class SigLIPPartEncoder:
    """Lightweight (~110M params) SigLIP text-only encoder for open-vocab part names."""

    def __init__(self, model_name: str = DEFAULT_SIGLIP_MODEL, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.model_name = model_name
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.text_model = SiglipTextModel.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device)
        self.text_model.eval()
        for p in self.text_model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.text_model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: List[str], batch_size: int = 1024, max_length: int = 24) -> torch.Tensor:
        """Encode list of strings into L2-normalized float32 embeddings (N, 768) on CPU."""
        if not texts:
            return torch.empty((0, self.dim), dtype=torch.float32)
        out_chunks = []
        for i in range(0, len(texts), batch_size):
            batch = [t.strip().lower() for t in texts[i : i + batch_size]]
            toks = self.tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
                res = self.text_model(**toks)
                emb = F.normalize(res.pooler_output.float(), dim=-1, eps=1e-6)
            out_chunks.append(emb.cpu())
        return torch.cat(out_chunks, dim=0)
