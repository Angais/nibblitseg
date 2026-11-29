"""NibblitSeg v1 network (PixelSegNet) — resolution-agnostic pixel-art part segmenter (20.05M params).

Architecture:
  - 18-channel pixel-art feature stem (RGBA + 4-neighbor |dRGB| + 4-neighbor |dA| + luma/chroma
    + global (x, y) + foreground-centroid-relative (x-cx, y-cy))
  - 3-scale Conv/ResNet U-Net backbone (H x W -> H/2 x W/2 -> H/4 x W/4)
  - 4x 2D-RoPE Transformer blocks at H/4 x W/4 bottleneck + optional subject FiLM conditioning
  - 3-layer Mask2Former-style Query Decoder (cross-attn to bottleneck + masked query self-attn + FFN)
  - Full-resolution dot-product mask head -> crisp 1-pixel-exact logits (B, K+1, H, W)
    where class 0 is always [OTHER / BACKGROUND] and 1..K are the queried open-vocab parts.
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pixel_art_features(rgba: torch.Tensor) -> torch.Tensor:
    """Extract 18 crisp pixel-art channels from RGBA tensor (B, 4, H, W) in [0, 1]."""
    B, _, H, W = rgba.shape
    device, dtype = rgba.device, rgba.dtype
    rgb = rgba[:, :3]
    alpha = rgba[:, 3:4]
    rgb_pm = rgb * alpha  # premultiplied RGB so transparent noise is zeroed

    # 4-neighbor RGB L1 diffs & alpha diffs (exact 1px boundary / outline signal!)
    rgb_pad = F.pad(rgb_pm, (1, 1, 1, 1), mode="replicate")
    a_pad = F.pad(alpha, (1, 1, 1, 1), mode="constant", value=0.0)

    d_up = (rgb_pm - rgb_pad[:, :, :-2, 1:-1]).abs().mean(dim=1, keepdim=True)
    d_dn = (rgb_pm - rgb_pad[:, :, 2:, 1:-1]).abs().mean(dim=1, keepdim=True)
    d_lt = (rgb_pm - rgb_pad[:, :, 1:-1, :-2]).abs().mean(dim=1, keepdim=True)
    d_rt = (rgb_pm - rgb_pad[:, :, 1:-1, 2:]).abs().mean(dim=1, keepdim=True)

    da_up = (alpha - a_pad[:, :, :-2, 1:-1]).abs()
    da_dn = (alpha - a_pad[:, :, 2:, 1:-1]).abs()
    da_lt = (alpha - a_pad[:, :, 1:-1, :-2]).abs()
    da_rt = (alpha - a_pad[:, :, 1:-1, 2:]).abs()

    # Luma & chroma (helps separate dark outlines, highlights, and saturated materials)
    luma = 0.299 * rgb_pm[:, 0:1] + 0.587 * rgb_pm[:, 1:2] + 0.114 * rgb_pm[:, 2:3]
    chroma = rgb_pm.max(dim=1, keepdim=True).values - rgb_pm.min(dim=1, keepdim=True).values

    # Normalized global coordinates [-1, 1] (resolution-agnostic!)
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype).view(1, 1, H, 1).expand(B, 1, H, W)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype).view(1, 1, 1, W).expand(B, 1, H, W)

    # Foreground-centroid-relative coordinates (makes left/right/top/bottom shift-invariant!)
    w_sum = alpha.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    cx = (xs * alpha).sum(dim=(2, 3), keepdim=True) / w_sum
    cy = (ys * alpha).sum(dim=(2, 3), keepdim=True) / w_sum
    rx = xs - cx
    ry = ys - cy

    return torch.cat(
        [
            rgb_pm * 2.0 - 1.0,  # 3
            alpha,               # 1
            d_up, d_dn, d_lt, d_rt,      # 4
            da_up, da_dn, da_lt, da_rt,  # 4
            luma, chroma,        # 2
            xs, ys, rx, ry,      # 4
        ],
        dim=1,
    )  # (B, 18, H, W)


def build_2d_rope_cos_sin(
    h: int, w: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 100.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 2D rotary embeddings (cos, sin) of shape (1, 1, h*w, head_dim) for arbitrary (h, w)."""
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    half = head_dim // 2  # half for y, half for x
    quarter = half // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, device=device, dtype=torch.float32) / quarter))

    # Normalized grid coordinates scaled to canonical 8x8 reference so 2D-RoPE transfers across sizes
    gy = torch.linspace(0.0, 7.0, h, device=device, dtype=torch.float32)
    gx = torch.linspace(0.0, 7.0, w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    yy = yy.reshape(-1)  # (h*w,)
    xx = xx.reshape(-1)  # (h*w,)

    ang_y = torch.outer(yy, inv_freq)  # (N, quarter)
    ang_x = torch.outer(xx, inv_freq)  # (N, quarter)
    angles = torch.cat([ang_y, ang_y, ang_x, ang_x], dim=-1)  # (N, head_dim)
    cos = angles.cos().to(dtype).view(1, 1, h * w, head_dim)
    sin = angles.sin().to(dtype).view(1, 1, h * w, head_dim)
    return cos, sin


def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D RoPE to x of shape (B, heads, N, head_dim)."""
    d = x.shape[-1]
    half = d // 2
    xy, xx = x[..., :half], x[..., half:]

    def _rot(v: torch.Tensor) -> torch.Tensor:
        q = v.shape[-1] // 2
        return torch.cat([-v[..., q:], v[..., :q]], dim=-1)

    x_rot = torch.cat([_rot(xy), _rot(xx)], dim=-1)
    return x * cos + x_rot * sin


class ResBlock(nn.Module):
    """Pixel-art friendly ResNet block with GroupNorm, SiLU, and channel SE gate."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(16, out_ch // 4), kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, out_ch // 4), out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        h = h * self.se(h)
        return self.skip(x) + h


class RoPETransformerBlock(nn.Module):
    """2D-RoPE Self-Attention + GELU FFN block for the spatial bottleneck."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_2d_rope(q, cos, sin)
        k = apply_2d_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, N, C))
        x = x + self.mlp(self.norm2(x))
        return x


class QueryDecoderLayer(nn.Module):
    """Mask2Former-style query refinement: Cross-Attn(queries -> image) -> Self-Attn(queries) -> FFN."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Cross-attention to visual tokens
        self.norm_q_ca = nn.LayerNorm(dim)
        self.norm_kv_ca = nn.LayerNorm(dim)
        self.q_ca = nn.Linear(dim, dim, bias=False)
        self.kv_ca = nn.Linear(dim, dim * 2, bias=False)
        self.proj_ca = nn.Linear(dim, dim)

        # Query-to-query self-attention (candidate parts partition the sprite cooperatively!)
        self.norm_sa = nn.LayerNorm(dim)
        self.qkv_sa = nn.Linear(dim, dim * 3, bias=False)
        self.proj_sa = nn.Linear(dim, dim)

        # FFN
        self.norm_ffn = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def forward(
        self,
        q: torch.Tensor,          # (B, Q, D)
        vis: torch.Tensor,        # (B, M, D)
        q_mask: Optional[torch.Tensor] = None,  # (B, Q) bool, True = valid query
    ) -> torch.Tensor:
        B, Q, D = q.shape
        M = vis.shape[1]

        # 1) Cross-Attention: queries attend to spatial visual tokens
        qq = self.q_ca(self.norm_q_ca(q)).view(B, Q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_ca(self.norm_kv_ca(vis)).view(B, M, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        ca = F.scaled_dot_product_attention(qq, k, v)
        q = q + self.proj_ca(ca.transpose(1, 2).reshape(B, Q, D))

        # 2) Query-to-Query Self-Attention (mask out padded query keys)
        qkv = self.qkv_sa(self.norm_sa(q)).view(B, Q, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qs, ks, vs = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if q_mask is not None:
            # Allow every query to attend only to valid keys; (B, 1, 1, Q) bool mask for SDPA
            attn_mask = q_mask.view(B, 1, 1, Q)
        sa = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=attn_mask)
        q = q + self.proj_sa(sa.transpose(1, 2).reshape(B, Q, D))

        # 3) FFN
        q = q + self.ffn(self.norm_ffn(q))
        return q


class PixelSegNet(nn.Module):
    """Standalone resolution-agnostic Pixel-Art Open-Vocabulary Segmenter."""

    def __init__(
        self,
        text_dim: int = 768,
        c0: int = 96,
        c1: int = 192,
        c2: int = 320,
        mask_dim: int = 128,
        num_heads: int = 8,
        num_bottleneck_layers: int = 4,
        num_query_layers: int = 3,
    ):
        super().__init__()
        self.text_dim = text_dim
        self.c0, self.c1, self.c2 = c0, c1, c2
        self.mask_dim = mask_dim

        # Full-res pixel-art encoder
        self.stem = nn.Conv2d(18, c0, kernel_size=3, padding=1, bias=False)
        self.enc0 = nn.Sequential(ResBlock(c0, c0), ResBlock(c0, c0), ResBlock(c0, c0))
        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = nn.Sequential(ResBlock(c1, c1), ResBlock(c1, c1), ResBlock(c1, c1))
        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(ResBlock(c2, c2), ResBlock(c2, c2))

        # Optional subject conditioning (FiLM scale & shift on bottleneck; zero when subject omitted)
        self.subj_proj = nn.Sequential(
            nn.Linear(text_dim, c2),
            nn.SiLU(),
            nn.Linear(c2, c2 * 2),
        )
        nn.init.zeros_(self.subj_proj[-1].weight)
        nn.init.zeros_(self.subj_proj[-1].bias)

        # Bottleneck 2D-RoPE global self-attention
        self.bottleneck_blocks = nn.ModuleList([
            RoPETransformerBlock(c2, num_heads=num_heads, mlp_ratio=3.0)
            for _ in range(num_bottleneck_layers)
        ])
        self.bottleneck_norm = nn.LayerNorm(c2)

        # Coordinate-aware visual token projection for query cross-attention (adds 2D coords into tokens)
        self.vis_coord_proj = nn.Conv2d(2, c2, kernel_size=1)
        self.vis_s1_proj = nn.Conv2d(c1 + 2, c2, kernel_size=1)

        # U-Net / FPN decoder (nearest upsample + 3x3 conv keeps crisp pixel-art edges!)
        self.up1_conv = nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False)
        self.dec1 = nn.Sequential(ResBlock(c1 * 2, c1), ResBlock(c1, c1))

        self.up0_conv = nn.Conv2d(c1, c0, kernel_size=3, padding=1, bias=False)
        self.dec0 = nn.Sequential(ResBlock(c0 * 2, mask_dim), ResBlock(mask_dim, mask_dim), ResBlock(mask_dim, mask_dim))

        self.pixel_head = nn.Sequential(
            nn.GroupNorm(8, mask_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(mask_dim, mask_dim, kernel_size=1),
        )

        # Text -> query projection + learned OTHER/BG query (slot 0)
        self.text_to_q = nn.Sequential(
            nn.Linear(text_dim, c2),
            nn.LayerNorm(c2),
            nn.GELU(),
            nn.Linear(c2, c2),
        )
        self.other_query = nn.Parameter(torch.randn(1, 1, c2) * 0.02)
        self.part_type_emb = nn.Parameter(torch.randn(1, 1, c2) * 0.02)

        self.query_layers = nn.ModuleList([
            QueryDecoderLayer(c2, num_heads=num_heads, mlp_ratio=3.0)
            for _ in range(num_query_layers)
        ])
        self.query_out_norm = nn.LayerNorm(c2)
        self.query_to_mask = nn.Sequential(
            nn.Linear(c2, mask_dim),
            nn.GELU(),
            nn.Linear(mask_dim, mask_dim),
        )
        self.query_bias = nn.Linear(c2, 1)
        # Skip direct text projection so fine-grained semantic distinctions stay razor sharp
        self.text_skip_mask = nn.Linear(text_dim, mask_dim, bias=False)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(
        self,
        rgba: torch.Tensor,                           # (B, 4, H, W) float in [0, 1]
        part_embs: torch.Tensor,                      # (B, K, 768) L2-normalized SigLIP text features
        part_mask: Optional[torch.Tensor] = None,     # (B, K) bool, True = valid queried part
        subject_emb: Optional[torch.Tensor] = None,   # (B, 768) optional L2-norm subject embedding (zeros if omitted)
    ) -> torch.Tensor:
        """Returns per-pixel logits of shape (B, K + 1, H, W) where index 0 = [OTHER / BACKGROUND]."""
        B, _, H0, W0 = rgba.shape
        # Pad transparently if H or W is not divisible by 4 (keeps resolution-agnostic guarantee!)
        pad_h = (4 - H0 % 4) % 4
        pad_w = (4 - W0 % 4) % 4
        if pad_h or pad_w:
            rgba = F.pad(rgba, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        _, _, H, W = rgba.shape

        feats_in = compute_pixel_art_features(rgba)
        s0 = self.enc0(self.stem(feats_in))        # (B, c0, H, W)
        s1 = self.enc1(self.down1(s0))             # (B, c1, H/2, W/2)
        s2 = self.enc2(self.down2(s1))             # (B, c2, H/4, W/4)

        if subject_emb is not None:
            has_subj = (subject_emb.abs().sum(dim=-1, keepdim=True) > 1e-6).to(s2.dtype)
            gamma_beta = self.subj_proj(subject_emb.to(s2.dtype)) * has_subj
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            s2 = s2 * (1.0 + gamma.view(B, -1, 1, 1)) + beta.view(B, -1, 1, 1)

        H2, W2 = s2.shape[2], s2.shape[3]
        cos, sin = build_2d_rope_cos_sin(H2, W2, self.c2 // self.bottleneck_blocks[0].num_heads, s2.device, s2.dtype)
        tok2 = s2.flatten(2).transpose(1, 2)  # (B, H2*W2, c2)
        for blk in self.bottleneck_blocks:
            tok2 = blk(tok2, cos, sin)
        tok2 = self.bottleneck_norm(tok2)
        b2 = tok2.transpose(1, 2).reshape(B, self.c2, H2, W2)

        # U-Net Decoder
        u1 = self.up1_conv(F.interpolate(b2, size=s1.shape[2:], mode="nearest"))
        d1 = self.dec1(torch.cat([u1, s1], dim=1))  # (B, c1, H/2, W/2)

        u0 = self.up0_conv(F.interpolate(d1, size=s0.shape[2:], mode="nearest"))
        d0 = self.dec0(torch.cat([u0, s0], dim=1))  # (B, mask_dim, H, W)

        pix = self.pixel_head(d0)  # (B, mask_dim, H, W)
        pix_norm = F.normalize(pix, dim=1, eps=1e-6)

        # Multi-scale coordinate-enriched visual tokens for Query Cross-Attention
        # Concatenate H/4 x W/4 global tokens (64 tokens @ 32x32) + H/2 x W/2 fine tokens (256 tokens @ 32x32)
        H1, W1 = d1.shape[2], d1.shape[3]
        y2 = torch.linspace(-1.0, 1.0, H2, device=s2.device, dtype=s2.dtype).view(1, 1, H2, 1).expand(B, 1, H2, W2)
        x2 = torch.linspace(-1.0, 1.0, W2, device=s2.device, dtype=s2.dtype).view(1, 1, 1, W2).expand(B, 1, H2, W2)
        vis2 = (b2 + self.vis_coord_proj(torch.cat([x2, y2], dim=1))).flatten(2).transpose(1, 2)

        y1 = torch.linspace(-1.0, 1.0, H1, device=d1.device, dtype=d1.dtype).view(1, 1, H1, 1).expand(B, 1, H1, W1)
        x1 = torch.linspace(-1.0, 1.0, W1, device=d1.device, dtype=d1.dtype).view(1, 1, 1, W1).expand(B, 1, H1, W1)
        vis1 = self.vis_s1_proj(torch.cat([d1, x1, y1], dim=1)).flatten(2).transpose(1, 2)
        vis_all = torch.cat([vis2, vis1], dim=1)  # (B, H2*W2 + H1*W1, c2)

        # Build queries: [OTHER_SLOT_0, part_1, ..., part_K]
        K = part_embs.shape[1]
        q_parts = self.text_to_q(part_embs.to(s2.dtype)) + self.part_type_emb
        q_other = self.other_query.expand(B, 1, -1)
        q = torch.cat([q_other, q_parts], dim=1)  # (B, K+1, c2)

        if part_mask is not None:
            q_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=part_mask.device), part_mask], dim=1)
        else:
            q_mask = None

        for layer in self.query_layers:
            q = layer(q, vis_all, q_mask=q_mask)
        q = self.query_out_norm(q)

        q_vec = self.query_to_mask(q)  # (B, K+1, mask_dim)
        # Direct residual semantic skip for candidate parts (slots 1..K)
        zero_skip = torch.zeros((B, 1, self.mask_dim), device=q_vec.device, dtype=q_vec.dtype)
        text_skip = self.text_skip_mask(part_embs.to(q_vec.dtype))
        q_vec = q_vec + torch.cat([zero_skip, text_skip], dim=1)
        q_vec = F.normalize(q_vec, dim=-1, eps=1e-6)

        scale = self.logit_scale.exp().clamp(max=40.0)
        bias = self.query_bias(q).squeeze(-1).view(B, K + 1, 1, 1)
        logits = torch.einsum("bkd,bdhw->bkhw", q_vec, pix_norm) * scale + bias

        # Mask invalid padded query slots to large negative value
        if part_mask is not None:
            invalid = ~q_mask  # (B, K+1)
            logits = logits.masked_fill(invalid.view(B, K + 1, 1, 1), -1e4)

        if pad_h or pad_w:
            logits = logits[:, :, :H0, :W0]
        return logits

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
