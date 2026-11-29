"""NibblitSeg v1 — text-prompted part segmentation for 32x32 pixel art."""
from .infer import DEFAULT_REPO, NibblitSeg, colorize, load_rgba
from .model import PixelSegNet

__all__ = ["NibblitSeg", "PixelSegNet", "colorize", "load_rgba", "DEFAULT_REPO"]
__version__ = "1.0.0"
