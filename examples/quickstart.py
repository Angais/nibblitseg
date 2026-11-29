"""NibblitSeg quickstart: full split, single-part query, and an absent part."""
from pathlib import Path

from nibblitseg import NibblitSeg, colorize

HERE = Path(__file__).parent / "sprites"
seg = NibblitSeg.from_pretrained()  # downloads Angais/NibblitSeg-v1 on first run

# 1) Name every part: each opaque pixel goes to one of them
res = seg.segment(HERE / "padlock.png", ["shackle", "body", "keyhole"], force_assign_foreground=True)
print("padlock:", res["pixel_counts"])
colorize(HERE / "padlock.png", res["part_map"]).save("padlock_parts.png")

# 2) Ask for a single part: everything else stays "other"
res = seg.segment(HERE / "sign.png", ["text"])
print("sign, text only:", res["pixel_counts"])

# 3) Ask for something that isn't there: comes back empty
res = seg.segment(HERE / "jack_o_lantern.png", ["sword"])
print("jack-o'-lantern, sword:", res["pixel_counts"])
