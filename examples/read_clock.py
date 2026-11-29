"""Read the time off a pixel-art clock: segment the hands, measure their angles."""
import math
import sys
from pathlib import Path

import numpy as np

from nibblitseg import NibblitSeg


def hand_angle(mask, hub):
    """Clockwise angle from 12 o'clock to the far end of a hand mask."""
    ys, xs = np.nonzero(mask)
    d = (xs - hub[0]) ** 2 + (ys - hub[1]) ** 2
    far = np.argsort(d)[-max(2, len(d) // 4):]
    vx, vy = (xs[far] - hub[0]).mean(), (ys[far] - hub[1]).mean()
    return (math.degrees(math.atan2(vx, -vy)) + 360) % 360


def read_clock(seg, path):
    res = seg.segment(path, ["hour hand", "minute hand", "hub", "face", "rim"])
    ys, xs = np.nonzero(res["masks"]["hub"])
    hub = (xs.mean(), ys.mean()) if len(xs) else (15.5, 15.5)
    minute = int(round(hand_angle(res["masks"]["minute hand"], hub) / 30)) * 5 % 60  # sprites use 5-minute steps
    hour_angle = hand_angle(res["masks"]["hour hand"], hub) - minute * 0.5  # undo the hour hand's drift
    hour = int((hour_angle % 360 + 15) // 30) % 12 or 12
    return f"{hour}:{minute:02d}"


if __name__ == "__main__":
    seg = NibblitSeg.from_pretrained()
    paths = sys.argv[1:] or sorted((Path(__file__).parent / "sprites").glob("clock_*.png"))
    for p in paths:
        print(f"{Path(p).name}: {read_clock(seg, p)}")
