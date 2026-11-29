"""Command line: python -m nibblitseg sprite.png --parts blade guard grip [--out mask.png]"""
import argparse
import json

from .infer import DEFAULT_REPO, NibblitSeg, colorize


def main():
    ap = argparse.ArgumentParser(prog="nibblitseg", description="Segment a pixel-art sprite into named parts.")
    ap.add_argument("image", help="sprite PNG (trained on 32x32)")
    ap.add_argument("--parts", nargs="+", required=True, help='part names, e.g. --parts leaves trunk "red apple"')
    ap.add_argument("--subject", default=None, help="optional subject hint, e.g. tree")
    ap.add_argument("--all", action="store_true", help="assign every opaque pixel to one of --parts (full partition)")
    ap.add_argument("--out", default=None, help="write a coloured overlay PNG here")
    ap.add_argument("--scale", type=int, default=8, help="overlay upscale factor (default 8)")
    ap.add_argument("--model", default=DEFAULT_REPO, help="Hub repo id or local folder")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = ap.parse_args()

    seg = NibblitSeg.from_pretrained(args.model, device=args.device)
    res = seg.segment(args.image, args.parts, subject=args.subject, force_assign_foreground=args.all)
    print(json.dumps(res["pixel_counts"], indent=2))
    if args.out:
        colorize(args.image, res["part_map"], args.scale).save(args.out)
        print(f"overlay -> {args.out}")


if __name__ == "__main__":
    main()
