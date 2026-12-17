"""SkiTracker V2. No API keys or remote inference."""

import sys, tempfile, argparse
from pathlib import Path

# Load torch before other DLL-heavy modules on Windows.
if sys.platform == "win32":
    import torch  # noqa: F401
import av
import snow
from engine import PRESETS, scan, select, camera
from motion import compute, write_csv, write_turns
from graphics import draw
from media import render

MODES = ("follow", "skeleton", "analysis")


def process(cfg):
    cfg.clip = (cfg.start, cfg.end) if cfg.start or cfg.end != float("inf") else None
    src = Path(cfg.input).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    root = Path(cfg.output).resolve() if cfg.output else src.parent
    root.mkdir(exist_ok=True, parents=True)
    fill = cfg.fill or PRESETS[cfg.preset]
    if not 0.12 <= fill <= 0.55 or (cfg.zoom is not None and not 1 <= cfg.zoom <= 8):
        raise ValueError("Check fill or zoom.")
    modes = MODES if cfg.mode == "all" else (cfg.mode,)
    print("Source:", src, flush=True)
    with tempfile.TemporaryDirectory(prefix="SkiTracker-") as td:
        with (Path(td) / "review.bin").open("w+b") as cache:
            use_snow = cfg.tracker != "pose"
            anchors = {}
            if use_snow:
                s = snow.collect(
                    src, td, cache if cfg.review else None, cfg.threshold, cfg.clip
                )
                cuts = s.cuts.copy()
                boxes, path, status = snow.solve(s, anchors, cuts, fill, cfg.zoom)
                if cfg.tracker == "auto" and not snow.enough(s, status):
                    print(
                        "Insufficient snow contrast. Switching to V2 pose tracking.",
                        flush=True,
                    )
                    cache.seek(0)
                    cache.truncate()
                    use_snow = False
            if not use_snow:
                s = scan(src, cfg, cache if cfg.review else None)
                cuts = s.cuts.copy()
            if cfg.review:
                from windows import review

                anchors, cuts = review(s, cache, fill, cfg.zoom)
            if use_snow:
                if cfg.review and (anchors or cuts != s.cuts):
                    boxes, path, status = snow.solve(s, anchors, cuts, fill, cfg.zoom)
                detected = sum(p is not None for p in boxes)
                print(
                    f"Snow + flow: {detected}/{len(boxes)} frames. Cuts: {sorted(cuts)}",
                    flush=True,
                )
                if not detected and not anchors:
                    raise ValueError(
                        "No snow target. Try Manual.cmd or V2 pose tracking."
                    )
            else:
                chosen = select(s, anchors, cuts)
                path, status = camera(s, chosen, anchors, cuts, fill, cfg.zoom)
                detected = sum(p is not None for p in chosen)
                if not detected and not anchors:
                    raise ValueError("No people detected. Try Manual.cmd with 960 px.")
    if detected < len(s.frames) * 0.5:
        print("Low coverage. Check the result and use Manual.cmd if necessary.")
    needs_pose = cfg.csv or cfg.mode != "follow"
    if not use_snow and cfg.quality != "fast" and needs_pose:
        # Keep camera and identity from 2.1. Improve only the selected skeleton.
        import numpy as np

        s.targets = np.full((len(chosen), 4), np.nan)
        for i, obj in enumerate(chosen):
            if obj is not None:
                s.targets[i] = obj.box
        poses = snow.local_pose(src, s, cfg)
        for i, p in enumerate(poses):
            if p is not None and chosen[i] is not None:
                p.ident = chosen[i].ident
        chosen = poses
    if use_snow:
        chosen = (
            snow.local_pose(src, s, cfg)
            if cfg.csv or cfg.mode != "follow"
            else [None] * len(s.frames)
        )
    print("Camera:", "V1 snow" if use_snow else "V2 pose", flush=True)
    if cfg.csv or cfg.mode != "follow":
        print("Pose matches:", sum(p is not None for p in chosen), "/", len(s.frames))
    pts, conf, d = compute(s, chosen, cuts, cfg.conf, cfg.quality)
    info = (s, chosen, path, status, pts, conf, d, cuts)
    # Publish only complete sets. Every run receives its own directory.
    dest = root / (src.stem + "_SkiV2")
    num = 1
    while dest.exists():
        num += 1
        dest = root / (src.stem + f"_SkiV2_{num}")
    with tempfile.TemporaryDirectory(dir=root, prefix=".ski-work-") as td:
        folder = Path(td) / "output"
        folder.mkdir()
        if cfg.csv:
            write_csv(folder / "motion.csv", info)
            write_turns(folder / "turns.csv", info)
        for mode in modes:
            print("Exporting", mode, flush=True)
            name = folder / (mode + ".mp4")
            fn = (
                None
                if mode == "follow"
                else lambda rgb, i: draw(rgb, i, info, cfg, mode)
            )
            render(src, name, path, cfg.short, fn, cfg.clip)
            with av.open(str(name)) as check:
                count = check.streams.video[0].frames
                if count and count != len(path):
                    raise ValueError("Export frame count mismatch.")
        if dest.exists():
            raise FileExistsError(dest)
        folder.rename(dest)
    print("Saved:", dest, flush=True)
    return dest


def parser():
    p = argparse.ArgumentParser(
        description="SkiTracker V2.3 | YOLO11 Pose and BoT-SORT"
    )
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument(
        "-o", "--output", type=Path, help="parent folder for a new result directory"
    )
    p.add_argument("--mode", choices=(*MODES, "all"), default="follow")
    p.add_argument(
        "--quality", choices=("fast", "balanced", "fine"), default="balanced"
    )
    p.add_argument("--tracker", choices=("auto", "snow", "pose"), default="auto")
    p.add_argument(
        "--threshold", type=int, default=58, choices=range(1, 256), metavar="1-255"
    )
    p.add_argument("--preset", choices=PRESETS, default="normal")
    p.add_argument(
        "--fill", type=float, help="custom subject height as a fraction, .12 to .55"
    )
    p.add_argument("--zoom", type=float, help="optional digital zoom cap, 1 to 8")
    p.add_argument(
        "--short", type=int, choices=(540, 720, 1080, 1440, 2160), default=1080
    )
    p.add_argument("--size", type=int, choices=(480, 640, 960, 1280), default=640)
    p.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    p.add_argument("--conf", type=float, default=0.50)
    p.add_argument("--csv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--angles", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--shins", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--trail", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--review", "--manual", action="store_true")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=float("inf"))
    p.add_argument("--gui", action="store_true")
    return p


def main():
    cfg = parser().parse_args()
    if cfg.gui or not cfg.input:
        from windows import configure

        return configure(cfg)
    if not 0 < cfg.conf <= 1:
        raise ValueError("Confidence must be in (0,1].")
    process(cfg)


if __name__ == "__main__":
    main()
