"""Detector, identity selection and camera path. Coordinates are upright pixels."""

import os, hashlib, math
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import cv2 as cv
import av
from media import (
    estimate,
    selected_frames,
    video_stream,
    orient,
    color_params,
    SDRMap,
    normal,
)

ROOT = Path(__file__).resolve().parent
WEIGHT_HASH = "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0"
PRESETS = {"wide": 0.22, "normal": 0.26, "close": 0.35}


@dataclass
class Person:
    box: np.ndarray
    kp: np.ndarray
    ident: int
    score: float
    color: np.ndarray


@dataclass
class Scan:
    frames: list
    times: np.ndarray
    width: int
    height: int
    fps: float
    cuts: set
    thumbs: list


MODELS = {
    "fast": ("n", WEIGHT_HASH),
    "balanced": (
        "s",
        "1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba",
    ),
    "fine": ("m", "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2"),
}


def load_model(device, quality="fast"):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_VERBOSE"] = "False"
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT)
    os.environ["YOLO_TELEMETRY"] = "False"
    suffix, digest = MODELS[quality]
    weights = ROOT / f"yolo11{suffix}-pose.pt"
    if (
        not weights.is_file()
        or hashlib.sha256(weights.read_bytes()).hexdigest() != digest
    ):
        raise RuntimeError("Model missing or damaged. Extract the full ZIP again.")
    import torch
    from ultralytics import YOLO, settings

    if settings.get("sync"):
        settings.update({"sync": False})
    torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4) // 2)))
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device == "0" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use Auto or run Setup-CUDA.cmd.")
    print(
        f"YOLO11{suffix} Pose |",
        device if device == "cpu" else torch.cuda.get_device_name(0),
        flush=True,
    )
    return YOLO(str(weights), task="pose"), device


def people(result, image, factor):
    if result.keypoints is None or not len(result.boxes):
        return []
    points = result.keypoints.data.cpu().numpy().copy()
    boxes = result.boxes.xywh.cpu().numpy()
    ids = result.boxes.id
    ids = ids.cpu().numpy() if ids is not None else np.full(len(boxes), -1)
    out = []
    for b, k, idx, score in zip(boxes, points, ids, result.boxes.conf.cpu().numpy()):
        x, y, w, h = b
        if h < 8 or w < 3 or not np.isfinite(b).all():
            continue
        patch = image[
            max(0, int(y - 0.27 * h)) : int(y + 0.12 * h) + 1,
            max(0, int(x - 0.19 * w)) : int(x + 0.19 * w) + 1,
        ]
        color = (
            np.median(patch[::3, ::3].reshape(-1, 3), axis=0)
            if patch.size
            else np.full(3, 127.0)
        )
        k[:, :2] *= factor
        out.append(Person(b * np.tile(factor, 2), k, int(idx), float(score), color))
    return out


def scan(src, cfg, cache):
    model, device = load_model(cfg.device)
    rows = []
    times = []
    cuts = set()
    thumbs = []
    previous = None
    with av.open(str(src)) as source:
        stream = video_stream(source)
        fps = float(stream.average_rate or stream.guessed_rate or 30)
        for i, f in enumerate(selected_frames(source, stream, cfg.clip)):
            if not i:
                w, h = f.width, f.height
                turns = orient(f)
                params = color_params(f, stream)
                tone = SDRMap(params) if params[0] else None
                if tone:
                    print("HDR to BT.709")
                scale = min(1.0, max(960, cfg.size) / max(w, h))
                dims = [max(2, round(v * scale / 2) * 2) for v in (w, h)]
                if turns % 2:
                    w, h = h, w
            if orient(f) != turns:
                raise ValueError("Orientation changed during video.")
            t = float(f.time) if f.time is not None else i / fps
            times.append(t if not times or t > times[-1] else times[-1] + 1 / fps)
            small = normal(f).reformat(width=dims[0], height=dims[1], format="yuv420p")
            if tone:
                tone.apply(small)
            im = np.ascontiguousarray(np.rot90(small.to_ndarray(format="bgr24"), turns))
            ih, iw = im.shape[:2]
            thumb = cv.resize(im, (48, 48), interpolation=cv.INTER_AREA)
            if previous is not None and np.mean(cv.absdiff(thumb, previous)) > 54:
                cuts.add(i)
                for tr in getattr(model.predictor, "trackers", []):
                    tr.reset()
            previous = thumb
            if cache:
                thumbs.append(cache.tell())
                cache.write(
                    cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
                )
            r = model.track(
                im,
                persist=True,
                tracker="botsort.yaml",
                imgsz=cfg.size,
                verbose=False,
                conf=0.13,
                iou=0.55,
                device=device,
                max_det=25,
                save=False,
            )[0]
            rows.append(people(r, im, np.array([w / iw, h / ih])))
            if i % 30 == 0:
                print("Pose", i + 1, "/", estimate(stream, cfg.clip), flush=True)
    if not rows:
        raise ValueError("No video frames.")
    if cache:
        thumbs.append(cache.tell())
        cache.flush()
    return Scan(rows, np.array(times) - times[0], w, h, fps, cuts, thumbs)


def spans(n, cuts):
    e = [0] + sorted(set(i for i in cuts if 0 < i < n)) + [n]
    return list(zip(e, e[1:]))


def blur(a, sigma):
    r = max(1, int(3 * sigma + 0.5))
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / max(0.1, sigma)) ** 2)
    return np.convolve(np.pad(a, r, mode="edge"), g / g.sum(), mode="valid")


def nearest(row, b):
    if not row:
        return None

    def loss(p):
        return np.linalg.norm((p.box[:2] - b[:2]) / np.maximum(b[2:], 8)) + 0.24 * abs(
            np.log(p.box[3] / b[3])
        )

    best = min(row, key=loss)
    return best if loss(best) < 0.95 else None


def select(s, anchors, cuts):
    """Start at a trusted observation. Walk both directions within each shot."""
    selected = [None] * len(s.frames)
    for start, end in spans(len(selected), cuts):
        keys = {
            i: nearest(s.frames[i], b) for i, b in anchors.items() if start <= i < end
        }
        if not keys:
            scores = defaultdict(float)
            weights = []
            for i in range(start, end):
                for p in s.frames[i]:
                    x, y, w, h = p.box
                    wt = (
                        p.score
                        * min(h / s.height, 0.65) ** 0.72
                        * math.exp(
                            -2 * ((x / s.width - 0.5) ** 2 + (y / s.height - 0.52) ** 2)
                        )
                    )
                    if p.ident >= 0:
                        scores[p.ident] += wt
                    weights.append((wt, i, p))
            if not weights:
                continue
            _, idx, obj = max(
                weights,
                key=lambda v: v[0] ** 0.48 * (0.05 + scores.get(v[2].ident, 0)) ** 0.52,
            )
            keys[idx] = obj

        def walk(k, stop, step):
            obj = keys[k]
            prev = obj.box if obj else anchors[k]
            selected[k] = obj
            col = obj.color.copy() if obj else None
            vel = np.zeros(2)
            last = k
            for j in range(k + step, stop, step):
                gap = abs(j - last)
                age = gap / s.fps
                target = prev[:2] + vel * min(gap, s.fps * 0.17)
                if age > 0.7 and obj is None:
                    break
                best = None
                loss = 1.55
                for p in s.frames[j]:
                    same = obj is not None and p.ident >= 0 and obj.ident == p.ident
                    d = np.linalg.norm(p.box[:2] - target) / max(
                        prev[3], s.height * 0.048
                    )
                    ds = abs(np.log(p.box[3] / prev[3]))
                    dc = np.linalg.norm(p.color - col) / 120 if col is not None else 0
                    if not same and (
                        dc > 1.25 or ds > 0.85 or d > 0.80 + min(age * 2.5, 1.4)
                    ):
                        continue
                    if d > 1.9 + min(age * 3, 2.5) or ds > 1.2:
                        continue
                    cost = (
                        d / (1 + min(age * 3, 1.6))
                        + 0.52 * ds
                        + 0.5 * dc
                        - 0.65 * same
                        - 0.28 * p.score
                    )
                    if cost < loss:
                        loss = cost
                        best = p
                if best is None:
                    continue
                vel = 0.45 * vel + 0.55 * (best.box[:2] - prev[:2]) / gap
                col = best.color if col is None else 0.92 * col + 0.08 * best.color
                obj = best
                prev = obj.box
                last = j
                selected[j] = obj

        ids = sorted(keys)
        for pos, k in enumerate(ids):
            lo = (ids[pos - 1] + k) // 2 + 1 if pos else start
            hi = (k + ids[pos + 1]) // 2 + 1 if pos + 1 < len(ids) else end
            walk(k, lo - 1, -1)
            walk(k, hi, 1)
    return selected


def camera(s, selected, anchors, cuts, fill, zoom=None):
    W, H = s.width, s.height
    limit = zoom or (2.2 if min(W, H) <= 720 else 3 if min(W, H) <= 1080 else 4)
    paths = []
    status = []
    for a, b in spans(len(selected), cuts):
        boxes = np.full((b - a, 4), np.nan)
        for i in range(a, b):
            p = selected[i]
            if i in anchors:
                boxes[i - a] = anchors[i]
            elif p:
                boxes[i - a] = p.box
        ok = np.flatnonzero(np.isfinite(boxes[:, 0]))
        if not ok.size:
            paths.append(np.tile([0.5, 0.5, 1.0], (b - a, 1)))
            status.extend(["wide"] * (b - a))
            continue
        t = s.times[a:b]
        x, y, w, h = [np.interp(t, t[ok], d[ok]) for d in boxes.T]
        ix = np.searchsorted(ok, np.arange(len(t)))
        dist = np.minimum(
            abs(t - t[ok[np.maximum(ix - 1, 0)]]),
            abs(t - t[ok[np.minimum(ix, len(ok) - 1)]]),
        )
        if len(ok) > 1 and sum(a <= k < b for k in anchors) > 1:
            hand = sorted(k - a for k in anchors if a <= k < b)
            dist[hand[0] : hand[-1] + 1] = np.minimum(
                dist[hand[0] : hand[-1] + 1], 0.22
            )
        for j in range(a, b):
            status.append(
                "box"
                if j in anchors
                else "pose"
                if selected[j]
                else "wide"
                if dist[j - a] > 0.7
                else "bridge"
            )
        sig = s.fps
        size = np.exp(blur(np.log(np.maximum(h, 1)), sig * 0.39))
        z = np.clip(np.maximum(size / H / fill, 1.78 * size / W), 1 / limit, 1)
        z = np.maximum(
            z, blur(np.clip(np.maximum(1.6 * w / W, 1.65 * h / H), 0, 1), 0.085 * sig)
        )
        z += blur(np.clip((dist - 0.18) / 0.55, 0, 1), 0.14 * sig) * (1 - z)
        z = np.clip(z, 1 / limit, 1)

        def center(u, pad):
            # Allow small lateral movements while bounding the lag in fast turns.
            broad = blur(u, 0.155 * sig)
            close = blur(u, 0.044 * sig)
            c = blur(np.clip(broad, close - pad * z, close + pad * z), 0.035 * sig)
            return np.clip(c, z / 2, 1 - z / 2)

        paths.append(
            np.c_[center(x / W, 0.068), center((y + 0.03 * size) / H, 0.05), z]
        )
    return np.vstack(paths), status
