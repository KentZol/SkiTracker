"""V1 snow tracking runs independently of YOLO. Positions in upright source space."""

from pathlib import Path
import math
import numpy as np
import cv2 as cv
import av
from engine import Person, Scan, blur, spans, load_model, people
from media import (
    estimate,
    selected_frames,
    plane,
    normal,
    video_stream,
    orient,
    color_params,
    SDRMap,
    scaled_frame,
)

KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))


def proposals(y, threshold=58):
    """Dark regions with open snow next to and underneath them."""
    H, W = y.shape
    out = []
    for cut in (threshold, round(threshold * 0.76)):
        mask = cv.threshold(y, cut, 255, cv.THRESH_BINARY_INV)[1]
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, KERNEL)
        _, lab, stats, centers = cv.connectedComponentsWithStats(mask)
        x, t, w, h, a = stats.T
        ok = (
            (a > 65)
            & (w < W * 0.64)
            & (h < H * 0.78)
            & (h > 11)
            & (h > w * 0.5)
            & (w > h * 0.18)
            & (a > 0.20 * w * h)
            & (t + h > H * 0.18)
        )
        for j in np.flatnonzero(ok):
            left, top, bw, bh, area = map(int, stats[j])
            right, bottom = left + bw, top + bh
            r = round(math.sqrt(area) * 0.8)
            below = y[bottom : min(H, bottom + r), left:right:2]
            sides = [
                y[top + bh // 3 : bottom : 2, max(0, left - r) : left : 2],
                y[top + bh // 3 : bottom : 2, right : min(W, right + r) : 2],
            ]
            side = [np.mean(s > 128) for s in sides if s.size]
            if not below.size or not side:
                continue
            snow = float(np.mean(below > 128))
            flank = float(np.mean(side))
            if snow < 0.64 or flank < 0.48:
                continue
            cx, cy = centers[j]
            px = 0.65 * (left + bw * 0.5) + 0.35 * cx
            py = 0.8 * (top + bh * 0.5) + 0.2 * cy
            quality = (0.45 + 0.55 * flank) * snow * (1 if cut == threshold else 0.83)
            out.append((float(px), float(py), bw, bh, area, quality))
    return out


def associate(all_boxes, shape, fps, seed=None):
    H, W = shape
    last = None
    vel = np.zeros(2)
    data = np.full((len(all_boxes), 5), np.nan)
    for i, boxes in enumerate(all_boxes):
        best = None
        score = -1e6
        for x, y, w, h, a, q in boxes:
            pos = np.array([x, y])
            if last is None:
                if seed is not None:
                    d = np.linalg.norm(pos - np.array(seed) * [W, H])
                    if d > max(w, h) * 0.85:
                        continue
                    val = math.log(q) - d / math.sqrt(a)
                else:
                    val = math.log(a * q) - 2 * (
                        (x / W - 0.5) ** 2 + (y / H - 0.55) ** 2
                    )
            else:
                dt = i - last
                prev = data[last]
                base = math.sqrt(prev[4])
                pred = np.clip(prev[:2] + vel * min(dt, 4), [0, 0], [W, H])
                d = np.linalg.norm(pos - pred) / base
                change = abs(math.log(a / prev[4]))
                if d > max(0.95, 38 / fps) + dt * 0.44 or change > 1.05:
                    continue
                if dt > 1 and change > 0.68:
                    continue
                if a < 0.55 * prev[4] and (x < w * 0.6 or x > W - w * 0.6):
                    continue
                val = math.log(q) - d / (0.34 + 0.10 * dt) - change * 0.72
            if val > score:
                score = val
                best = (x, y, w, h, a)
        if best is None:
            continue
        if last is not None:
            vel = 0.42 * vel + 0.58 * (np.array(best[:2]) - data[last, :2]) / (i - last)
        last = i
        data[i] = best
    return data


def flow_path(frames, box):
    """Estimate translation between reliable observations, following torso features."""
    cx, cy, w, h, _ = box
    p = np.array([cx, cy])
    res = [p]
    for before, after in zip(frames, frames[1:]):
        mask = np.zeros_like(before)
        cv.ellipse(
            mask,
            tuple(np.rint(p).astype(int)),
            (int(0.46 * w), int(0.46 * h)),
            0,
            0,
            360,
            255,
            -1,
        )
        mask[before > 95] = 0
        pts = cv.goodFeaturesToTrack(before, 35, 0.008, 3, mask=mask)
        if pts is None or len(pts) < 3:
            return None
        q, ok, err = cv.calcOpticalFlowPyrLK(
            before, after, pts, None, winSize=(17, 17), maxLevel=2
        )
        valid = (ok.ravel() != 0) & (err.ravel() < 30)
        if valid.sum() < 3:
            return None
        p = p + np.median((q - pts)[valid, 0, :], axis=0)
        res.append(p)
    return np.array(res)


def refine(data, frames, fps):
    good = np.flatnonzero(np.isfinite(data[:, 0]))
    W = frames[0].shape[1]
    fixed = data.copy()
    for s, e in zip(good[:-1], good[1:]):
        if e - s < 4 or e - s > fps * 0.48:
            continue
        if (
            min(data[s, 0], data[e, 0]) < 0.055 * W
            or max(data[s, 0], data[e, 0]) > 0.945 * W
        ):
            continue
        ys = frames[s : e + 1]
        f = flow_path(ys, data[s])
        b = flow_path(ys[::-1], data[e])
        steps = np.linspace(0, 1, e - s + 1)[:, None]
        base = data[s] * (1 - steps) + data[e] * steps
        results = []
        for path in [f, None if b is None else b[::-1]]:
            if path is None:
                continue
            residual = base[[0, -1], :2] - path[[0, -1]]
            if np.linalg.norm(residual) > max(data[s, 3], data[e, 3]):
                continue
            results.append(path + residual[0] * (1 - steps) + residual[1] * steps)
        if results:
            base[:, :2] = np.mean(results, axis=0)
            fixed[s + 1 : e] = base[1:-1]
    return fixed


def collect(src, folder, cache, threshold, clip=None):
    rows, times, cuts, thumbs = [], [], set(), []
    coverage = []
    previous = None
    file = Path(folder) / "snow.bin"
    with av.open(str(src)) as source, file.open("wb") as fp:
        vs = video_stream(source)
        fps = float(vs.average_rate or vs.guessed_rate or 30)
        for i, f in enumerate(selected_frames(source, vs, clip)):
            if not i:
                rotation = orient(f)
                W, H = f.width, f.height
                ratio = min(1.0, 960 / max(W, H))
                dims = tuple(max(2, round(ratio * v)) for v in (W, H))
                if rotation % 2:
                    W, H = H, W
                params = color_params(f, vs)
                tone = SDRMap(params) if params[0] else None
            if rotation != orient(f):
                raise ValueError("Orientation changed during video.")
            t = float(f.time) if f.time is not None else i / fps
            times.append(t if not times or t > times[-1] else times[-1] + 1 / fps)
            base = normal(f)
            if tone:
                base = base.reformat(
                    width=dims[0] // 2 * 2, height=dims[1] // 2 * 2, format="yuv420p"
                )
                tone.apply(base)
            y = np.ascontiguousarray(
                np.rot90(
                    cv.resize(plane(base.planes[0]), dims, interpolation=cv.INTER_AREA),
                    rotation,
                )
            )
            fp.write(y.tobytes())
            tiny = cv.resize(y, (48, 48), interpolation=cv.INTER_AREA)
            if previous is not None and cv.absdiff(tiny, previous).mean() > 54:
                cuts.add(i)
            coverage.append(np.mean(y[y.shape[0] // 2 :: 6, ::6] > 128))
            previous = tiny
            rows.append(proposals(y, threshold))
            if cache:
                thumbs.append(cache.tell())
                small = base.reformat(
                    width=dims[0] // 2 * 2, height=dims[1] // 2 * 2, format="yuv420p"
                )
                im = np.rot90(small.to_ndarray(format="bgr24"), rotation)
                cache.write(
                    cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
                )
            if i % 120 == 0:
                print("Snow", i + 1, "/", estimate(vs, clip), flush=True)
    if not rows:
        raise ValueError("No video frames.")
    if cache:
        thumbs.append(cache.tell())
        cache.flush()
    factor = np.array([W / y.shape[1], H / y.shape[0]] * 2)
    frames = [
        [Person(np.array(p[:4]) * factor, None, -1, p[-1], None) for p in row]
        for row in rows
    ]
    s = Scan(frames, np.array(times) - times[0], W, H, fps, cuts, thumbs)
    s.snow_coverage = np.array(coverage)
    s.snow = (rows, file, y.shape, factor)
    return s


def trace(rows, shape, fps, keys):
    if not keys:
        return associate(rows, shape, fps)
    data = np.full((len(rows), 5), np.nan)
    ids = sorted(keys)
    for j, k in enumerate(ids):
        lo = (ids[j - 1] + k) // 2 + 1 if j else 0
        hi = (k + ids[j + 1]) // 2 + 1 if j + 1 < len(ids) else len(rows)
        x, y, w, h = keys[k]
        # Start both walks at the same hand-picked skier, even in a missed frame.
        candidates = [
            p
            for p in rows[k]
            if np.hypot(p[0] - x, p[1] - y) < 0.36 * h and 0.48 * h < p[3] < 1.6 * h
        ]
        seed = (
            min(candidates, key=lambda p: np.hypot(p[0] - x, p[1] - y))
            if candidates
            else (x, y, w, h, 0.29 * h * h, 1.0)
        )
        data[k:hi] = associate([[seed]] + rows[k + 1 : hi], shape, fps)
        data[lo : k + 1] = associate([[seed]] + rows[lo:k][::-1], shape, fps)[::-1]
        data[k] = [x, y, w, h, seed[4]]
    return data


def solve(s, anchors, cuts, fill, zoom):
    rows, file, shape, factor = s.snow
    n = len(rows)
    raw = np.empty((n, 5))
    fixed = np.empty_like(raw)
    images = np.memmap(file, dtype="uint8", mode="r", shape=(n, *shape))
    try:
        for a, b in spans(n, cuts):
            keys = {i - a: v / factor for i, v in anchors.items() if a <= i < b}
            raw[a:b] = trace(rows[a:b], shape, s.fps, keys)
            fixed[a:b] = refine(raw[a:b], images[a:b], s.fps)
    finally:
        del images
    status = np.where(
        np.isfinite(raw[:, 0]),
        "snow",
        np.where(np.isfinite(fixed[:, 0]), "flow", "bridge"),
    ).astype("U10")
    fixed[:, :4] *= factor
    fixed[:, 4] *= factor[0] * factor[1]
    boxes = [
        Person(v[:4], None, -1, 0.0, None) if np.isfinite(v[0]) else None for v in fixed
    ]
    for i in anchors:
        status[i] = "box"
    paths, targets = framing(s, fixed, status, cuts, fill, zoom, anchors)
    s.targets = targets
    return boxes, paths, status.tolist()


def framing(s, data, status, cuts, fill, zoom, anchors):
    W, H = s.width, s.height
    limit = zoom or (2.2 if min(W, H) <= 720 else 3 if min(W, H) <= 1080 else 4)
    paths = np.tile([0.5, 0.5, 1.0], (len(data), 1))
    targets = np.full((len(data), 4), np.nan)
    for a, b in spans(len(data), cuts):
        t = s.times[a:b]
        ok = np.flatnonzero(np.isfinite(data[a:b, 0]))
        if not len(ok):
            status[a:b] = "wide"
            continue
        x, y, w, h, area = [np.interp(t, t[ok], v[ok]) for v in data[a:b].T]
        idx = np.searchsorted(ok, np.arange(len(t)))
        distance = np.minimum(
            abs(t - t[ok[np.maximum(idx - 1, 0)]]),
            abs(t - t[ok[np.minimum(idx, len(ok) - 1)]]),
        )
        hand = sorted(i - a for i in anchors if a <= i < b)
        if len(hand) > 1:
            distance[hand[0] : hand[-1] + 1] = 0
        # Ignore depth changes from bent knees and poles. A real disappearance
        # should cause one smooth retreat, never a zoom pulse on a missed pose.
        size = np.exp(blur(np.log(np.maximum(1, np.sqrt(area) * 1.95)), s.fps * 0.34))
        far = distance > 0.68
        status[a:b][far] = "wide"
        z = np.clip(np.maximum(size / H / fill, size * 1.78 / W), 1 / limit, 1)
        z += blur(np.clip((distance - 0.34) / 0.48, 0, 1), s.fps * 0.18) * (1 - z)
        z = np.clip(z, 1 / limit, 1)
        cx = blur(x, 0.059 * s.fps) / W
        cy = blur(y + 0.025 * size, 0.064 * s.fps) / H
        paths[a:b] = np.c_[
            np.clip(cx, z / 2, 1 - z / 2), np.clip(cy, z / 2, 1 - z / 2), z
        ]
        targets[a:b] = np.c_[x, y, w, np.maximum(size, h)]
        targets[a:b][far] = np.nan
    return paths, targets


def enough(s, status):
    seen = np.isin(status, ["snow", "flow"])
    return all(
        np.mean(seen[a:b]) >= 0.50 and np.median(s.snow_coverage[a:b]) >= 0.56
        for a, b in spans(len(seen), s.cuts)
    )


def local_pose(src, s, cfg):
    # Re-read only for joint estimates, directly sample an upright source crop.
    # There is no path from the output of this model back to the camera.
    model, device = load_model(cfg.device, cfg.quality)
    chosen = [None] * len(s.frames)
    W, H = s.width, s.height
    with av.open(str(src)) as source:
        stream = video_stream(source)
        for i, f in enumerate(selected_frames(source, stream, cfg.clip)):
            if i == 0:
                params = color_params(f, stream)
                tone = SDRMap(params) if params[0] else None
            if i % 60 == 0:
                print("Local pose", i + 1, "/", len(chosen), flush=True)
            x, y, w, h = s.targets[i]
            if not np.isfinite(x):
                continue
            if cfg.quality != "fast":
                side = min(min(W, H), max(2.12 * h, 1.85 * w, 96))
                center = np.clip([x, y], side / 2, np.array([W, H]) - side / 2)
                size = max(2, min(cfg.size, round(side / 2) * 2))
                frame = scaled_frame(
                    f, (*(center / [W, H]), side / min(W, H)), size, size, square=True
                )
                if tone:
                    tone.apply(frame)
                chosen[i] = infer_crop(
                    model,
                    device,
                    cfg,
                    frame.to_ndarray(format="bgr24"),
                    center - side / 2,
                    side,
                    x,
                    y,
                    w,
                    h,
                )
                continue
            z = min(1.0, max(2.25 * h, 1.85 * w, 96) / min(W, H))
            center = np.clip([x / W, y / H], z / 2, 1 - z / 2)
            ratio = min(1.0, cfg.size / (max(W, H) * z))
            dw, dh = [max(2, round(ratio * v * z / 2) * 2) for v in (W, H)]
            frame = scaled_frame(f, (*center, z), dw, dh)
            if tone:
                tone.apply(frame)
            im = frame.to_ndarray(format="bgr24")
            result = model.predict(
                im,
                imgsz=cfg.size,
                conf=0.14,
                iou=0.50,
                max_det=8,
                verbose=False,
                device=device,
                save=False,
            )[0]
            offset = (center - z / 2) * [W, H]
            options = people(result, im, np.array([z * W / dw, z * H / dh]))
            chosen[i] = match(options, offset, x, y, w, h)
    if i + 1 != len(chosen):
        raise ValueError("Frame count changed during pose detection.")
    return chosen


def match(options, offset, x, y, w, h):
    best = None
    loss = 1.0
    for p in options:
        p.box[:2] += offset
        valid = (p.kp[:, :2] > 0).all(axis=1)
        p.kp[valid, :2] += offset
        p.kp[~valid, 2] = 0
        d = np.linalg.norm(p.box[:2] - [x, y]) / max(h, 1)
        ratio = p.box[3] / max(h, 1)
        if d > 0.47 or not 0.37 < ratio < 1.85:
            continue
        cost = d + 0.17 * abs(math.log(ratio)) - 0.17 * p.score
        if cost < loss:
            loss = cost
            best = p
    return best


def reflect(p, width):
    # COCO left and right labels must swap as well as pixel coordinates.
    p.box[0] = width - p.box[0]
    k = p.kp
    valid = (k[:, :2] > 0).all(axis=1)
    k[valid, 0] = width - k[valid, 0]
    k[~valid, 2] = 0
    k[1:] = k[1:].reshape(8, 2, 3)[:, ::-1].copy().reshape(16, 3)
    return p


def consensus(p, q):
    if p is None or q is None:
        return None
    height = max(p.box[3], q.box[3], 1)
    if (
        np.linalg.norm(p.box[:2] - q.box[:2]) > 0.20 * height
        or min(p.box[3], q.box[3]) < 0.66 * height
    ):
        return None
    a, b = p.kp, q.kp
    distance = np.linalg.norm(a[:, :2] - b[:, :2], axis=1) / height
    good = (distance <= 0.095) & (a[:, 2] > 0) & (b[:, 2] > 0)
    # No averaging through a conflicting limb or into the gap between skiers.
    weight = a[:, 2] / np.maximum(a[:, 2] + b[:, 2], 1.0e-8)
    a[:, :2] = a[:, :2] * weight[:, None] + b[:, :2] * (1 - weight[:, None])
    a[:, 2] = np.where(good, np.minimum(a[:, 2], b[:, 2]), 0.0)
    p.box = (p.box + q.box) * 0.5
    p.score = min(p.score, q.score)
    return p


def infer_crop(model, device, cfg, im, offset, side, x, y, w, h):
    def run(image, mirrored):
        r = model.predict(
            image,
            imgsz=cfg.size,
            conf=0.14,
            iou=0.5,
            max_det=8,
            verbose=False,
            device=device,
            save=False,
        )[0]
        options = people(
            r, image, np.array([side / image.shape[1], side / image.shape[0]])
        )
        if mirrored:
            options = [reflect(p, side) for p in options]
        return match(options, offset, x, y, w, h)

    primary = run(im, False)
    if cfg.quality == "fine" and primary is not None:
        return consensus(primary, run(cv.flip(im, 1), True))
    return primary
