"""Image-plane motion. No metric or 3D claims. Invalid samples remain missing."""

import math, csv
import numpy as np
from engine import spans, blur

NAMES = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()
FIELDS = "knee_L knee_R hip_L hip_R shin_L shin_R trunk shoulder pelvis angulation lean wrist_delta_pct stance_pct leg_delta_pct knee_delta".split()


def segments(ok):
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def euro(points, scale, t):
    # Adaptive filtering in body heights per second. Reset at a missing point.
    result = points.copy()
    for j in range(17):
        for a, b in segments(np.isfinite(points[:, j, 0])):
            vel = np.zeros(2)
            for i in range(a + 1, b):
                dt = max(0.001, t[i] - t[i - 1])
                if dt > 0.18:
                    vel[:] = 0
                    continue
                dv = (points[i, j] - points[i - 1, j]) / dt / max(1, scale[i])
                vel += (dv - vel) / (1 + 1 / (2 * math.pi * 1.5 * dt))
                fc = 2.6 + min(16, np.linalg.norm(vel) * 4.5)
                alpha = 1 / (1 + 1 / (2 * math.pi * fc * dt))
                result[i, j] = alpha * points[i, j] + (1 - alpha) * result[i - 1, j]
    return result


def length(d):
    return np.linalg.norm(d, axis=1)


def flex(a, b, c):
    u, v = b - a, c - b
    norm = length(u) * length(v)
    cos = np.divide(
        (u * v).sum(axis=1), norm, out=np.full(len(a), np.nan), where=norm > 4
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def vertical(d):
    return np.where(length(d) > 3, np.degrees(np.arctan2(d[:, 0], -d[:, 1])), np.nan)


def tilt(d):
    return np.where(
        length(d) > 4,
        (np.degrees(np.arctan2(d[:, 1], d[:, 0])) + 90) % 180 - 90,
        np.nan,
    )


def center_proxy(points, scale):
    """Approximate projected balance relative to the ankle midpoint.
    All fallback landmarks are private to this calculation, never pose or angles.
    """
    k = points.transpose(1, 0, 2)
    sh = (k[5] + k[6]) * 0.5
    hip = (k[11] + k[12]) * 0.5
    ankle = (k[15] + k[16]) * 0.5

    def valid(q):
        return np.isfinite(q).all(axis=1)

    def pick(a, b):
        return np.where(valid(a)[:, None], a, b)

    # Prefer the ear midpoint over a single off-centre ear in rear-view footage.
    ears = (k[3] + k[4]) * 0.5
    head = pick(k[0], pick(ears, sh + 0.35 * (sh - hip)))
    head_source = np.where(valid(k[0]), 1, np.where(valid(ears), 2, 3))
    com = 0.08 * head + 0.5 * (hip + sh) * 0.5
    approximate_arm = np.zeros(len(points), bool)
    for j in (0, 1):
        shoulder, elbow, wrist = k[5 + j], k[7 + j], k[9 + j]
        approximate_arm |= ~(valid(elbow) & valid(wrist))
        # If neither arm point is available, centre that arm near the torso.
        upper = pick(
            elbow, pick((shoulder + wrist) * 0.5, shoulder + 0.35 * (hip - sh))
        )
        end = pick(wrist, upper)
        com += 0.028 * (shoulder + upper) * 0.5 + 0.022 * (upper + end) * 0.5
        com += 0.1 * (k[11 + j] * 0.57 + k[13 + j] * 0.43) + 0.06 * (
            k[13 + j] * 0.42 + k[15 + j] * 0.58
        )
    ok = valid(com) & valid(ankle) & np.isfinite(scale) & (scale > 0)
    com[~ok] = np.nan
    denom = np.where(ok, scale, np.nan)
    return dict(
        com_x_px=com[:, 0],
        com_y_px=com[:, 1],
        com_dx_pct=100 * (com[:, 0] - ankle[:, 0]) / denom,
        com_dy_pct=100 * (ankle[:, 1] - com[:, 1]) / denom,
        com_head_source=np.where(ok, head_source, 0),
        com_arm_fallback=np.where(ok, approximate_arm.astype(float), np.nan),
    )


def compute(s, chosen, cuts, threshold=0.5, quality="balanced"):
    n = len(chosen)
    pts = np.full((n, 17, 2), np.nan)
    conf = np.zeros((n, 17))
    scale = np.full(n, np.nan)
    for i, p in enumerate(chosen):
        if p is None:
            continue
        scale[i] = p.box[3]
        conf[i] = p.kp[:, 2]
        ok = (
            (conf[i] >= threshold)
            & (p.kp[:, 0] > 0)
            & (p.kp[:, 1] > 0)
            & (p.box[3] >= 44)
        )
        pts[i, ok] = p.kp[ok, :2]
    sections = spans(n, cuts)
    for a, b in sections:
        if quality == "fast":
            pts[a:b] = euro(pts[a:b], scale[a:b], s.times[a:b])
        else:
            from refine_pose import clean

            pts[a:b] = clean(pts[a:b], scale[a:b], conf[a:b], s.times[a:b])
    k = pts.transpose(1, 0, 2)
    sh = (k[5] + k[6]) / 2
    hip = (k[11] + k[12]) / 2
    ankle = (k[15] + k[16]) / 2
    d = {}
    for j, tag in enumerate("LR"):
        d["knee_" + tag] = flex(k[11 + j], k[13 + j], k[15 + j])
        d["hip_" + tag] = flex(k[5 + j], k[11 + j], k[13 + j])
        d["shin_" + tag] = vertical(k[13 + j] - k[15 + j])
    d["trunk"] = vertical(sh - hip)
    d["shoulder"] = tilt(k[6] - k[5])
    d["pelvis"] = tilt(k[12] - k[11])
    d["angulation"] = flex(ankle, hip, sh)
    d["lean"] = vertical(hip - ankle)
    d["wrist_delta_pct"] = 100 * (k[10][:, 1] - k[9][:, 1]) / scale
    d["stance_pct"] = 100 * length(k[15] - k[16]) / scale
    d["leg_delta_pct"] = 100 * (length(k[11] - k[15]) - length(k[12] - k[16])) / scale
    d["knee_delta"] = d["knee_L"] - d["knee_R"]
    d.update(center_proxy(pts, scale))
    d.update(turns(d["lean"], s.times, s.fps, sections))
    return pts, conf, d


def turns(lean, t, fps, sections):
    # A lean excursion between two opposite inclinations, in image coordinates.
    n = len(lean)
    d = {
        k: np.full(n, np.nan)
        for k in (
            "turn",
            "direction",
            "duration_s",
            "turns_min",
            "phase",
            "filtered_lean",
        )
    }
    total = 0
    for start, end in sections:
        y = lean[start:end].copy()
        valid = np.isfinite(y)
        for a, b in segments(~valid):
            if a > 0 and b < len(y) and t[start + b] - t[start + a - 1] < 0.23:
                y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
        for lo, hi in segments(np.isfinite(y)):
            a, b = start + lo, start + hi
            z = blur(y[lo:hi], fps * 0.09)
            d["filtered_lean"][a:b] = z
            # Debounce: require sustained inclination beyond the noise band.
            events = []
            for sign in (-1, 1):
                for l, r in segments(z * sign >= 6):
                    if r - l >= max(2, round(fps * 0.13)):
                        events.append((l, r, sign))
            events.sort()
            runs = []
            for l, r, sign in events:
                if runs and runs[-1][2] == sign:
                    runs[-1][1] = r
                else:
                    runs.append([l, r, sign])
            if len(runs) < 2:
                continue
            bounds = [runs[0][0]]
            for (_, u, _), (v, _, _) in zip(runs, runs[1:]):
                bounds.append(u - 1 + int(np.argmin(abs(z[u - 1 : v + 1]))))
            bounds.append(runs[-1][1])
            for k, (_, _, sign) in enumerate(runs):
                u, v = a + bounds[k], a + bounds[k + 1]
                if v - u < 2:
                    continue
                dur = t[v - 1] - t[u] + 1 / fps
                if dur < 0.25 or dur > 6:
                    continue
                total += 1
                d["turn"][u:v] = total
                d["direction"][u:v] = sign
                # First and last lobes may be clipped. Time only complete cycles.
                if k and k < len(runs) - 1:
                    d["duration_s"][u:v] = dur
                    d["turns_min"][u:v] = 60 / dur
                    d["phase"][u:v] = (t[u:v] - t[u]) / dur
    for v in d.values():
        v[~np.isfinite(lean)] = np.nan
    return d


def write_csv(file, analysis):
    s, chosen, path, status, points, conf, d, cuts = analysis
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "time_s",
                "cut",
                "source",
                "track_id",
                "score",
                "cx_norm",
                "cy_norm",
                "zoom",
                "box_x_px",
                "box_y_px",
                "box_w_px",
                "box_h_px",
                *d,
                *[name + "_" + v for name in NAMES for v in ("x_px", "y_px", "conf")],
            ]
        )
        for i, p in enumerate(chosen):
            x, y, z = path[i]
            row = [
                i,
                s.times[i],
                int(i in cuts),
                status[i],
                p.ident if p and p.ident >= 0 else "",
                p.score if p else "",
                x,
                y,
                1 / z,
                *(p.box if p else [""] * 4),
                *[v[i] for v in d.values()],
                *np.c_[points[i], conf[i]].ravel(),
            ]
            writer.writerow(
                [
                    ("" if not math.isfinite(v) else round(float(v), 5))
                    if isinstance(v, (float, np.floating))
                    else v
                    for v in row
                ]
            )


def write_turns(file, analysis):
    """Summarize only supported samples. Exclude unobserved points."""
    s, _, _, _, _, _, d, _ = analysis
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        fields = [
            "knee_L",
            "knee_R",
            "hip_L",
            "hip_R",
            "trunk",
            "lean",
            "angulation",
            "shoulder",
            "knee_delta",
            "leg_delta_pct",
            "wrist_delta_pct",
            "com_dx_pct",
        ]
        writer.writerow(
            [
                "turn",
                "screen_lean",
                "start_s",
                "end_s",
                "duration_s",
                "turns_min",
                "lean_coverage",
                "trunk_sd_deg",
                "peak_abs_lean_deg",
                *[
                    key + "_" + op
                    for key in fields
                    for op in ("n", "mean", "min", "max")
                ],
            ]
        )
        for k in np.unique(d["turn"][np.isfinite(d["turn"])]):
            ids = np.flatnonzero(d["turn"] == k)
            l, r = ids[0], ids[-1]
            segment = d["trunk"][ids]
            segment = segment[np.isfinite(segment)]
            row = [
                int(k),
                "L" if d["direction"][l] < 0 else "R",
                s.times[l],
                s.times[r],
                d["duration_s"][l],
                d["turns_min"][l],
                len(ids) / (r - l + 1),
                segment.std() if len(segment) > 2 else np.nan,
                np.max(np.abs(d["lean"][ids])),
            ]
            for field in fields:
                samples = d[field][ids]
                samples = samples[np.isfinite(samples)]
                row.extend(
                    [len(samples), samples.mean(), samples.min(), samples.max()]
                    if len(samples)
                    else [0, "", "", ""]
                )
            writer.writerow(
                [
                    ("" if not math.isfinite(v) else round(float(v), 4))
                    if isinstance(v, (np.floating, float))
                    else v
                    for v in row
                ]
            )
