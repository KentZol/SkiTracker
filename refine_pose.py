"""Offline 2-D joint review, never feeds points back into the crop path."""

import numpy as np

# Edges approximately aligned with the optical axis can legitimately look
# very short. Omit their distal point rather than forcing a 3-D length.
EDGES = (
    (5, 7, 0.045),
    (6, 8, 0.045),
    (7, 9, 0.042),
    (8, 10, 0.042),
    (11, 13, 0.055),
    (12, 14, 0.055),
    (13, 15, 0.055),
    (14, 16, 0.055),
)


def ranges(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2])


def check_lengths(points, height):
    for a, b, low in EDGES:
        length = np.linalg.norm(points[:, a] - points[:, b], axis=1) / height
        points[(length < low) | (length > 0.62), b] = np.nan
    # An overlap cannot support two independent ankle measurements.
    for j in (13, 15):
        same = np.linalg.norm(points[:, j] - points[:, j + 1], axis=1) < 0.032 * height
        points[same, j : j + 2] = np.nan


def reject_jumps(p, h, confidence, t):
    if len(t) < 3:
        return
    gaps = np.diff(t)
    valid = (gaps[1:] < 0.085) & (gaps[:-1] < 0.085)
    alpha = gaps[:-1] / np.maximum(gaps[:-1] + gaps[1:], 1.0e-7)
    forecast = p[:-2] * (1 - alpha[:, None, None]) + p[2:] * alpha[:, None, None]
    height = h[1:-1]
    cur = p[1:-1]
    # Change side labels only where *both* legs/arms disagree with their
    # bracketing observations and swapping greatly reduces both errors.
    for j in range(5, 17, 2):
        pair = cur[:, j : j + 2]
        ref = forecast[:, j : j + 2]
        diff = np.linalg.norm(pair - ref, axis=2)
        other = np.linalg.norm(pair[:, ::-1] - ref, axis=2)
        swap = (
            valid
            & (diff.min(axis=1) > 0.085 * height)
            & (other.max(axis=1) < 0.037 * height)
        )
        if np.any(swap):
            pair[swap] = pair[swap, ::-1]
            c = confidence[1:-1, j : j + 2]
            c[swap] = c[swap, ::-1]
    # Subtract common image acceleration to allow for camera shake.
    residual = cur - forecast
    base = residual[:, [5, 6, 11, 12]]
    n = np.isfinite(base[:, :, 0]).sum(axis=1)
    motion = np.nansum(base, axis=1) / np.maximum(n, 1)[:, None]
    motion[n < 3] = 0
    delta = np.linalg.norm(residual - motion[:, None], axis=2)
    bad = (delta > 0.105 * height[:, None]) & valid[:, None]
    # An isolated error also affects the predictions of its neighbours.
    level = np.pad(np.nan_to_num(delta), ((1, 1), (0, 0)))
    bad &= (delta >= level[:-2]) & (delta >= level[2:])
    cur[bad] = np.nan


def smooth_run(x, t, c):
    # Weighted local straight line evaluated at this frame. A constant-velocity
    # translation stays exact even at the first/last sample of a valid run.
    n = len(t)
    if n < 3:
        return x
    moments = np.zeros((3, n))
    sums = np.zeros((2, n, 2))
    for k in range(-min(10, n - 1), min(10, n - 1) + 1):
        dst = slice(max(0, -k), min(n, n - k))
        src = slice(max(0, k), min(n, n + k))
        dt = t[src] - t[dst]
        w = (
            np.exp(-0.5 * (dt / 0.026) ** 2)
            * (abs(dt) <= 0.072)
            * np.maximum(c[src], 0.05) ** 2
        )
        for j in range(3):
            moments[j, dst] += w
            if j < 2:
                sums[j, dst] += w[:, None] * x[src]
            w = w * dt
    a, b, d = moments
    det = a * d - b * b
    fit = np.divide(
        d[:, None] * sums[0] - b[:, None] * sums[1],
        det[:, None],
        out=x.copy(),
        where=(det > 1e-10)[:, None],
    )
    return fit


def clean(points, height, confidence, t):
    # No temporal mixing across a cut (caller) or a missing observation.
    p = points.copy()
    reject_jumps(p, height, confidence, t)
    check_lengths(p, height)
    for j in range(17):
        for l, r in ranges(np.isfinite(p[:, j, 0])):
            if r - l >= 3:
                p[l:r, j] = smooth_run(p[l:r, j], t[l:r], confidence[l:r, j])
    check_lengths(p, height)
    confidence[~np.isfinite(p[:, :, 0])] = 0
    return p
