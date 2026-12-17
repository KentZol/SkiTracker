"""Video annotations. All measurements are computed before the camera transform."""

from pathlib import Path
from functools import lru_cache
import os
import numpy as np
from PIL import Image, ImageFont, ImageDraw

FONTS = [
    Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / f
    for f in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf")
]
FONTS += [
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/System/Library/Fonts/PingFang.ttc"),
]
FONT = next((f for f in FONTS if f.exists()), None)
GOLD = "#FFDA59"
ICE = "#51E6F2"
WHITE = "#F7FBFF"
RED = "#FF7CA5"
MUTE = "#B9CADA"


@lru_cache(maxsize=64)
def face(size):
    if FONT:
        return ImageFont.truetype(
            str(FONT), size, index=2 if "Noto" in FONT.name else 0
        )
    return ImageFont.load_default(size=size)


def draw(rgb, i, analysis, cfg, mode):
    s, chosen, path, status, kp, conf, d, cuts = analysis
    H, W = rgb.shape[:2]
    img = Image.fromarray(rgb)
    pen = ImageDraw.Draw(img, "RGBA")
    u = min(W / 720, H / 720, max(1, H / 1180) if H > W else 1.6)

    def r(q):
        return max(1, round(q * u))

    def text(x, y, cn, en, size, color=WHITE, anchor="lm"):
        pen.text(
            (x, y),
            cn if FONT else en,
            font=face(r(size)),
            fill=color,
            anchor=anchor,
            stroke_width=r(0.85),
            stroke_fill=(6, 17, 32, 180),
        )

    def box(x, y, w, h, opacity=164):
        pen.rounded_rectangle(
            (x, y, x + w, y + h), radius=r(13), fill=(7, 19, 34, opacity)
        )

    def line(a, b, c, w):
        pen.line([tuple(a), tuple(b)], fill=c, width=r(w))

    def dot(p, radius, c):
        x, y = p
        pen.ellipse(
            (x - r(radius), y - r(radius), x + r(radius), y + r(radius)), fill=c
        )

    def val(name):
        return d[name][i]

    def number(v, unit="°"):
        return ("%.0f" % v + unit) if np.isfinite(v) else "–"

    x, y, z = path[i]

    def transform(p):
        return (p / [s.width, s.height] - [x, y]) * [W / z, H / z] + [W / 2, H / 2]

    pts = transform(kp[i])
    vis = np.isfinite(pts).all(axis=1)
    if cfg.trail:
        prev = None
        for j in range(max(0, i - int(s.fps * 0.7)), i + 1):
            if j in cuts:
                prev = None
            c = np.array([d["com_x_px"][j], d["com_y_px"][j]])
            if not np.isfinite(c).all():
                prev = None
                continue
            q = transform(c)
            if prev is not None:
                line(prev, q, (255, 125, 166, int(225 - 170 * (i - j) / s.fps)), 3)
            prev = q
        if prev is not None:
            dot(prev, 7, WHITE)
            dot(prev, 5, RED)
    for a, b in [
        (5, 6),
        (11, 12),
        (5, 11),
        (6, 12),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]:
        if vis[a] and vis[b]:
            c = WHITE if (a, b) in [(5, 6), (11, 12)] else GOLD if a % 2 else ICE
            line(pts[a], pts[b], (4, 14, 30, 190), 6)
            line(pts[a], pts[b], c, 3)
    if vis[0] and vis[5] and vis[6]:
        line(pts[0], (pts[5] + pts[6]) / 2, WHITE, 2)
        dot(pts[0], 3, WHITE)
    for j in range(5, 17):
        if vis[j]:
            dot(pts[j], 5, "#101F2E")
            dot(pts[j], 3, GOLD if j % 2 else ICE)
    if mode == "skeleton" and cfg.angles:
        for j, name in [(13, "knee_L"), (14, "knee_R"), (11, "hip_L"), (12, "hip_R")]:
            if vis[j] and np.isfinite(val(name)):
                pos = pts[j]
                side = 1 if pos[0] > W / 2 else -1
                text(
                    pos[0] + r(12) * side,
                    pos[1],
                    number(val(name)),
                    number(val(name)),
                    18,
                    GOLD if j % 2 else ICE,
                    "lm" if side == 1 else "rm",
                )
    if mode == "skeleton":
        return np.asarray(img)
    landscape = W > H
    margin = r(16)
    top = r(18)
    # Left and right are anatomical sides. Lean direction is a screen-space cue.
    box(margin, top, r(233), r(70))
    text(
        margin + r(13),
        top + r(19),
        "S K I   /   02     •     2D",
        "S K I   /   02     •     2D",
        15,
        ICE,
    )
    turn = val("turn")
    if np.isfinite(turn):
        direction = "左" if val("direction") < 0 else "右"
        text(
            margin + r(13),
            top + r(47),
            f"第 {int(turn):02} 弯   ·   画面{direction}倾",
            f"#{int(turn):02}   LEAN " + ("L" if direction == "左" else "R"),
            20,
        )
    else:
        text(margin + r(13), top + r(47), "转弯待判定", "TURN   –", 19)
    box(W - margin - r(159), top, r(159), r(70))
    ts = s.times[i]
    clock = f"{int(ts // 60):02}:{ts % 60:05.2f}"
    text(W - margin - r(12), top + r(21), clock, clock, 23, WHITE, "rm")
    text(
        W - margin - r(12),
        top + r(49),
        f"可用点  {sum(vis[5:])}/12",
        f"POSE  {sum(vis[5:])}/12",
        15,
        MUTE,
        "rm",
    )
    left = [
        ("knee_L", "左膝投影屈曲", "L KNEE"),
        ("hip_L", "左髋投影屈曲", "L HIP"),
        ("shin_L", "左小腿倾角", "L SHIN"),
        ("lean", "髋踝倾角", "LEAN"),
        ("angulation", "折角", "ANGULATION"),
        ("stance_pct", "踝距 / 框高", "STANCE %"),
    ]
    right = [
        ("knee_R", "右膝投影屈曲", "R KNEE"),
        ("hip_R", "右髋投影屈曲", "R HIP"),
        ("shin_R", "右小腿倾角", "R SHIN"),
        ("trunk", "躯干倾角", "TRUNK"),
        ("shoulder", "肩线倾角", "SHOULDERS"),
        ("pelvis", "髋线倾角", "HIPS"),
    ]
    if not landscape:
        left.append(("com_dx_pct", "重心横移估计", "CoM OFFSET"))
        right.append(("wrist_delta_pct", "双手相对高差", "HAND DIFF"))
    item = min(r(70 if not landscape else 65), (H - r(268)) // len(left))
    for side, items in enumerate([left, right]):
        width = r(122)
        bx = margin if not side else W - width - margin
        by = round(H * 0.44 - item * len(items) / 2) if not landscape else r(105)
        by = max(r(100), by)
        color = GOLD if not side else ICE
        box(bx, by, width, item * len(items), 150)
        tx = bx + r(11) if not side else bx + width - r(11)
        anchor = "lm" if not side else "rm"
        for j, (key, cn, en) in enumerate(items):
            yy = by + item * j
            value = number(val(key), "%" if key.endswith("_pct") else "°")
            if key == "com_dx_pct" and np.isfinite(val(key)):
                value = "≈" + format(val(key), "+.0f") + "%"
            text(
                tx,
                yy + item * 0.34,
                value,
                value,
                26,
                color if j < 3 else WHITE,
                anchor,
            )
            text(tx, yy + item * 0.72, cn, en, 15, MUTE, anchor)
    bw = min(W - 2 * margin, r(690))
    bx = (W - bw) / 2
    # Preserve a constant scale throughout the shot. Portrait mode has room
    # for a taller plot, while square frames need clearance under the side panels.
    tall = H / u >= 865
    panel_height = 190 if tall else 134
    by = H - r(panel_height + 16)
    box(bx, by, bw, r(panel_height), 184)
    dur, rate, phase = val("duration_s"), val("turns_min"), val("phase")
    tempo = f"{dur:.2f} s    {rate:.0f} /min" if np.isfinite(dur) else "– s    – /min"
    stage = (
        ["前段", "中段", "后段"][min(2, int(phase * 3))]
        if np.isfinite(phase)
        else "待判定"
    )
    shins = getattr(cfg, "shins", False)
    if shins:
        text(bx + r(14), by + r(19), "小腿倾角", "SHIN", 17, WHITE)
        for pos, key, cn, en, col in [
            (103, "shin_L", "左", "L", GOLD),
            (198, "shin_R", "右", "R", ICE),
        ]:
            angle = number(val(key))
            text(bx + r(pos), by + r(19), cn + " " + angle, en + " " + angle, 16, col)
    else:
        angle = number(val("filtered_lean"))
        text(
            bx + r(14),
            by + r(19),
            f"髋踝倾角  {angle}    /    {stage}",
            "LEAN  " + angle + "  /  " + number(phase * 100, "%"),
            17,
            ICE,
        )
    text(bx + bw - r(14), by + r(19), tempo, tempo, 17, WHITE, "rm")
    base = by + r(panel_height / 2)
    extent = r(panel_height / 2 - 39)
    x0, x1 = bx + r(57), bx + bw - r(15)
    for tick in (-90, 0, 90):
        yy = base - extent * tick / 90
        line((x0, yy), (x1, yy), (188, 215, 229, 120 if not tick else 50), 1)
        st = f"{tick:+d}°" if tick else "0°"
        text(x0 - r(8), yy, st, st, 13, MUTE, "rm")
    traces = [("shin_L", GOLD), ("shin_R", ICE)] if shins else [("filtered_lean", ICE)]
    for field, col in traces:
        prev = None
        for j in range(np.searchsorted(s.times, ts - 6), i + 1):
            v = d[field][j]
            if j in cuts:
                prev = None
            if not np.isfinite(v) or abs(v) > 90:
                prev = None
                continue
            q = (x1 - (x1 - x0) * (ts - s.times[j]) / 6, base - extent * v / 90)
            if prev is not None:
                line(prev, q, col, 2)
            prev = q
        if prev is not None:
            dot(prev, 3, col)
    text(
        bx + r(14),
        by + r(panel_height - 16),
        "最近 6 秒    ·    上为画面右倾，下为左倾    ·    二维投影，非立刃角",
        "6 SEC    /    + RIGHT    – LEFT    /    2D PROJECTION, NOT EDGE ANGLE",
        13,
        MUTE,
    )
    return np.asarray(img)
