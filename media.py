"""PyAV input, rotation, HDR conversion and source-timed H.264 output."""

import av, cv2 as cv, numpy as np
from fractions import Fraction

cv.setNumThreads(1)


def plane(p):
    return np.ndarray((p.height, p.width), np.uint8, buffer=p, strides=(p.line_size, 1))


def orient(frame):
    if frame.rotation % 90:
        raise ValueError("Only 0, 90, 180 or 270 degree video rotation is supported.")
    return (frame.rotation // 90) % 4


def normal(frame):
    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return frame.reformat(format="yuv420p")
    return frame


def hdr_type(frame, vs):
    for trc in (frame.color_trc, vs.codec_context.color_trc):
        if trc in (16, 18):
            return trc
    return 0


def map_sdr(y, cb, cr, trc, full, wide):
    """PQ or HLG Y'CbCr -> linear RGB -> SDR shoulder -> limited Rec.709."""
    y = (y - (0 if full else 16)) / (255 if full else 219)
    u = (cb - 128) / (255 if full else 224)
    v = (cr - 128) / (255 if full else 224)
    kr, kb = (0.2627, 0.0593) if wide else (0.2126, 0.0722)
    r = y + 2 * (1 - kr) * v
    b = y + 2 * (1 - kb) * u
    g = (y - kr * r - kb * b) / (1 - kr - kb)

    def inverse(c):
        c = np.clip(c, 0, 1)
        if trc == 16:
            z = c ** (32 / 2523)
            return 10000 * (
                np.maximum(z - 3424 / 4096, 0) / (2413 / 128 - 2392 / 128 * z)
            ) ** (16384 / 2610)
        return np.where(
            c <= 0.5,
            c * c / 3,
            (np.exp((c - 0.55991073) / 0.17883277) + 0.28466892) / 12,
        )

    r, g, b = map(inverse, (r, g, b))
    lum = kr * r + (1 - kr - kb) * g + kb * b
    if trc == 18:
        factor = 1000 * lum**0.2
        r, g, b, lum = r * factor, g * factor, b * factor, lum * factor
    if wide:
        r, g, b = (
            1.66049 * r - 0.58764 * g - 0.07285 * b,
            -0.12455 * r + 1.1329 * g - 0.00835 * b,
            -0.01815 * r - 0.10058 * g + 1.11873 * b,
        )
    level = lum / 130
    tone = np.where(level <= 0.5, level, 1 - 0.5 * np.exp(1 - 2 * level))
    gain = tone / np.maximum(lum, 1e-8)

    def encode(c):
        c = np.clip(c * gain, 0, 1)
        return np.where(c < 0.018, 4.5 * c, 1.099 * c**0.45 - 0.099)

    r, g, b = map(encode, (r, g, b))
    l = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (16 + 219 * l, 128 + 112 * (b - l) / 0.9278, 128 + 112 * (r - l) / 0.7874)


def byteval(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def color_params(frame, vs):
    trc = hdr_type(frame, vs)
    full = (frame.color_range or vs.codec_context.color_range) == 2
    wide = frame.colorspace != 1 and frame.color_primaries != 1
    return trc, full, wide


class SDRMap:
    """Precompute once per video. The neutral row is also used in analysis."""

    def __init__(self, params):
        self.lut = np.empty((256, 256, 256, 3), np.uint8)
        y = np.arange(256, dtype=np.float32)[None, None, :]
        cr = np.arange(256, dtype=np.float32)[None, :, None]
        for k in range(0, 256, 4):
            cb = np.arange(k, k + 4, dtype=np.float32)[:, None, None]
            for j, channel in enumerate(map_sdr(y, cb, cr, *params)):
                self.lut[k : k + 4, :, :, j] = byteval(channel)
        self.lut = self.lut.reshape(-1, 3)

    def apply(self, frame):
        y, u, v = [plane(p) for p in frame.planes]
        base = (u.astype(np.int32) << 16) + (v.astype(np.int32) << 8)
        avg = cv.resize(y, (u.shape[1], u.shape[0]), interpolation=cv.INTER_AREA)
        uv = self.lut[base + avg, 1:]
        for row in range(2):
            for col in range(2):
                part = y[row::2, col::2]
                part[:] = self.lut[base + part, 0]
        u[:], v[:] = uv[:, :, 0], uv[:, :, 1]
        frame.color_range = 1
        frame.color_primaries = frame.color_trc = frame.colorspace = 1


def scaled_frame(frame, path, ow, oh, *, square=False):
    turns = orient(frame)
    frame = normal(frame)
    x, y, s = map(float, path)
    out = av.VideoFrame(ow, oh, "yuv420p")
    # Crop directly on Y, U, V. Map display coordinates back to sensor coordinates.
    for source, target in zip(frame.planes, out.planes):
        a = plane(source)
        b = plane(target)
        H, W = a.shape
        h, w = b.shape
        px, py = [(x, y), (1 - y, x), (1 - x, 1 - y), (y, 1 - x)][turns]
        cx, cy = px * W - 0.5, py * H - 0.5
        sx, sy = W * s / (h if turns % 2 else w), H * s / (w if turns % 2 else h)
        if square:
            # Pose inference only. Sample equal source distances along both axes.
            sx = sy = min(W, H) * s / w
        mat = np.array(
            [
                [[sx, 0], [0, sy]],
                [[0, -sx], [sy, 0]],
                [[-sx, 0], [0, -sy]],
                [[0, sx], [-sy, 0]],
            ]
        )[turns]
        offset = [cx, cy] - mat @ np.array([(w - 1) / 2, (h - 1) / 2])
        cv.warpAffine(
            a,
            np.column_stack((mat, offset)),
            (w, h),
            dst=b,
            flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
    out.pts = frame.pts
    out.time_base = frame.time_base
    return out


def video_stream(src):
    stream = src.streams.video[0]
    stream.thread_type = "AUTO"
    stream.thread_count = 5
    return stream


def estimate(stream, clip):
    if clip is None:
        return stream.frames or "?"
    start, end = clip
    frames = stream.frames
    rate = float(stream.average_rate or stream.guessed_rate or 30)
    if np.isfinite(end):
        return max(1, round(rate * (end - start)))
    return max(1, frames - round(rate * start)) if frames else "?"


def bounds(src, stream, clip):
    if clip is None:
        return -float("inf"), float("inf")
    start, end = clip
    if not (0 <= start < end):
        raise ValueError("Invalid start or end time.")
    origin = float((stream.start_time or 0) * stream.time_base)
    lo, hi = origin + start, origin + end
    if start > 0.5:
        try:
            src.seek(
                int((lo - 0.25) / float(stream.time_base)), stream=stream, backward=True
            )
        except (av.error.FFmpegError, ValueError):
            pass
    return lo - 1.0e-6, hi - 1.0e-6


def selected_frames(src, stream, clip=None):
    lo, hi = bounds(src, stream, clip)
    for f in src.decode(stream):
        if clip is not None:
            if f.time is None:
                raise ValueError("Missing video timestamps for clip.")
            if f.time < lo:
                continue
            if f.time >= hi:
                break
        yield f


def render(srcfile, dest, track, short=1080, overlay=None, clip=None):
    with (
        av.open(str(srcfile)) as src,
        av.open(
            str(dest), "w", format="mp4", options={"movflags": "+faststart"}
        ) as sink,
    ):
        vs = video_stream(src)
        audio = src.streams.audio[0] if src.streams.audio else None
        streams = [vs]
        if audio is not None:
            if audio.codec_context.name not in ("aac", "mp3", "alac", "ac3"):
                raise ValueError(
                    "Audio codec unsupported for MP4 copy. Convert audio to AAC first."
                )
            ao = sink.add_stream_from_template(audio)
            streams.append(audio)
        lo, hi = bounds(src, vs, clip)
        pending = []
        shift = 0.0

        def mux_audio(p):
            if clip is not None:
                timestamp = float((p.pts if p.pts is not None else p.dts) * p.time_base)
                if timestamp < shift - 1.0e-6 or timestamp >= hi:
                    return
                amount = round(shift / p.time_base)
                p.dts -= amount
                if p.pts is not None:
                    p.pts -= amount
            p.stream = ao
            sink.mux(p)

        index = 0
        for packet in src.demux(streams):
            if (
                clip is not None
                and index >= len(track)
                and packet.dts is not None
                and float(packet.dts * packet.time_base) > hi + 0.25
            ):
                break
            if packet.stream == audio:
                if packet.dts is not None:
                    if (
                        clip
                        and packet.pts is not None
                        and float(packet.pts * packet.time_base) < lo
                    ):
                        continue
                    if index:
                        mux_audio(packet)
                    else:
                        pending.append(packet)
                continue
            if clip and index >= len(track):
                continue
            for fr in packet.decode():
                if clip:
                    if fr.time < lo or fr.time >= hi:
                        continue
                    if index == 0:
                        shift = fr.pts * fr.time_base
                    fr.pts -= round(shift / fr.time_base)
                if index == 0:
                    w, h = fr.width, fr.height
                    if orient(fr) % 2:
                        w, h = h, w
                    scale = min(1.0, short / min(w, h))
                    ow, oh = [round(v * scale / 2) * 2 for v in (w, h)]
                    vo = sink.add_stream(
                        "libx264",
                        rate=vs.guessed_rate or vs.average_rate or Fraction(30),
                    )
                    vo.width, vo.height, vo.pix_fmt = ow, oh, "yuv420p"
                    vo.time_base = vo.codec_context.time_base = vs.time_base
                    vo.codec_context.thread_count = 5
                    vo.options = {"preset": "veryfast", "crf": "17"}
                    for attr in (
                        "color_range",
                        "colorspace",
                        "color_trc",
                        "color_primaries",
                    ):
                        setattr(vo.codec_context, attr, getattr(vs.codec_context, attr))
                    params = color_params(fr, vs)
                    mapper = SDRMap(params) if params[0] else None
                    if mapper:
                        vo.codec_context.color_range = 1
                        vo.codec_context.color_primaries = (
                            vo.codec_context.color_trc
                        ) = vo.codec_context.colorspace = 1
                    sink.start_encoding()
                    for old in pending:
                        mux_audio(old)
                    pending.clear()
                out = scaled_frame(fr, track[index], ow, oh)
                if mapper:
                    mapper.apply(out)
                if overlay is not None:
                    # The renderer uses BT.709 YUV conversion to avoid tinting the footage.
                    from av.video.reformatter import VideoReformatter

                    if index == 0:
                        decode_rgb, encode_rgb = VideoReformatter(), VideoReformatter()
                        space = (
                            "ITU709" if vo.codec_context.colorspace == 1 else "ITU601"
                        )
                        rng = "JPEG" if vo.codec_context.color_range == 2 else "MPEG"
                    rgb = decode_rgb.reformat(
                        out, format="rgb24", src_colorspace=space, src_color_range=rng
                    ).to_ndarray()
                    painted = av.VideoFrame.from_ndarray(
                        overlay(rgb, index), format="rgb24"
                    )
                    converted = encode_rgb.reformat(
                        painted,
                        format="yuv420p",
                        dst_colorspace=space,
                        dst_color_range=rng,
                    )
                    converted.pts = out.pts
                    converted.time_base = out.time_base
                    out = converted
                for pkt in vo.encode(out):
                    sink.mux(pkt)
                index += 1
                if index % 120 == 0:
                    print(f"Export {index}/{len(track)}", flush=True)
        if index != len(track):
            raise ValueError("Video frame count changed.")
        for pkt in vo.encode():
            sink.mux(pkt)
