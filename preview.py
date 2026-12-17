"""Source preview with a single background decoder. Tk calls stay on the UI thread."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import time
import av
import numpy as np
from PIL import Image, ImageTk
from media import orient, normal, color_params, SDRMap, video_stream


def clock(t):
    m, ms = divmod(round(t * 1000), 60000)
    return f"{m:02d}:{ms / 1000:06.3f}"


class Decoder:
    def __init__(self, path):
        self.src = av.open(str(path))
        self.vs = v = video_stream(self.src)
        self.origin = float((v.start_time or 0) * v.time_base)
        self.fps = float(v.average_rate or v.guessed_rate or 30)
        self.duration = (
            float(v.duration * v.time_base)
            if v.duration
            else (self.src.duration or 0) / 1e6
        )
        if not self.duration:
            self.duration = v.frames / self.fps
        if not self.duration:
            self.src.close()
            raise ValueError("无法读取视频时长")
        self.current = None
        self.at = -1.0
        self.mapper = None
        self.checked = False
        self.iterator = None

    def read(self, t):
        t = max(0.0, min(t, self.duration - 0.55 / self.fps))
        if self.current is None or t < self.at - 0.0001 or t > self.at + 0.50:
            if t > 0.4 or self.current is not None:
                self.src.seek(
                    int((self.origin + max(0, t - 0.07)) / float(self.vs.time_base)),
                    stream=self.vs,
                    backward=True,
                )
            self.iterator = self.src.decode(self.vs)
            self.current = None
        if self.current is None or t > self.at + 0.0001:
            for fr in self.iterator:
                self.current = fr
                self.at = max(0.0, float(fr.time or 0.0) - self.origin)
                if self.at >= t - 0.0001:
                    break
        f = self.current
        if f is None:
            raise ValueError("无法读取该帧")
        if not self.checked:
            params = color_params(f, self.vs)
            self.mapper = SDRMap(params) if params[0] else None
            self.checked = True
        ratio = min(1.0, 800 / max(f.width, f.height))
        small = normal(f).reformat(
            width=max(2, round(f.width * ratio / 2) * 2),
            height=max(2, round(f.height * ratio / 2) * 2),
            format="yuv420p",
        )
        if self.mapper:
            if small is f:
                small = av.VideoFrame.from_ndarray(
                    small.to_ndarray(format="yuv420p"), format="yuv420p"
                )
            self.mapper.apply(small)
        return self.at, Image.fromarray(
            np.rot90(small.to_ndarray(format="rgb24"), orient(f))
        )

    def close(self):
        self.iterator = None
        self.current = None
        self.src.close()


class Preview:
    def __init__(self, parent):
        from windows import FG, QUIET, CYAN, GOLD, BG, button, label, frame

        self.root = parent.winfo_toplevel()
        self.cyan, self.gold = CYAN, GOLD
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.decoder = self.future = self.path = self.image = None
        self.playing = False
        self.at = self.start = self.end = 0.0
        self.want = None
        self.seq = 0
        header = frame(parent)
        label(header, "原片预览", 11, FG, True).pack(side="left")
        label(header, "静音  /  导出保留原声", 9, QUIET).pack(side="right")
        self.view = tk.Canvas(
            parent, width=408, height=242, bg="#060D14", highlightthickness=0
        )
        self.view.pack(fill="both", expand=True)
        self.view.bind("<Configure>", lambda e: self.paint())
        self.view.bind("<Button-1>", lambda e: self.toggle())
        self.bar = tk.Canvas(
            parent, width=390, height=32, bg=BG, highlightthickness=0, cursor="hand2"
        )
        self.bar.pack(fill="x")
        for event in ("<Button-1>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.bar.bind(event, self.scrub)
        self.bar.bind("<Configure>", lambda e: self.line())
        row = frame(parent)
        self.play = button(row, "播放", self.toggle, True)
        self.play.pack(side="left")
        for delta, txt in [(-1, "− 帧"), (1, "+ 帧")]:
            button(row, txt, lambda d=delta: self.step(d)).pack(side="left", padx=2)
        self.time = label(row, "未加载", 9, FG)
        self.time.pack(side="right")
        row = frame(parent)
        for k, txt in enumerate(["设为起点", "设为终点", "恢复全片"]):
            button(row, txt, lambda k=k: self.mark(k)).pack(
                side="left", expand=True, fill="x", padx=2
            )
        self.range = label(parent, "拖动时间轴选段", 9, CYAN)
        self.range.pack(pady=3)
        self.root.after(22, self.tick)

    def load(self, path):
        self.pause()
        self.seq += 1
        self.path = self.image = None
        self.want = None
        if self.decoder:
            self.pool.submit(self.decoder.close)
            self.decoder = None
        try:
            d = Decoder(path)
        except Exception as e:
            self.paint()
            messagebox.showerror("预览", str(e), parent=self.root)
            return False
        self.decoder = d
        self.path = Path(path).resolve()
        self.at = self.start = 0.0
        self.end = d.duration
        self.request(0.0)
        self.line()
        return True

    def paint(self):
        v = self.view
        v.delete("all")
        w, h = v.winfo_width(), v.winfo_height()
        if self.image is None:
            v.create_text(w // 2, h // 2, text="选择原片后在这里预览", fill="#AFBBC9")
            return
        pic = self.image.copy()
        pic.thumbnail((max(1, w), max(1, h)), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(pic)
        v.create_image(w // 2, h // 2, image=self.photo)

    def line(self):
        b = self.bar
        b.delete("all")
        if not self.decoder:
            return
        seconds = self.decoder.duration

        def x(t):
            return 8 + (b.winfo_width() - 16) * t / seconds

        b.create_line(x(0), 16, x(seconds), 16, width=6, fill="#364655")
        b.create_line(x(self.start), 16, x(self.end), 16, width=6, fill=self.cyan)
        for t in [self.start, self.end]:
            b.create_line(x(t), 6, x(t), 26, width=3, fill=self.cyan)
        b.create_oval(
            x(self.at) - 6, 10, x(self.at) + 6, 22, fill=self.gold, outline=""
        )
        self.range.config(
            text=f"{clock(self.start)}   →   {clock(self.end)}     共 {self.end - self.start:.2f} 秒"
        )
        self.time.config(text=f"{clock(self.at)} / {clock(seconds)}")

    def pause(self):
        self.playing = False
        self.play.config(text="播放")

    def toggle(self):
        if not self.decoder:
            return
        if self.playing:
            self.pause()
            return
        t = self.at
        if t < self.start or t >= self.end - 0.55 / self.decoder.fps:
            t = self.start
        self.origin = time.monotonic() - t
        self.playing = True
        self.play.config(text="暂停")
        self.request(t)

    def request(self, t):
        self.want = t
        self.seq += 1

    def scrub(self, event):
        if self.decoder:
            self.pause()
            self.request(
                self.decoder.duration
                * (event.x - 8)
                / max(1, self.bar.winfo_width() - 16)
            )

    def step(self, d):
        if self.decoder:
            self.pause()
            # Aim slightly before the desired PTS to allow for rounded timestamps.
            self.request(self.at + (d - 0.14) / self.decoder.fps)

    def mark(self, k):
        if self.decoder is None:
            return
        self.pause()
        if k == 2:
            self.start, self.end = 0.0, self.decoder.duration
        elif self.want is not None or self.future is not None:
            token = self.seq
            self.root.after(40, lambda: self.mark(k) if self.seq == token else None)
            return
        elif k == 0 and self.at < self.end - 0.0001:
            self.start = self.at
        elif k == 1 and self.at > self.start + 0.0001:
            self.end = self.at
        else:
            messagebox.showinfo("选段", "终点必须晚于起点。", parent=self.root)
        self.line()

    def tick(self):
        if self.future and self.future.done():
            job, self.future = self.future, None
            if self.running == self.seq:
                try:
                    self.at, self.image = job.result()
                    self.paint()
                    self.line()
                except Exception as e:
                    self.pause()
                    self.time.config(text="无法预览")
                    messagebox.showerror("预览", str(e), parent=self.root)
        if self.decoder and self.future is None:
            if self.playing and self.want is None:
                t = time.monotonic() - self.origin
                if t >= self.end:
                    self.pause()
                    self.request(self.end - 1 / self.decoder.fps)
                elif t > self.at + 0.016:
                    self.request(t)
            if self.want is not None:
                self.running = self.seq
                self.future = self.pool.submit(self.decoder.read, self.want)
                self.want = None
        self.root.after(26, self.tick)

    def close(self):
        self.pause()
        if self.decoder:
            self.pool.submit(self.decoder.close)
        self.pool.shutdown(wait=False)
