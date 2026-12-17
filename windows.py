"""Desktop controls. Tk is bundled with the standard Windows Python installer."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from pathlib import Path
from engine import select, camera, PRESETS

BG = "#0D1722"
CARD = "#182735"
FG = "#F2F6F9"
QUIET = "#AFBBC9"
CYAN = "#59E2D1"
GOLD = "#F5C761"
FONT = "Microsoft YaHei UI"


def window(title):
    root = tk.Tk()
    root.title(title)
    root.configure(bg=BG)
    root.option_add("*Font", (FONT, 10))
    root.option_add("*TCombobox*Listbox.font", (FONT, 10))
    return root


def label(parent, s, size=10, color=FG, bold=False, **kw):
    return tk.Label(
        parent,
        text=s,
        font=(FONT, size, "bold" if bold else "normal"),
        bg=parent.cget("bg"),
        fg=color,
        **kw,
    )


def button(parent, s, cmd, primary=False):
    return tk.Button(
        parent,
        text=s,
        command=cmd,
        bg=CYAN if primary else "#2B4052",
        fg=BG if primary else FG,
        activebackground=GOLD,
        activeforeground=BG,
        padx=12,
        pady=6,
        bd=0,
        relief="flat",
        cursor="hand2",
        font=(FONT, 10, "bold"),
    )


def frame(parent, bg=BG):
    row = tk.Frame(parent, bg=bg)
    row.pack(fill="x", pady=3)
    return row


def configure(cfg):
    root = window("SkiTracker    /    V2.3")
    from preview import Preview

    editor = tk.Frame(root, bg=BG)
    editor.pack(fill="both", expand=True)
    sidebar = tk.Frame(editor, bg=BG, padx=14, pady=10)
    sidebar.pack(side="left", fill="both", expand=True)
    player = Preview(sidebar)
    settings = tk.Frame(editor, bg=BG)
    settings.pack(side="right", fill="y", before=sidebar)
    scroll = ttk.Scrollbar(settings, orient="vertical")
    pane = tk.Canvas(
        settings, bg=BG, highlightthickness=0, yscrollcommand=scroll.set, height=500
    )
    scroll.configure(command=pane.yview)
    scroll.pack(side="right", fill="y")
    pane.pack(side="left", fill="both", expand=True)
    body = tk.Frame(pane, bg=BG, padx=12, pady=8)
    pane.create_window(0, 0, anchor="nw", window=body)

    def fit(event):
        pane.configure(
            scrollregion=pane.bbox("all"), width=event.width, height=event.height
        )

    body.bind("<Configure>", fit)

    def wheel(event):
        if pane.winfo_ismapped() and body.winfo_height() > pane.winfo_height():
            pane.yview_scroll(-int(event.delta / 120), "units")

    root.bind("<MouseWheel>", wheel)
    header = frame(body)
    label(header, "SKI  /  TRACKER", 18, FG, True).pack(side="left")
    label(header, "V2.3     •     LOCAL POSE", 9, CYAN, True).pack(side="right")
    src = tk.StringVar(value=str(cfg.input or ""))

    def browse():
        name = filedialog.askopenfilename(
            parent=root,
            title="选择滑雪视频",
            filetypes=[
                ("Video", "*.mp4 *.mov *.mkv *.m4v *.MP4 *.MOV"),
                ("All", "*.*"),
            ],
        )
        if name:
            src.set(name)
            player.load(Path(name))

    row = frame(body)
    tk.Entry(
        row,
        textvariable=src,
        bg=CARD,
        fg=FG,
        insertbackground=FG,
        width=48,
        relief="flat",
        font=(FONT, 10),
    ).pack(side="left", fill="both", expand=True, ipady=6)
    button(row, "选择视频", browse).pack(side="left", padx=(7, 0))
    label(body, "01     导出版本", 10, CYAN, True).pack(anchor="w", pady=(8, 3))
    mode = tk.StringVar(value=cfg.mode)
    row = frame(body)
    for key, caption in [
        ("follow", "纯跟拍"),
        ("skeleton", "骨骼跟拍"),
        ("analysis", "完整分析"),
        ("all", "全部导出"),
    ]:
        tk.Radiobutton(
            row,
            text=caption,
            variable=mode,
            value=key,
            indicatoron=False,
            bg=CARD,
            fg=FG,
            selectcolor="#146D6C",
            activebackground="#146D6C",
            activeforeground=FG,
            bd=0,
            padx=8,
            pady=7,
            cursor="hand2",
        ).pack(side="left", fill="x", expand=True, padx=2)
    label(body, "02     镜头距离  /  人物目标高度", 10, CYAN, True).pack(
        anchor="w", pady=(9, 2)
    )
    row = frame(body)
    fill = tk.IntVar(value=round(100 * (cfg.fill or PRESETS[cfg.preset])))
    for key, caption in [
        ("wide", "远  22%"),
        ("normal", "标准  26%"),
        ("close", "近  35%"),
    ]:
        button(row, caption, lambda k=key: fill.set(round(PRESETS[k] * 100))).pack(
            side="left", padx=2
        )
    tk.Scale(
        row,
        variable=fill,
        from_=12,
        to=55,
        orient="horizontal",
        length=176,
        fg=FG,
        bg=BG,
        troughcolor=CARD,
        highlightthickness=0,
        activebackground=CYAN,
        bd=0,
    ).pack(side="right", expand=True, fill="x")
    label(body, "03     处理设置", 10, CYAN, True).pack(anchor="w", pady=(9, 2))
    row = frame(body)

    def menu(title, options, idx):
        f = tk.Frame(row, bg=BG)
        f.pack(side="left", expand=True, fill="x", padx=3)
        label(f, title, 9, QUIET).pack(anchor="w")
        entry = ttk.Combobox(f, values=options, state="readonly", width=13)
        entry.current(idx)
        entry.pack(fill="x", ipady=3)
        return entry

    size = menu(
        "识别尺寸",
        ["480 · 快速", "640 · 标准", "960 · 远景", "1280 · 精细"],
        [480, 640, 960, 1280].index(cfg.size),
    )
    device = menu(
        "推理设备",
        ["自动", "CPU", "NVIDIA CUDA"],
        ["auto", "cpu", "0"].index(cfg.device),
    )
    short = menu(
        "导出短边上限",
        ["540", "720", "1080", "1440", "2160"],
        [540, 720, 1080, 1440, 2160].index(cfg.short),
    )
    row = frame(body)
    label(row, "跟拍方式", 10, FG, True).pack(side="left", padx=4)
    tracker = ttk.Combobox(
        row,
        values=["自动 · 雪地优先", "V1 雪地锁定", "V2 人体追踪"],
        state="readonly",
        width=19,
    )
    tracker.current(["auto", "snow", "pose"].index(cfg.tracker))
    tracker.pack(side="left", padx=6)
    label(row, "骨骼", 10, FG, True).pack(side="left", padx=4)
    quality = ttk.Combobox(
        row,
        values=["快速 · N", "增强 · S", "精细 · M 双检"],
        state="readonly",
        width=15,
    )
    quality.current(["fast", "balanced", "fine"].index(cfg.quality))
    quality.pack(side="left", padx=4)
    opts = {}
    for pair in [
        [("shins", "底图改为左右小腿倾角")],
        [("review", "分析后选人、补框和预览"), ("csv", "导出逐帧和逐弯 CSV")],
        [("trail", "重心估计轨迹（骨骼 / 分析）"), ("angles", "骨骼版标注髋、膝角")],
    ]:
        row = frame(body)
        for key, title in pair:
            var = tk.BooleanVar(value=getattr(cfg, key))
            opts[key] = var
            tk.Checkbutton(
                row,
                text=title,
                variable=var,
                bg=BG,
                fg=FG,
                activeforeground=CYAN,
                activebackground=BG,
                selectcolor=CARD,
                anchor="w",
                width=24,
                bd=0,
            ).pack(side="left", expand=True, fill="x")
    label(
        body, "近似二维投影  ·  遮挡时留空  ·  结果保存到原片旁的新文件夹", 9, QUIET
    ).pack(anchor="w", pady=5)

    def go():
        p = Path(src.get().strip().strip('"'))
        if not p.is_file():
            messagebox.showinfo("SkiTracker", "请先选择视频。")
            return
        cfg.quality = ["fast", "balanced", "fine"][quality.current()]
        cfg.tracker = ["auto", "snow", "pose"][tracker.current()]
        cfg.input = p
        cfg.mode = mode.get()
        cfg.fill = fill.get() / 100
        cfg.size = [480, 640, 960, 1280][size.current()]
        cfg.device = ["auto", "cpu", "0"][device.current()]
        cfg.short = int(short.get())
        for key, var in opts.items():
            setattr(cfg, key, var.get())
        if player.path != p.resolve():
            player.load(p)
            return
        player.pause()
        cfg.start, cfg.end = player.start, player.end
        if not cfg.start and abs(cfg.end - player.decoder.duration) < 1.0e-6:
            cfg.end = float("inf")
        try:
            launch()
        except Exception as exc:
            messagebox.showerror("启动失败", str(exc), parent=root)

    active = []

    def exit_ui():
        if active and active[0].poll() is None:
            if not messagebox.askyesno(
                "退出",
                "正在分析，确定中止任务并退出？未完成的临时文件可能需要手动清理。",
                parent=root,
            ):
                return
            active[0].terminate()
        player.close()
        root.destroy()

    def launch():
        import subprocess, os, sys, threading, queue

        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")
        args = [
            str(exe),
            "-u",
            str(Path(__file__).with_name("tracker.py")),
            str(cfg.input.resolve()),
        ]
        for key in (
            "mode",
            "tracker",
            "threshold",
            "quality",
            "fill",
            "size",
            "device",
            "short",
            "conf",
            "start",
            "end",
            "output",
            "zoom",
        ):
            val = getattr(cfg, key)
            if val is not None:
                args.extend(["--" + key, str(val)])
        for key in ("csv", "trail", "angles", "shins"):
            args.append("--" + ("" if getattr(cfg, key) else "no-") + key)
        if cfg.review:
            args.append("--review")
        job = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        active[:] = [job]
        messages = queue.Queue()

        def read():
            for text in job.stdout:
                messages.put(text.rstrip())
            messages.put(job.wait())

        threading.Thread(target=read, daemon=True).start()
        editor.pack_forget()
        board = tk.Frame(root, bg=BG, padx=28, pady=24)
        board.pack(fill="both", expand=True)
        title = label(board, "正在分析选段", 17, CYAN, True)
        title.pack(anchor="w")
        label(board, player.range.cget("text"), 10, FG).pack(anchor="w", pady=8)
        meter = ttk.Progressbar(board, mode="indeterminate")
        meter.pack(fill="x")
        meter.start(12)
        log = tk.Text(
            board,
            width=68,
            height=12,
            bg=CARD,
            fg=FG,
            padx=12,
            pady=10,
            wrap="word",
            bd=0,
            state="disabled",
        )
        log.pack(fill="both", expand=True, pady=12)
        buttons = frame(board)
        saved = []

        def back():
            board.destroy()
            editor.pack(fill="both", expand=True)
            player.paint()

        def open_result():
            if sys.platform == "win32":
                os.startfile(saved[-1])
            else:
                subprocess.Popen(
                    ["open" if sys.platform == "darwin" else "xdg-open", saved[-1]]
                )

        def poll():
            while not messages.empty():
                line = messages.get()
                if isinstance(line, int):
                    meter.stop()
                    active.clear()
                    ok = not line and bool(saved)
                    meter.configure(mode="determinate", value=100 if ok else 0)
                    title.config(
                        text="导出完成"
                        if ok
                        else ("任务已取消" if not line else "分析未完成，请查看日志")
                    )
                    if ok:
                        button(buttons, "打开结果文件夹", open_result, True).pack(
                            side="left", padx=4
                        )
                    button(buttons, "返回选段", back).pack(side="left", padx=4)
                    button(buttons, "退出", exit_ui).pack(side="right", padx=4)
                    return
                if line.startswith("Saved: "):
                    saved.append(line[7:])
                log.config(state="normal")
                log.insert("end", line + "\n")
                log.see("end")
                log.config(state="disabled")
            root.after(100, poll)

        poll()

    button(body, "开始分析    →", go, True).pack(fill="x", pady=4)
    root.protocol("WM_DELETE_WINDOW", exit_ui)
    if cfg.input and cfg.input.is_file():
        root.after(80, lambda: player.load(cfg.input))
    root.update_idletasks()
    root.geometry(
        f"{min(root.winfo_screenwidth() - 42, max(1020, root.winfo_reqwidth()))}x{min(root.winfo_screenheight() - 100, max(620, root.winfo_reqheight() + 12))}"
    )
    root.lift()
    root.mainloop()


def review(s, cache, fill, zoom):
    from PIL import Image, ImageTk
    import io

    root = window("SkiTracker   /   选人及取景预览")
    body = tk.Frame(root, bg=BG, padx=10, pady=8)
    body.pack()
    scale = min(
        (root.winfo_screenwidth() - 100) / s.width,
        (root.winfo_screenheight() - 300) / s.height,
        1.0,
    )
    w, h = round(s.width * scale), round(s.height * scale)
    anchors = {}
    cuts = set(s.cuts)
    result = []
    label(body, "点击人物或拖框修正  ·  金色为导出范围  ·  青色为目标", 10, CYAN).pack(
        pady=3
    )
    canvas = tk.Canvas(
        body, bg="#080D13", width=w, height=h, highlightthickness=0, cursor="crosshair"
    )
    canvas.pack()
    status = label(body, "", 9, QUIET)
    status.pack()
    bar = tk.Scale(
        body,
        from_=0,
        to=len(s.frames) - 1,
        orient="horizontal",
        length=max(w, 540),
        showvalue=False,
        bg=BG,
        troughcolor=CARD,
        highlightthickness=0,
        activebackground=CYAN,
        bd=0,
    )
    bar.pack(fill="x")

    def at(*args):
        i = bar.get()
        cache.seek(s.thumbs[i])
        im = Image.open(io.BytesIO(cache.read(s.thumbs[i + 1] - s.thumbs[i]))).resize(
            (w, h)
        )
        canvas.photo = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=canvas.photo)

        def rect(box, color, width):
            x, y, u, v = box
            canvas.create_rectangle(
                (x - u / 2) * scale,
                (y - v / 2) * scale,
                (x + u / 2) * scale,
                (y + v / 2) * scale,
                outline=color,
                width=width,
            )

        for p in s.frames[i]:
            rect(p.box, "#A0ABBB", 1)
        if i in anchors:
            rect(anchors[i], CYAN, 3)
        elif chosen[i]:
            rect(chosen[i].box, CYAN, 2)
        x, y, z = path[i]
        rect((x * s.width, y * s.height, z * s.width, z * s.height), GOLD, 2)
        if i in cuts:
            canvas.create_text(12, 12, text="CUT", anchor="nw", fill=GOLD)
        status.config(
            text=f"{s.times[i]:.2f} s    /    {i + 1} of {len(path)}     •     {1 / z:.2f}×     •     {states[i]}     /     已选 {len(anchors)} 帧"
        )

    chosen = path = states = None

    def update():
        nonlocal chosen, path, states
        if hasattr(s, "snow"):
            from snow import solve

            chosen, path, states = solve(s, anchors, cuts, fill, zoom)
        else:
            chosen = select(s, anchors, cuts)
            path, states = camera(s, chosen, anchors, cuts, fill, zoom)
        at()

    def down(e):
        canvas.focus_set()
        canvas.start = (e.x, e.y)

    def move(e):
        canvas.delete("drag")
        canvas.create_rectangle(
            *canvas.start, e.x, e.y, outline=CYAN, width=2, tags="drag"
        )

    def up(e):
        i = bar.get()
        x0, y0 = canvas.start
        x1, y1 = np.clip([e.x, e.y], [0, 0], [w, h])
        if min(abs(x0 - x1), abs(y0 - y1)) < 6:
            candidates = [
                p
                for p in s.frames[i]
                if np.all(
                    np.abs(p.box[:2] * scale - [x0, y0]) <= p.box[2:] * scale / 2 + 4
                )
            ]
            if candidates:
                anchors[i] = min(
                    candidates,
                    key=lambda p: np.linalg.norm(p.box[:2] * scale - [x0, y0]),
                ).box.copy()
        else:
            anchors[i] = (
                np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), abs(x1 - x0), abs(y1 - y0)])
                / scale
            )
        update()

    def jump(step):
        bar.set(max(0, min(len(s.frames) - 1, bar.get() + step)))
        at()
        return "break"

    def toggle():
        if bar.get():
            cuts.symmetric_difference_update({bar.get()})
        update()

    def drop():
        anchors.pop(bar.get(), None)
        update()

    def finish():
        if not any(chosen) and not anchors:
            messagebox.showinfo("SkiTracker", "未识别到人物，请拖框标注目标。")
            return
        result.append((anchors, cuts))
        root.destroy()

    for k, step in [("Left", -1), ("Right", 1), ("Up", -10), ("Down", 10)]:
        root.bind("<" + k + ">", lambda e, j=step: jump(j))
    canvas.bind("<ButtonPress-1>", down)
    canvas.bind("<B1-Motion>", move)
    canvas.bind("<ButtonRelease-1>", up)
    row = frame(body)
    for txt, fun in [
        ("删除当前框", drop),
        ("切镜标记", toggle),
        ("取消", root.destroy),
        ("确认导出", finish),
    ]:
        button(row, txt, fun, fun == finish).pack(
            side="left", padx=3, expand=True, fill="x"
        )
    label(
        body, "← → 逐帧    ↑ ↓ 十帧    /    人物未检出时补框只引导镜头", 9, QUIET
    ).pack()
    update()
    bar.configure(command=at)
    root.lift()
    root.mainloop()
    if not result:
        raise SystemExit(0)
    return result[0]
