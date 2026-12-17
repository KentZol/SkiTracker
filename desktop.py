"""Entry point for pythonw.exe, including startup error reporting."""

import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    try:
        if sys.stdout is None or sys.stderr is None:
            sys.stdout = sys.stderr = open(
                Path(__file__).with_name("desktop.log"),
                "w",
                encoding="utf-8",
                buffering=1,
            )
        from tracker import main

        main()
    except Exception:
        from tkinter import messagebox

        messagebox.showerror("SkiTracker", traceback.format_exc()[-1350:])
        raise
