"""Первая настройка: докачивает модель и (для видеокарт NVIDIA) библиотеки CUDA, с окном и полосой загрузки.
В установщик они не входят, поэтому он маленький.
"""
import ctypes
import json
import os
import queue
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

MODEL_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
MODEL_MB = {"small": 484, "large-v3-turbo": 1620, "large-v3": 3090}
MODEL_TITLE = {"small": "Модель распознавания (лёгкая)", "large-v3-turbo": "Модель распознавания",
               "large-v3": "Точная модель для узбекского"}
CUDA_WHEELS = ["nvidia-cuda-nvrtc-cu12", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
CUDA_NEEDED = ("cublas64_12.dll", "cudnn64_9.dll")

BG, FG, DIM, ACCENT = "#17191b", "#f2f0ea", "#8b9096", "#3ecf8e"


def has_nvidia() -> bool:
    if os.environ.get("VT_FORCE_CPU"):
        return False
    try:
        ctypes.WinDLL("nvcuda.dll")
        return True
    except OSError:
        return False


def cuda_ready(cuda_dir: Path) -> bool:
    return all((cuda_dir / n).exists() for n in CUDA_NEEDED)


def _repo(name: str) -> str:
    from faster_whisper.utils import _MODELS
    return _MODELS.get(name, name)


def model_ready(name: str) -> bool:
    import huggingface_hub
    try:
        huggingface_hub.snapshot_download(_repo(name), allow_patterns=MODEL_PATTERNS, local_files_only=True)
        return True
    except Exception:
        return False


class Progress:
    """Общий счётчик байт для всех загрузок; окно читает его раз в 100 мс."""
    def __init__(self) -> None:
        self.label, self.done, self.total, self.started = "", 0, 1, time.time()
        self.cancel = False

    def step(self, label: str, total_bytes: int) -> None:
        self.label, self.done, self.total, self.started = label, 0, max(total_bytes, 1), time.time()

    def add(self, n: int) -> None:
        if self.cancel:
            raise InterruptedError("отменено")
        self.done += n


def download_model(name: str, pr: Progress) -> None:
    import huggingface_hub
    from tqdm.auto import tqdm

    class Bar(tqdm):   # ловим байты из загрузчика huggingface
        def __init__(self, *a, **k):
            k["disable"] = True
            super().__init__(*a, **k)
            self._count = k.get("unit") == "B" and str(k.get("desc", "")).startswith("Downloading")

        def update(self, n=1):
            if self._count:   # «Reconstructing» считает те же байты второй раз
                pr.add(n)
            return super().update(n)

    pr.step(MODEL_TITLE.get(name, name), MODEL_MB.get(name, 1500) * 1024 * 1024)
    huggingface_hub.snapshot_download(_repo(name), allow_patterns=MODEL_PATTERNS, tqdm_class=Bar)


def _wheel_url(pkg: str) -> tuple[str, int]:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=30) as r:
        releases = json.load(r)["releases"]
    def key(v: str) -> tuple:
        return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))
    for ver in sorted(releases, key=key, reverse=True):   # у свежих версий Windows-сборки может не быть
        for x in releases[ver]:
            if "win_amd64" in x["filename"] and not x.get("yanked"):
                return x["url"], x["size"]
    raise RuntimeError(f"нет сборки {pkg} для Windows")


def download_cuda(cuda_dir: Path, tmp_dir: Path, pr: Progress) -> None:
    cuda_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wheels = [(p, *_wheel_url(p)) for p in CUDA_WHEELS]
    pr.step("Ускорение на видеокарте", sum(w[2] for w in wheels))
    for pkg, url, size in wheels:
        part = tmp_dir / f"{pkg}.whl"
        have = part.stat().st_size if part.exists() else 0
        if have < size:   # докачка с места обрыва
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            pr.add(have)
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    pr.add(len(chunk))
        else:
            pr.add(size)
        with zipfile.ZipFile(part) as z:
            for m in z.namelist():
                if "/bin/" in m and m.endswith(".dll"):
                    (cuda_dir / Path(m).name).write_bytes(z.read(m))
        part.unlink()


def run_window(title: str, steps: list, icon: Path | None = None) -> bool:
    """steps — список (текст, функция(progress)). True — всё скачано, False — отменили."""
    import tkinter as tk
    from tkinter import ttk

    pr, q = Progress(), queue.Queue()
    root = tk.Tk()
    root.title(title)
    root.configure(bg=BG)
    root.geometry("460x210")
    root.resizable(False, False)
    if icon and icon.exists():
        try:
            root.iconbitmap(str(icon))
        except tk.TclError:
            pass
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure("V.Horizontal.TProgressbar", troughcolor="#2a2d30", background=ACCENT,
                 bordercolor=BG, lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
    head = tk.Label(root, text=title, bg=BG, fg=FG, font=("Segoe UI Semibold", 13), anchor="w")
    head.pack(fill="x", padx=24, pady=(22, 2))
    sub = tk.Label(root, text="Один раз докачиваем нужное. Окно закроется само.", bg=BG, fg=DIM,
                   font=("Segoe UI", 9), anchor="w")
    sub.pack(fill="x", padx=24)
    bar = ttk.Progressbar(root, style="V.Horizontal.TProgressbar", maximum=1000)
    bar.pack(fill="x", padx=24, pady=(22, 6))
    info = tk.Label(root, text="", bg=BG, fg=FG, font=("Segoe UI", 9), anchor="w")
    info.pack(fill="x", padx=24)
    btn = tk.Button(root, text="Отмена", bg="#2a2d30", fg=FG, relief="flat", activebackground="#3a3d40",
                    activeforeground=FG, padx=14, pady=4)
    btn.pack(anchor="e", padx=24, pady=14)
    result = {"ok": False}

    def worker() -> None:
        try:
            for text, fn in steps:
                q.put(("step", text))
                fn(pr)
            q.put(("done", None))
        except InterruptedError:
            q.put(("cancel", None))
        except Exception as e:
            q.put(("error", str(e)[:160]))

    def start() -> None:
        pr.cancel = False
        btn.configure(text="Отмена", command=cancel)
        threading.Thread(target=worker, daemon=True).start()

    def cancel() -> None:
        pr.cancel = True
        root.after(200, root.destroy)

    def tick() -> None:
        while not q.empty():
            kind, val = q.get()
            if kind == "done":
                result["ok"] = True
                root.destroy()
                return
            if kind == "cancel":
                root.destroy()
                return
            if kind == "error":
                info.configure(text=f"Не вышло: {val}", fg="#e5484d")
                btn.configure(text="Повторить", command=start)
        mb, tot = pr.done / 1048576, pr.total / 1048576
        speed = mb / max(time.time() - pr.started, 0.5)
        bar["value"] = min(pr.done / pr.total, 1) * 1000
        if pr.label and "Не вышло" not in info.cget("text"):
            info.configure(text=f"{pr.label}: {mb:,.0f} из {tot:,.0f} МБ · {speed:.1f} МБ/с".replace(",", " "), fg=FG)
        root.after(100, tick)

    root.protocol("WM_DELETE_WINDOW", cancel)
    start()
    tick()
    root.mainloop()
    return result["ok"]


def choose_gpu(icon: Path | None) -> bool:
    """Вопрос видеокарточникам: скачивать ли ускорение (+1,3 ГБ)."""
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    from tkinter import messagebox
    ok = messagebox.askyesno(
        "Voice Type",
        "Найдена видеокарта NVIDIA.\n\nУскорить распознавание на ней? Нужно скачать ещё около 1,3 ГБ, "
        "зато фразы распознаются в несколько раз быстрее и точнее.\n\nНет — будет работать на процессоре, "
        "с лёгкой моделью.")
    root.destroy()
    return ok
