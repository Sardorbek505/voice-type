"""Голосовой ввод (русский + узбекский): держишь горячую клавишу, говоришь, отпускаешь —
текст вставляется туда, где курсор. Whisper на видеокарте, полностью офлайн.
"""
import collections
import gc
import ctypes
import json
import logging
import os
import sys
import threading
import time
import wave
import winsound
from logging.handlers import RotatingFileHandler
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
ROOT = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent   # где лежит программа
# Данные (настройки, лог, модели) — в профиле: в папку установки писать нельзя
DATA = Path(os.environ.get("VT_DATA") or (Path(os.environ["LOCALAPPDATA"]) / "VoiceType" if FROZEN else ROOT))
DATA.mkdir(parents=True, exist_ok=True)
CUDA_DIR = DATA / "cuda"
os.environ.setdefault("HF_HOME", str(DATA / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

if FROZEN:   # av (декодер файлов, 65 МБ) нам не нужен: звук подаём массивом
    import types
    sys.modules.setdefault("av", types.ModuleType("av"))


def _add_cuda_dlls() -> None:
    """cuBLAS/cuDNN: у установленной программы лежат в DATA/cuda, при разработке — в pip-пакетах nvidia."""
    dirs = [CUDA_DIR] if CUDA_DIR.exists() else list((Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"))
    for d in dirs:
        os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


_add_cuda_dlls()

import keyboard  # noqa: E402
import numpy as np  # noqa: E402
import pyperclip  # noqa: E402
import pystray  # noqa: E402
import sounddevice as sd  # noqa: E402
import soxr  # noqa: E402
import first_run  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

DEFAULTS = {
    "hotkey": "right ctrl",     # держать и говорить
    "language": "auto",         # "auto" (русский/узбекский сам), "ru" или "uz"
    "model_ru": "auto",         # "auto": large-v3-turbo на видеокарте NVIDIA, small на процессоре
    "model_uz": "auto",         # "auto": large-v3 на видеокарте (точнее на узбекском), small на процессоре
    "use_gpu": None,            # None — спросить при первом запуске
    "mic_device": None,         # None = микрофон по умолчанию
    "sounds": True,
    "idle_unload_minutes": 3,   # столько минут молчания — модели выгружаются из видеопамяти (0 = не выгружать)
    "max_seconds": 120,         # дольше не пишем, чтобы не забыть отпустить клавишу
    "insert_mode": "type",      # "type" — печатать символами (работает везде), "paste" — через буфер Ctrl+V
    "tail_ms": 350,             # запись продолжается чуть после отпускания клавиши — последнее слово не режется
    "save_last": False,         # хранить последние 10 записей в папке last/ (только для разбора ошибок)
    "log_text": False,          # писать в лог сам текст (по умолчанию только длину)
    "vocabulary": ["Claude", "Claude Code", "GitHub", "Telegram", "WhatsApp", "Python", "TypeScript"],  # свои слова, которые Whisper должен знать
    "trailing_space": False,    # добавлять пробел после вставки
}
PROMPTS = {
    "ru": "Здравствуйте. Это обычный текст, с заглавными буквами, запятыми и точками.",
    "uz": "Assalomu alaykum. Bu oddiy matn, bosh harflar, vergul va nuqtalar bilan.",
}
def build_prompt(lang: str, cfg: dict) -> str:
    words = ", ".join(cfg["vocabulary"])
    return PROMPTS[lang] + (f" Термины: {words}." if lang == "ru" and words else "")


LANG_NAMES = {"auto": "Авто (рус/узб)", "ru": "Русский", "uz": "O'zbek"}
SAMPLE_RATE = 16000
BLOCK = 1600                    # 0.1 с
PRE_ROLL_BLOCKS = 6            # 0.6 с до нажатия — чтобы не терять первое слово
MIN_SECONDS = 0.3
MIN_RMS = 0.003                 # тише — это тишина
SHORT_FOR_DETECT = 1.5          # короче — язык не определяем, берём прошлый
# Фразы-галлюцинации Whisper на тишине и шуме
JUNK = {"продолжение следует", "спасибо за просмотр", "субтитры сделал dimatorzok",
        "субтитры подогнал «симон»", "thanks for watching", "thank you",
        "tomosha qilganingiz uchun rahmat"}

_handler = RotatingFileHandler(DATA / "voice_type.log", maxBytes=500_000, backupCount=1, encoding="utf-8")
_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
logger = logging.getLogger("vt")
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
log = logger.info


LOG_TEXT = False


def shown(text: str) -> str:
    """В лог попадает только длина, пока не включён log_text: речь — личные данные."""
    return repr(text) if LOG_TEXT else f"<{len(text)} симв.>"


def load_config() -> dict:
    path = DATA / "config.json"
    cfg = dict(DEFAULTS)
    if path.exists():
        try:
            cfg.update(json.loads(path.read_text(encoding="utf-8")))
        except Exception as e:
            log(f"config.json сломан ({e}), беру настройки по умолчанию")
    else:
        save_config(cfg)
    if cfg["language"] not in LANG_NAMES:
        cfg["language"] = "auto"
    global LOG_TEXT
    LOG_TEXT = bool(cfg["log_text"])
    return cfg


def save_config(cfg: dict) -> None:
    (DATA / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def single_instance() -> bool:
    """Второй запуск не нужен — иначе текст вставится дважды."""
    global _mutex
    _mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "voice-type-singleton")
    return ctypes.windll.kernel32.GetLastError() != 183


def beep(cfg: dict, freq: int, ms: int) -> None:
    if cfg["sounds"]:
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()


def make_icon(color: str) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((22, 8, 42, 36), radius=10, fill=color)
    d.arc((14, 20, 50, 48), 0, 180, fill=color, width=4)
    d.line((32, 48, 32, 58), fill=color, width=4)
    return img


def gpu_wanted(cfg: dict) -> bool:
    if not cfg["use_gpu"] or not first_run.has_nvidia():
        return False
    return first_run.cuda_ready(CUDA_DIR) or not FROZEN


def resolve_model(cfg: dict, key: str) -> str:
    if cfg[key] != "auto":
        return cfg[key]
    gpu = gpu_wanted(cfg)
    return ("large-v3-turbo" if key == "model_ru" else "large-v3") if gpu else "small"


def load_model(name: str, gpu: bool = True) -> WhisperModel:
    try:
        if not gpu:
            raise RuntimeError("видеокарта не выбрана")
        m = WhisperModel(name, device="cuda", compute_type="int8_float16")
        log(f"модель {name}: GPU")
    except Exception as e:  # нет CUDA или не хватило памяти — идём на процессор
        log(f"процессор ({e})")
        m = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=min(6, os.cpu_count() or 4))
    noise = (np.random.randn(SAMPLE_RATE * 2) * 0.05).astype(np.float32)
    for _ in range(2):   # прогрев вместе с VAD, иначе первая фраза тормозит
        list(m.transcribe(noise, language="ru", vad_filter=True)[0])
        m.detect_language(noise, vad_filter=False)
    return m


class _KeyInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort), ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_size_t)]


class _Input(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", _KeyInput), ("pad", ctypes.c_byte * 32)]   # pad: размер как у MOUSEINPUT
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _U)]


def type_text(text: str) -> None:
    """Печатает символы как клавиатура (Unicode) — работает в терминалах, чатах, везде, без буфера обмена."""
    units = text.encode("utf-16-le")
    codes = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
    for start in range(0, len(codes), 50):
        events = []
        for c in codes[start:start + 50]:
            for flags in (0x0004, 0x0004 | 0x0002):   # UNICODE нажатие, UNICODE отпускание
                ev = _Input(type=1)
                ev.ki = _KeyInput(0, c, flags, 0, 0)
                events.append(ev)
        arr = (_Input * len(events))(*events)
        if ctypes.windll.user32.SendInput(len(events), arr, ctypes.sizeof(_Input)) != len(events):
            raise OSError("SendInput не принял символы (окно от администратора?)")
        time.sleep(0.01)


def paste_text(text: str) -> None:
    """Вставка через буфер — надёжный способ для кириллицы. Старый текст в буфере возвращаем."""
    try:
        old = pyperclip.paste()
    except Exception:
        old = None
    pyperclip.copy(text)
    time.sleep(0.05)
    keyboard.send("ctrl+v")
    time.sleep(0.5)
    if old is not None:
        pyperclip.copy(old)


def prepare_audio(audio: np.ndarray) -> np.ndarray | None:
    """Тишину отбрасываем, тихий голос поднимаем до нормальной громкости."""
    if len(audio) < MIN_SECONDS * SAMPLE_RATE:
        return None
    if float(np.sqrt(np.mean(audio ** 2))) < MIN_RMS:
        return None
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio * min(0.8 / peak, 30.0)   # всегда доводим громкость до нормы
    pad = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([pad, audio, pad]).astype(np.float32)


def good_segments(segments) -> str:
    """Выкидываем куски, в которых Whisper сам не уверен (там обычно выдумка)."""
    parts = []
    for s in segments:
        if (s.no_speech_prob > 0.8 and s.avg_logprob < -1.0) or s.avg_logprob < -2.0:
            log(f"отброшено (не уверен): {shown(s.text.strip())} lp={s.avg_logprob:.2f} ns={s.no_speech_prob:.2f}")
            continue
        parts.append(s.text.strip())
    return " ".join(p for p in parts if p).strip()


class App:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.model: WhisperModel | None = None      # быстрая: русский + определение языка
        self.model_uz: WhisperModel | None = None   # точная: узбекский, грузится по требованию
        self.pre = collections.deque(maxlen=PRE_ROLL_BLOCKS)
        self.frames: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None
        self.recording = False
        self.busy = threading.Lock()   # одна расшифровка за раз: порядок текста не путается
        self.lock = threading.Lock()
        self.rec_started = 0.0
        self.last_use = time.time()
        self.load_lock = threading.Lock()
        self.last_lang = "ru"
        self.booted = False
        self.resampler = None
        self.stop_timer: threading.Timer | None = None
        self.hint = {"lang": None, "done": threading.Event()}
        self.icon = pystray.Icon("voice-type", make_icon("#888888"), "Голосовой ввод: загрузка…")

    # --- состояние ---
    def set_state(self, color: str, title: str) -> None:
        self.icon.icon = make_icon(color)
        self.icon.title = title

    def ready_title(self) -> str:
        return f"Готов — держи [{self.cfg['hotkey']}] и говори · {LANG_NAMES[self.cfg['language']]}"

    # --- микрофон: поток открыт всегда, поэтому первое слово не теряется ---
    def on_audio(self, indata, frames, t, status) -> None:
        block = indata[:, 0]
        if self.resampler is not None:
            block = self.resampler.resample_chunk(block)
        block = block.copy()
        if self.recording:
            self.frames.append(block)
        else:
            self.pre.append(block)

    def open_stream(self) -> bool:
        try:
            if self.stream is not None:
                self.stream.close()
            dev = self.cfg["mic_device"]
            native = int(sd.query_devices(dev, "input")["default_samplerate"])
            # пишем на родной частоте микрофона и сами переводим в 16 кГц — качественнее, чем это делает драйвер
            self.resampler = None if native == SAMPLE_RATE else soxr.ResampleStream(
                native, SAMPLE_RATE, 1, dtype="float32", quality="VHQ")
            self.stream = sd.InputStream(
                samplerate=native, channels=1, dtype="float32", blocksize=native // 10,
                device=dev, callback=self.on_audio)
            self.stream.start()
            return True
        except Exception as e:
            log(f"микрофон: {e}")
            self.stream = None
            return False

    def mic_alive(self) -> bool:
        return self.stream is not None and self.stream.active

    # --- запись ---
    def start_rec(self) -> None:
        with self.lock:
            if self.recording or not self.booted:
                return
            if not self.mic_alive() and not self.open_stream():   # микрофон отключали/менялся
                self.set_state("#d33", "Нет доступа к микрофону")
                return
            self.frames = list(self.pre)
            self.recording = True
            self.rec_started = time.time()
            self.hint = {"lang": None, "done": threading.Event()}
        self.last_use = time.time()
        self.set_state("#e5484d", "Слушаю…")
        beep(self.cfg, 880, 60)
        threading.Thread(target=self.ensure_loaded, daemon=True).start()  # проснётся, пока говоришь
        threading.Thread(target=self.watchdog, args=(self.rec_started,), daemon=True).start()
        threading.Thread(target=self.early_detect, args=(self.rec_started, self.hint), daemon=True).start()

    def early_detect(self, started: float, hint: dict) -> None:
        """Язык определяем по первым 2 секундам, пока ты ещё говоришь, — после отпускания не ждём."""
        try:
            if self.cfg["language"] != "auto":
                return
            self.ensure_loaded()
            snap = None
            while self.recording and self.rec_started == started:
                if len(self.frames) >= 20:
                    snap = np.concatenate(list(self.frames))
                    break
                time.sleep(0.05)
            if snap is not None:
                hint["lang"] = self.detect_lang(snap)
        except Exception as e:
            log(f"раннее определение языка не вышло: {e!r}")
        finally:
            hint["done"].set()

    def watchdog(self, started: float) -> None:
        """Если клавишу «заело» или забыли отпустить — останавливаем сами."""
        time.sleep(self.cfg["max_seconds"])
        if self.recording and self.rec_started == started:
            log("превышена максимальная длина записи")
            self.stop_rec()

    def stop_rec(self) -> None:
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            audio = np.concatenate(self.frames) if self.frames else np.zeros(0, dtype=np.float32)
            self.frames = []
            hint = self.hint
        beep(self.cfg, 520, 60)
        threading.Thread(target=self.transcribe, args=(audio, hint), daemon=True).start()

    # --- распознавание ---
    def ensure_loaded(self) -> None:
        with self.load_lock:
            if self.model is None:
                self.model = load_model(resolve_model(self.cfg, "model_ru"), gpu_wanted(self.cfg))

    def unload_if_idle(self) -> None:
        """Раз в полминуты: если давно не говорили — отдаём видеопамять."""
        minutes = self.cfg["idle_unload_minutes"]
        while minutes:
            time.sleep(30)
            idle = time.time() - self.last_use
            if idle < minutes * 60 or self.recording or self.model is None:
                continue
            if self.busy.acquire(blocking=False):
                try:
                    with self.load_lock:
                        self.model = self.model_uz = None
                    gc.collect()
                    log("модели выгружены (простой)")
                finally:
                    self.busy.release()

    def model_for(self, lang: str) -> WhisperModel:
        name = resolve_model(self.cfg, "model_uz")
        if lang != "uz" or name == resolve_model(self.cfg, "model_ru"):
            return self.model
        if self.model_uz is None:
            self.set_state("#f5a524", "Загружаю узбекскую модель…")
            try:
                self.ensure_files([name])
                self.model_uz = load_model(name, gpu_wanted(self.cfg))
            except Exception as e:
                log(f"узбекская модель не загрузилась ({e!r}), беру быструю")
                self.cfg["model_uz"] = self.cfg["model_ru"] = resolve_model(self.cfg, "model_ru")
                return self.model
        return self.model_uz

    def detect_lang(self, audio: np.ndarray) -> str:
        _, _, probs = self.model.detect_language(audio, vad_filter=True)
        p = dict(probs)
        lang = "uz" if p.get("uz", 0.0) > p.get("ru", 0.0) else "ru"
        log(f"язык: ru={p.get('ru', 0):.2f} uz={p.get('uz', 0):.2f} → {lang}")
        return lang

    def pick_language(self, audio: np.ndarray, hint: dict) -> str:
        mode = self.cfg["language"]
        if mode != "auto":
            return mode
        if len(audio) < SHORT_FOR_DETECT * SAMPLE_RATE:
            return self.last_lang       # на коротких фразах определение врёт
        hint["done"].wait(timeout=5)
        if hint["lang"]:
            return hint["lang"]
        try:
            return self.detect_lang(audio)
        except Exception as e:
            log(f"язык не определился ({e!r}), беру прошлый")
            return self.last_lang

    def save_debug(self, raw: np.ndarray) -> None:
        if not self.cfg["save_last"] or len(raw) == 0:
            return
        d = DATA / "last"
        d.mkdir(exist_ok=True)
        with wave.open(str(d / f"{time.strftime('%H%M%S')}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(raw, -1, 1) * 32767).astype(np.int16).tobytes())
        for old in sorted(d.glob("*.wav"))[:-10]:
            old.unlink()

    def transcribe(self, raw: np.ndarray, hint: dict) -> None:
        if len(raw):
            log(f"запись {len(raw) / SAMPLE_RATE:.1f}с rms={float(np.sqrt(np.mean(raw ** 2))):.4f} peak={float(np.max(np.abs(raw))):.3f}")
        self.save_debug(raw)
        audio = prepare_audio(raw)
        if audio is None:
            self.set_state("#3ecf8e", self.ready_title())
            return
        with self.busy:
            self.last_use = time.time()
            self.set_state("#f5a524", "Распознаю…")
            self.ensure_loaded()
            t0 = time.time()
            try:
                lang = self.pick_language(audio, hint)
                segments, _ = self.model_for(lang).transcribe(
                    audio, language=lang, beam_size=3 if gpu_wanted(self.cfg) else 1, temperature=0.0, vad_filter=True,
                    vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 700, "speech_pad_ms": 400},
                    condition_on_previous_text=False, initial_prompt=build_prompt(lang, self.cfg),
                    no_speech_threshold=0.6)
                text = good_segments(segments)
            except Exception as e:
                log(f"ошибка распознавания: {e!r}")
                self.set_state("#d33", "Ошибка, см. voice_type.log")
                return
            log(f"{time.time() - t0:.2f}с [{lang}]: {shown(text)}")
            if text and text.lower().strip(" .!?,") not in JUNK:
                self.last_lang = lang
                try:
                    out = text + (" " if self.cfg["trailing_space"] else "")
                    (paste_text if self.cfg["insert_mode"] == "paste" else type_text)(out)
                except Exception as e:
                    log(f"вставка не вышла: {e!r}")
                    self.set_state("#d33", "Вставка не вышла, см. voice_type.log")
                    return
            self.set_state("#3ecf8e", self.ready_title())

    # --- меню в трее ---
    def set_language(self, lang: str) -> None:
        self.cfg["language"] = lang
        save_config(self.cfg)
        if self.booted and not self.recording:
            self.set_state("#3ecf8e", self.ready_title())

    RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"

    def autostart_on(self) -> bool:
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, self.RUN_KEY) as k:
                winreg.QueryValueEx(k, "VoiceType")
            return True
        except OSError:
            return False

    def toggle_autostart(self) -> None:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, self.RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
            if self.autostart_on():
                winreg.DeleteValue(k, "VoiceType")
            else:
                cmd = f'"{sys.executable}"' if FROZEN else f'"{Path(sys.executable).with_name("pythonw.exe")}" "{ROOT / "voice_type.py"}"'
                winreg.SetValueEx(k, "VoiceType", 0, winreg.REG_SZ, cmd)

    def build_menu(self) -> pystray.Menu:
        def lang_item(code: str) -> pystray.MenuItem:
            return pystray.MenuItem(LANG_NAMES[code], lambda: self.set_language(code),
                                    checked=lambda i: self.cfg["language"] == code, radio=True)
        return pystray.Menu(
            *[lang_item(c) for c in LANG_NAMES],
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Запускать вместе с Windows", lambda: self.toggle_autostart(),
                             checked=lambda i: self.autostart_on()),
            pystray.MenuItem("Выход", lambda: self.icon.stop()),
        )

    # --- запуск ---
    def ensure_files(self, models: list[str]) -> bool:
        """Докачиваем недостающее (модели, CUDA) с окном прогресса. False — пользователь отменил."""
        steps = []
        if gpu_missing := (self.cfg["use_gpu"] and first_run.has_nvidia() and FROZEN
                           and not first_run.cuda_ready(CUDA_DIR)):
            steps.append(("видеокарта", lambda pr: first_run.download_cuda(CUDA_DIR, DATA / "dl", pr)))
        for m in models:
            if not first_run.model_ready(m):
                steps.append((m, lambda pr, m=m: first_run.download_model(m, pr)))
        if not steps:
            return True
        ok = first_run.run_window("Voice Type: первая настройка", steps, ROOT / "icon.ico")
        if ok and gpu_missing:
            _add_cuda_dlls()
        return ok

    def boot(self) -> None:
        try:
            if self.cfg["use_gpu"] is None:   # первый запуск
                self.cfg["use_gpu"] = first_run.has_nvidia() and first_run.choose_gpu(ROOT / "icon.ico")
                save_config(self.cfg)
            if not self.ensure_files([resolve_model(self.cfg, "model_ru")]):
                self.icon.stop()
                return
            self.ensure_loaded()
        except Exception as e:
            log(f"не загрузилась модель: {e!r}")
            self.set_state("#d33", "Модель не загрузилась, см. voice_type.log")
            return
        if not self.open_stream():
            self.set_state("#d33", "Нет доступа к микрофону")
        self.booted = True
        hk = self.cfg["hotkey"]
        def on_key(e) -> None:   # по имени, а не по скан-коду: иначе левый Ctrl срабатывает как правый
            if e.name != hk:
                return
            if self.stop_timer:
                self.stop_timer.cancel()
                self.stop_timer = None
            if e.event_type == "down":
                self.start_rec()
            else:   # даём дописаться хвосту последнего слова
                self.stop_timer = threading.Timer(self.cfg["tail_ms"] / 1000, self.stop_rec)
                self.stop_timer.start()
        keyboard.hook(on_key)
        if self.mic_alive():
            self.set_state("#3ecf8e", self.ready_title())
        beep(self.cfg, 660, 120)
        log("готов")
        threading.Thread(target=self.unload_if_idle, daemon=True).start()

    def run(self) -> None:
        self.icon.menu = self.build_menu()
        threading.Thread(target=self.boot, daemon=True).start()
        self.icon.run()


def selftest(wav_path: str) -> None:
    """Проверка собранной программы: распознать wav и записать результат в лог (--selftest файл.wav)."""
    app = App()
    app.cfg["language"] = "auto"
    app.ensure_files([resolve_model(app.cfg, "model_ru")])
    app.ensure_loaded()
    with wave.open(wav_path) as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    a = np.interp(np.arange(0, len(a), sr / SAMPLE_RATE), np.arange(len(a)), a).astype(np.float32)
    seg, _ = app.model.transcribe(prepare_audio(a), language="ru", vad_filter=True)
    log(f"SELFTEST: {' '.join(x.text.strip() for x in seg)}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(sys.argv[sys.argv.index("--selftest") + 1])
    elif single_instance():
        App().run()
