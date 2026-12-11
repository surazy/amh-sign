"""GUI for Amharic-to-Sign AI (Kaggle GPU inference + local 3D SMPL-X animation)."""
import csv
import hashlib
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TESTER_DIR = REPO_ROOT / "smplx-tester"
GLOSSES_JSON = REPO_ROOT / "word-motion" / "glosses.json"
VOCAB_CSV_CANDIDATES = (
    REPO_ROOT / "data" / "vocabulary.csv",
    REPO_ROOT.parent / "outputs" / "word-motion" / "vocabulary.csv",
)


def resolve_assets_dir() -> Path:
    env_dir = os.environ.get("AMH_SIGN_ASSETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local = HERE / "artifacts"
    if (local / "vocab-signs.zip").is_file() or (local / "afroxlmr-sign").is_dir():
        return local
    legacy = REPO_ROOT.parent / "outputs" / "cloud-training" / "kaggle-output"
    if legacy.is_dir():
        return legacy
    return local


OUTPUT_DIR = resolve_assets_dir()
CKPT_DIR = OUTPUT_DIR / "afroxlmr-sign"
BASE_MODEL_DIR = OUTPUT_DIR / "afro-xlmr-base"
VOCAB_ZIP = OUTPUT_DIR / "vocab-signs.zip"
LIVE_CACHE = OUTPUT_DIR / "live-cache"
KAGGLE_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_USER = os.environ.get("KAGGLE_USERNAME", "surazy")
TRAIN_KERNEL = f"{KAGGLE_USER}/amharic-text-to-smplx-temporal-cont"
LIVE_KERNEL_SLUG = "amharic-sign-live"


def load_kaggle_token() -> str:
    env_tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = Path.home() / ".kaggle" / "access_token"
    if tok_file.is_file():
        return tok_file.read_text(encoding="utf-8").strip()
    return ""


def norm_word(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def cache_path_for(word: str) -> Path:
    digest = hashlib.sha256(norm_word(word).encode("utf-8")).hexdigest()[:16]
    return LIVE_CACHE / f"sign_{digest}.npz"


def _aa_to_quat(aa: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > 1e-6, np.sin(half) / np.maximum(angle, 1e-8), 0.5)
    return np.concatenate([np.cos(half), aa * scale], axis=-1)


def _quat_to_aa(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * (2.0 * np.arctan2(n, q[..., :1]) / np.maximum(n, 1e-8))


def _slerp_aa(aa_a: np.ndarray, aa_b: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    qa = _aa_to_quat(aa_a)
    qb = _aa_to_quat(aa_b)
    dot = (qa * qb).sum(axis=-1, keepdims=True)
    qb = np.where(dot < 0.0, -qb, qb)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    w1 = np.where(sin_t > 1e-4, np.sin((1.0 - alpha) * theta) / np.maximum(sin_t, 1e-6), 1.0 - alpha)
    w2 = np.where(sin_t > 1e-4, np.sin(alpha * theta) / np.maximum(sin_t, 1e-6), alpha)
    return _quat_to_aa(w1 * qa + w2 * qb).astype(np.float32)


def blend_sentence_motions(npz_bytes_list: list[bytes]) -> bytes:
    """Concatenate multiple sign NPZs with rest-edge trimming and cosine/SLERP co-articulation."""
    if len(npz_bytes_list) == 1:
        return npz_bytes_list[0]
    clips = []
    for raw in npz_bytes_list:
        with np.load(io.BytesIO(raw), allow_pickle=False) as d:
            clips.append({k: d[k] for k in d.files})

    lin_keys = ("pose3d", "left_hand3d", "right_hand3d", "face_xyz")
    rot_keys = ("left_mano_aa", "right_mano_aa")
    acc = {k: [] for k in lin_keys + rot_keys}

    n_clips = len(clips)
    trimmed = []
    for idx, c in enumerate(clips):
        t = len(c["pose3d"])
        head = min(5, max(0, t // 8)) if idx > 0 else 0
        tail = min(5, max(0, t // 8)) if idx < n_clips - 1 else 0
        sl = slice(head, t - tail if tail else None)
        trimmed.append({k: c[k][sl] for k in lin_keys + rot_keys})

    cur = trimmed[0]
    for nxt in trimmed[1:]:
        blend = min(8, len(cur["pose3d"]) // 3, len(nxt["pose3d"]) // 3)
        if blend < 2:
            for k in lin_keys + rot_keys:
                acc[k].append(cur[k])
            cur = nxt
            continue

        for k in lin_keys + rot_keys:
            acc[k].append(cur[k][:-blend])

        t = np.linspace(0.0, 1.0, blend + 2, dtype=np.float32)[1:-1]
        alpha = (0.5 * (1.0 - np.cos(np.pi * t))).reshape(blend, 1, 1)
        for k in lin_keys:
            a_end = cur[k][-blend:]
            b_start = nxt[k][:blend]
            acc[k].append(((1.0 - alpha) * a_end + alpha * b_start).astype(np.float32))
        for k in rot_keys:
            acc[k].append(_slerp_aa(cur[k][-blend:], nxt[k][:blend], alpha))

        cur = {k: nxt[k][blend:] for k in lin_keys + rot_keys}

    for k in lin_keys + rot_keys:
        acc[k].append(cur[k])

    merged = {k: np.concatenate(acc[k], axis=0) for k in lin_keys + rot_keys}
    merged["face_ids"] = clips[0]["face_ids"]
    merged["fps"] = clips[0]["fps"]
    merged["aspect"] = clips[0]["aspect"]
    buf = io.BytesIO()
    np.savez_compressed(buf, **merged)
    return buf.getvalue()


def kaggle_req(endpoint: str, token: str, method: str = "GET", data: dict | None = None):
    url = f"{KAGGLE_BASE}/{endpoint}"
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=payload, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("User-Agent", "Kaggle/1.7.4")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def build_live_notebook(word: str) -> str:
    code = f"""import json, sys, unicodedata
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

ckpt = sorted(Path('/kaggle/input').rglob('settings.json'))[0].parent
sys.path.insert(0, str(ckpt.resolve()))
from text_motion import TextMotion, to_motion

cfg = json.loads((ckpt / 'settings.json').read_text(encoding='utf-8'))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tok = AutoTokenizer.from_pretrained(ckpt / 'tokenizer')
model = TextMotion(cfg['base'], cfg['channels'], cfg['phases'], revision=cfg['revision'])
model.load_state_dict(load_file(str(ckpt / 'motion.safetensors')), strict=False)
model.to(dev).eval()

WORD = {word!r}
word = ' '.join(unicodedata.normalize('NFC', WORD).split())
inp = tok(word, return_tensors='pt', truncation=True, max_length=64).to(dev)
with torch.no_grad():
    p, log_seconds = model(inp.input_ids, inp.attention_mask)
with np.load(ckpt / 'stats.npz', allow_pickle=False) as stats:
    phase = p[0].cpu().numpy() * stats['scale'] + stats['mean']
    frames = int(np.clip(round(float(log_seconds.clamp(-2, 3).exp()) * cfg['fps']), 8, 500))
    sample = to_motion(phase, frames, cfg['fps'], cfg['aspect'], stats['face_ids'])
np.savez_compressed('/kaggle/working/predicted.npz', **sample)
print('Generated', word, frames, 'frames on', dev)
"""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ['%pip install -q "transformers>=4.49,<5" sentencepiece safetensors\n'],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            },
        ],
    }
    return json.dumps(nb)


class SmplxRenderWorker:
    """Dedicated single-thread OpenGL/SMPL-X frame renderer (wgl context is thread-affine)."""

    def __init__(self, on_done):
        self.on_done = on_done
        self.tasks: queue.Queue = queue.Queue()
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, job_id: int, word: str, npz_bytes: bytes, source_label: str):
        self.tasks.put((job_id, word, npz_bytes, source_label))

    def _run(self):
        sys.path.insert(0, str(TESTER_DIR))
        from avatar_motion import draw_mesh, render_meshes
        from offscreen_renderer import OffscreenRenderer

        try:
            renderer = OffscreenRenderer()
        except (OSError, RuntimeError):
            renderer = None

        while not self.stop_flag:
            item = self.tasks.get()
            if item is None:
                break
            job_id, word, npz_bytes, source_label = item
            try:
                with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
                    motion = {k: data[k] for k in data.files}
                motion["face"] = [
                    {str(k): p.tolist() for k, p in zip(motion["face_ids"], row) if p.any()}
                    for row in motion["face_xyz"]
                ]
                fps = float(motion["fps"])
                frames = []
                for mesh in render_meshes(motion):
                    raw = renderer.render(mesh) if renderer else draw_mesh(mesh).convert("RGB").tobytes()
                    frames.append(raw)
                self.on_done(job_id, word, frames, fps, npz_bytes, source_label, None)
            except Exception as exc:
                self.on_done(job_id, word, [], 25.0, b"", source_label, str(exc))

    def close(self):
        self.stop_flag = True
        self.tasks.put(None)


class AmharicSignApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Amharic Sign AI — 3D SMPL-X Studio")
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(400, lambda: self.root.attributes("-topmost", False))

        self.vocab: list[str] = []
        self.vocab_index: dict[str, str] = {}
        self.aliases: dict[str, str] = {}
        self.en_to_key: dict[str, str] = {}
        self.load_vocab()
        self.load_aliases()

        self.active_job_id = 0
        self.frames: list[bytes] = []
        self.photo_frames: list[ImageTk.PhotoImage] = []
        self.fps = 25.0
        self.speed_var = tk.DoubleVar(value=1.0)
        self.next_deadline = 0.0
        self.current_word = ""
        self.current_npz = b""
        self.frame_idx = 0
        self.playing = False
        self.play_after = None
        self.photo = None
        self.frame_cache: dict[str, tuple[list[bytes], float, bytes, str]] = {}
        self._local_lock = threading.Lock()
        self._local_bundle = None
        self._qwen_lock = threading.Lock()
        self._qwen_translator = None
        self.use_qwen_var = tk.BooleanVar(value=bool(os.environ.get("AMH_SIGN_GLOSS_MODEL", "").strip()))
        self.ui_queue: queue.Queue = queue.Queue()
        self.poll_after = None

        self.renderer = SmplxRenderWorker(self._on_render_complete)
        self._build_ui()
        self.filter_vocab()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_after = self.root.after(40, self._poll_ui_queue)

        # Auto-preview 'ልጅ' if available
        if "ልጅ" in self.vocab:
            self.word_var.set("ልጅ")
            self.animate_word("ልጅ")

    def load_vocab(self):
        if VOCAB_ZIP.is_file():
            with zipfile.ZipFile(VOCAB_ZIP, "r") as zf:
                if "index.json" in zf.namelist():
                    self.vocab_index = json.loads(zf.read("index.json").decode("utf-8"))
                    self.vocab = sorted(self.vocab_index.keys())
                    return
        settings_path = CKPT_DIR / "settings.json"
        if settings_path.is_file():
            cfg = json.loads(settings_path.read_text(encoding="utf-8"))
            self.vocab = sorted(cfg.get("vocabulary", []))

    def load_aliases(self):
        vocab_set = set(self.vocab)
        # 1. Load glosses.json (English -> Amharic)
        if GLOSSES_JSON.is_file():
            glosses = json.loads(GLOSSES_JSON.read_text(encoding="utf-8"))
            for en, am in glosses.items():
                am_n = norm_word(am)
                if am_n in vocab_set:
                    self.aliases.setdefault(am_n, en)
                    self.en_to_key.setdefault(en.casefold(), am_n)
        # 2. Load vocabulary.csv manifest_label per variant
        csv_path = next((p for p in VOCAB_CSV_CANDIDATES if p.is_file()), None)
        if csv_path is not None:
            with csv_path.open("r", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    w = norm_word(r.get("word", ""))
                    var = (r.get("variant") or "1").strip()
                    lbl = (r.get("manifest_label") or "").strip()
                    if not lbl or lbl == w:
                        continue
                    en = re.search(r"\(([A-Za-z][^()]*)\)", lbl)
                    hint = en.group(1) if en else (lbl if re.fullmatch(r"[A-Za-z0-9 '\-]+", lbl) else "")
                    if not hint:
                        continue
                    key = w if var == "1" else next((k for k in (f"{w} ({var}: {lbl})", f"{w} ({var})") if k in vocab_set), "")
                    if key and key in vocab_set:
                        self.aliases.setdefault(key, hint)
                        self.en_to_key.setdefault(hint.casefold(), key)

    def _build_ui(self):
        left = ttk.Frame(self.root, padding=10)
        left.pack(side="left", fill="y")

        ttk.Label(left, text="Amharic Word or Phrase", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.word_var = tk.StringVar()
        entry = ttk.Entry(left, textvariable=self.word_var, width=30, font=("Segoe UI", 11))
        entry.pack(fill="x", pady=(4, 6))
        entry.bind("<Return>", lambda _e: self.on_animate_clicked())

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", pady=(0, 6))
        ttk.Button(btn_row, text="Animate 3D", command=self.on_animate_clicked).pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.kaggle_btn = ttk.Button(btn_row, text="Run on Kaggle", command=self.on_kaggle_clicked)
        self.kaggle_btn.pack(side="left", expand=True, fill="x")

        ttk.Checkbutton(left, text="EthSL Gloss Rewrite (Qwen AI)", variable=self.use_qwen_var).pack(anchor="w", pady=(0, 6))

        ttk.Label(left, text="Search Vocabulary").pack(anchor="w")
        self.search_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.search_var).pack(fill="x", pady=(2, 4))
        self.search_var.trace_add("write", lambda *_: self.filter_vocab())

        list_frame = ttk.Frame(left)
        list_frame.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(list_frame, orient="vertical")
        self.listbox = tk.Listbox(list_frame, width=30, yscrollcommand=scroll.set, exportselection=False, font=("Segoe UI", 10))
        scroll.config(command=self.listbox.yview)
        self.listbox.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)

        info_text = f"Pre-generated Kaggle signs: {len(self.vocab_index):,}" if self.vocab_index else f"Vocabulary: {len(self.vocab):,} words"
        self.vocab_label = ttk.Label(left, text=info_text)
        self.vocab_label.pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(self.root, padding=10)
        right.pack(side="right", fill="both", expand=True)

        self.title_label = ttk.Label(right, text="3D SMPL-X Sign Preview", font=("Segoe UI", 11, "bold"))
        self.title_label.pack(anchor="w", pady=(0, 4))

        self.canvas = tk.Canvas(right, width=640, height=550, bg="#14212e", highlightthickness=0)
        self.canvas.pack()
        self.picture = self.canvas.create_image(0, 0, anchor="nw")

        self.status_label = ttk.Label(right, text="Select a word or type Amharic text to animate.")
        self.status_label.pack(anchor="w", pady=(6, 4))

        controls = ttk.Frame(right)
        controls.pack()
        ttk.Button(controls, text="Prev", command=lambda: self.step_frame(-1)).pack(side="left", padx=2)
        self.play_btn = ttk.Button(controls, text="Play", command=self.toggle_play, state="disabled")
        self.play_btn.pack(side="left", padx=2)
        ttk.Button(controls, text="Next", command=lambda: self.step_frame(1)).pack(side="left", padx=2)
        ttk.Button(controls, text="Replay", command=self.replay).pack(side="left", padx=2)
        ttk.Label(controls, text="Speed:").pack(side="left", padx=(10, 2))
        for spd in (0.75, 1.0, 1.25, 1.5, 2.0):
            ttk.Radiobutton(controls, text=f"{spd:g}x", variable=self.speed_var, value=spd).pack(side="left", padx=1)
        self.save_btn = ttk.Button(controls, text="Save MP4", command=self.save_mp4, state="disabled")
        self.save_btn.pack(side="left", padx=(10, 2))

    def filter_vocab(self):
        term = norm_word(self.search_var.get()).casefold()
        self.matches = [
            w for w in self.vocab
            if not term or term in w.casefold() or term in self.aliases.get(w, "").casefold()
        ]
        self.listbox.delete(0, "end")
        for w in self.matches:
            hint = self.aliases.get(w, "")
            self.listbox.insert("end", f"{w} [{hint}]" if hint and hint.casefold() not in w.casefold() else w)

    def on_list_select(self, _event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        word = self.matches[sel[0]]
        self.word_var.set(word)
        self.animate_word(word)

    def on_animate_clicked(self):
        word = norm_word(self.word_var.get())
        if not word:
            return
        self.animate_word(word)

    def on_kaggle_clicked(self):
        word = norm_word(self.word_var.get())
        if not word:
            return
        self.run_on_kaggle(word)

    def _load_local_npz(self, word: str) -> tuple[bytes, str] | None:
        w = norm_word(word)
        w = self.en_to_key.get(w.casefold(), w)
        if w in self.frame_cache:
            return self.frame_cache[w][2], self.frame_cache[w][3]
        cpath = cache_path_for(w)
        if cpath.is_file():
            return cpath.read_bytes(), "Live Kaggle cache"
        if w in self.vocab_index and VOCAB_ZIP.is_file():
            with zipfile.ZipFile(VOCAB_ZIP, "r") as zf:
                return zf.read(self.vocab_index[w]), "Kaggle AI (pre-generated)"
        # Fallback to individual sample files if present
        known = {"ልጅ": OUTPUT_DIR / "predicted-sign.npz", "ብልህ": OUTPUT_DIR / "predicted-clever.npz", "ሰላም": OUTPUT_DIR / "predicted-selam.npz"}
        if w in known and known[w].is_file():
            return known[w].read_bytes(), "Kaggle AI sample"
        return None

    def _segment_sentence(self, text: str) -> list[tuple[str, bytes, str]] | None:
        from gloss_translator import normalize_amharic_surface

        cleaned = normalize_amharic_surface(text)
        tokens = cleaned.split()
        if len(tokens) < 1:
            return None
        if len(tokens) == 1 and cleaned == norm_word(text):
            return None
        parts: list[tuple[str, bytes, str]] = []
        i = 0
        while i < len(tokens):
            matched = None
            for span in range(min(5, len(tokens) - i), 0, -1):
                cand = " ".join(tokens[i:i + span])
                found = self._load_local_npz(cand)
                if found is not None:
                    matched = (cand, found[0], found[1])
                    i += span
                    break
            if matched is None:
                return None
            parts.append(matched)
        return parts

    def animate_word(self, word: str):
        w = norm_word(word)
        if w in self.frame_cache:
            frames, fps, npz_bytes, source_label = self.frame_cache[w]
            self._start_playback(w, frames, fps, npz_bytes, source_label)
            return

        if self.use_qwen_var.get() and (" " in w or w not in self.vocab_index):
            if self.has_qwen_adapter():
                self.run_qwen_sentence(w)
                return

        found = self._load_local_npz(w)
        if found is not None:
            npz_bytes, source_label = found
        else:
            parts = self._segment_sentence(w)
            if parts is not None:
                npz_bytes = blend_sentence_motions([p[1] for p in parts])
                source_label = f"Sentence ({' + '.join(p[0] for p in parts)})"
            else:
                if self.has_local_model():
                    self.run_locally(w)
                else:
                    self.run_on_kaggle(w)
                return

        self.active_job_id += 1
        job_id = self.active_job_id
        self.stop_playback()
        self.title_label.config(text=f"3D SMPL-X Sign Preview — {w}")
        self.status_label.config(text=f"Rendering 3D SMPL-X mesh for '{w}'...")
        self.renderer.submit(job_id, w, npz_bytes, source_label)

    def has_qwen_adapter(self) -> bool:
        if os.environ.get("AMH_SIGN_GLOSS_MODEL", "").strip():
            return True
        return (OUTPUT_DIR / "qwen-ethsl-lora" / "adapter_config.json").is_file()

    def run_qwen_sentence(self, sentence: str):
        w = norm_word(sentence)
        self.active_job_id += 1
        job_id = self.active_job_id
        self.stop_playback()
        self.kaggle_btn.config(state="disabled")
        self.title_label.config(text=f"3D SMPL-X Sign Preview — {w}")
        self.status_label.config(text=f"Translating '{w}' to EthSL glosses (Qwen AI)...")

        def worker():
            try:
                adapter_src = os.environ.get("AMH_SIGN_GLOSS_MODEL", "").strip() or str(OUTPUT_DIR / "qwen-ethsl-lora")
                with self._qwen_lock:
                    if self._qwen_translator is None:
                        from gloss_translator import QwenGlossTranslator
                        self._qwen_translator = QwenGlossTranslator(adapter_src)
                    ethsl_text, glosses = self._qwen_translator.translate(w)
                units = glosses or ethsl_text.split()
                self.ui_queue.put(("status", job_id, f"EthSL: '{ethsl_text}' -> signing {len(units)} units..."))
                npz_parts: list[bytes] = []
                for unit in units:
                    found = self._load_local_npz(unit)
                    if found is not None:
                        npz_parts.append(found[0])
                    elif self.has_local_model():
                        npz_parts.append(self.predict_local_npz(unit))
                if not npz_parts:
                    raise RuntimeError("No sign units resolved from Qwen glosses")
                blended = blend_sentence_motions(npz_parts)
                if job_id != self.active_job_id:
                    return
                label = f"Qwen EthSL ({' + '.join(units)})"
                self.renderer.submit(job_id, w, blended, label)
            except Exception as exc:
                self.ui_queue.put(("kaggle_error", job_id, f"Qwen gloss error: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def has_local_model(self) -> bool:
        return (CKPT_DIR / "settings.json").is_file() and (BASE_MODEL_DIR / "config.json").is_file()

    def predict_local_npz(self, word: str) -> bytes:
        w = norm_word(word)
        with self._local_lock:
            if self._local_bundle is None:
                from infer_and_render import load_local_predictor
                self._local_bundle = load_local_predictor(CKPT_DIR, BASE_MODEL_DIR)
            from infer_and_render import predict_motion
            sample = predict_motion(w, *self._local_bundle)
        buf = io.BytesIO()
        np.savez_compressed(buf, **sample)
        return buf.getvalue()

    def run_locally(self, word: str):
        w = norm_word(word)
        self.active_job_id += 1
        job_id = self.active_job_id
        self.stop_playback()
        self.kaggle_btn.config(state="disabled")
        self.title_label.config(text=f"3D SMPL-X Sign Preview — {w}")
        msg = f"Generating '{w}' locally..." if self._local_bundle is not None else f"Loading local AI & generating '{w}'..."
        self.status_label.config(text=msg)

        def worker():
            try:
                npz_bytes = self.predict_local_npz(w)
                cpath = cache_path_for(w)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_bytes(npz_bytes)
                if job_id != self.active_job_id:
                    return
                self.ui_queue.put(("status", job_id, f"Generated '{w}' locally — rendering 3D SMPL-X..."))
                self.renderer.submit(job_id, w, npz_bytes, "Local AI (CPU)")
            except Exception as exc:
                self.ui_queue.put(("kaggle_error", job_id, f"Local AI error: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def run_on_kaggle(self, word: str):
        token = load_kaggle_token()
        if not token:
            messagebox.showerror("Kaggle Token Missing", "Set KAGGLE_API_TOKEN or create ~/.kaggle/access_token.")
            return

        w = norm_word(word)
        self.active_job_id += 1
        job_id = self.active_job_id
        self.stop_playback()
        self.kaggle_btn.config(state="disabled")
        self.title_label.config(text=f"3D SMPL-X Sign Preview — {w}")
        self.status_label.config(text=f"Sending '{w}' to Kaggle...")

        def worker():
            try:
                payload = {
                    "slug": f"{KAGGLE_USER}/{LIVE_KERNEL_SLUG}",
                    "newTitle": "Amharic Sign Live",
                    "text": build_live_notebook(w),
                    "language": "python",
                    "kernelType": "notebook",
                    "isPrivate": True,
                    "enableGpu": False,
                    "enableTpu": False,
                    "enableInternet": True,
                    "datasetDataSources": [],
                    "competitionDataSources": [],
                    "kernelDataSources": [TRAIN_KERNEL],
                    "modelDataSources": [],
                    "categoryIds": [],
                }
                code, res = kaggle_req("kernels/push", token, method="POST", data=payload)
                if code not in (200, 201):
                    raise RuntimeError(f"Kaggle push failed ({code}): {res}")

                while True:
                    if job_id != self.active_job_id:
                        return
                    sc, st = kaggle_req(f"kernels/status?userName={KAGGLE_USER}&kernelSlug={LIVE_KERNEL_SLUG}", token)
                    status = st.get("status") if isinstance(st, dict) else str(st)
                    self.ui_queue.put(("status", job_id, f"Kaggle status for '{w}': {status}..."))
                    if status == "complete":
                        break
                    if status in ("error", "cancelAcknowledged"):
                        raise RuntimeError(f"Kaggle inference {status}: {st}")
                    time.sleep(5)

                sc, out_res = kaggle_req(f"kernels/output?userName={KAGGLE_USER}&kernelSlug={LIVE_KERNEL_SLUG}", token)
                files = out_res.get("files", []) if isinstance(out_res, dict) else []
                npz_url = next((f["url"] for f in files if f.get("fileName") == "predicted.npz"), None)
                if not npz_url:
                    raise RuntimeError("predicted.npz not found in Kaggle output")

                dl_req = urllib.request.Request(npz_url)
                dl_req.add_header("User-Agent", "Kaggle/1.7.4")
                if npz_url.startswith(KAGGLE_BASE):
                    dl_req.add_header("Authorization", f"Bearer {token}")
                with urllib.request.urlopen(dl_req, timeout=120) as resp:
                    npz_bytes = resp.read()

                cpath = cache_path_for(w)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                cpath.write_bytes(npz_bytes)

                self.ui_queue.put(("status", job_id, f"Downloaded from Kaggle — rendering 3D SMPL-X for '{w}'..."))
                self.renderer.submit(job_id, w, npz_bytes, "Live Kaggle GPU")
            except Exception as exc:
                self.ui_queue.put(("kaggle_error", job_id, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_ui_queue(self):
        self.poll_after = None
        while True:
            try:
                msg = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "status":
                _, job_id, text = msg
                if job_id == self.active_job_id:
                    self.status_label.config(text=text)
            elif kind == "kaggle_error":
                _, job_id, err = msg
                self._on_kaggle_error(job_id, err)
            elif kind == "render_done":
                _, job_id, word, frames, fps, npz_bytes, source_label, error = msg
                self._finish_render(job_id, word, frames, fps, npz_bytes, source_label, error)
        self.poll_after = self.root.after(40, self._poll_ui_queue)

    def _on_kaggle_error(self, job_id: int, error: str):
        self.kaggle_btn.config(state="normal")
        if job_id != self.active_job_id:
            return
        self.status_label.config(text=f"Kaggle error: {error}")

    def _on_render_complete(self, job_id: int, word: str, frames: list[bytes], fps: float, npz_bytes: bytes, source_label: str, error: str | None):
        self.ui_queue.put(("render_done", job_id, word, frames, fps, npz_bytes, source_label, error))

    def _finish_render(self, job_id: int, word: str, frames: list[bytes], fps: float, npz_bytes: bytes, source_label: str, error: str | None):
        self.kaggle_btn.config(state="normal")
        if job_id != self.active_job_id:
            return
        if error or not frames:
            self.status_label.config(text=f"Render error: {error or 'no frames'}")
            return
        self.frame_cache[word] = (frames, fps, npz_bytes, source_label)
        self._start_playback(word, frames, fps, npz_bytes, source_label)

    def _start_playback(self, word: str, frames: list[bytes], fps: float, npz_bytes: bytes, source_label: str):
        self.stop_playback()
        self.current_word = word
        self.frames = frames
        self.photo_frames = [ImageTk.PhotoImage(Image.frombytes("RGB", (640, 550), raw)) for raw in frames]
        self.fps = fps
        self.current_npz = npz_bytes
        self.frame_idx = 0
        self.play_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self.title_label.config(text=f"3D SMPL-X Sign Preview — {word} ({source_label})")
        self.playing = True
        self.play_btn.config(text="Pause")
        self.next_deadline = time.perf_counter()
        self._show_frame(0)
        self._schedule_next()

    def _show_frame(self, idx: int):
        if not self.photo_frames:
            return
        self.frame_idx = idx % len(self.photo_frames)
        self.photo = self.photo_frames[self.frame_idx]
        self.canvas.itemconfigure(self.picture, image=self.photo)
        spd = max(0.25, float(self.speed_var.get() or 1.0))
        dur = len(self.photo_frames) / max(1.0, self.fps * spd)
        self.status_label.config(
            text=f"'{self.current_word}' · Frame {self.frame_idx + 1} / {len(self.photo_frames)} ({dur:.2f}s @ {self.fps * spd:.0f} fps)"
        )

    def _schedule_next(self):
        if not self.playing or not self.photo_frames:
            return
        spd = max(0.25, float(self.speed_var.get() or 1.0))
        period = 1.0 / max(1.0, self.fps * spd)
        now = time.perf_counter()
        self.next_deadline = max(self.next_deadline + period, now - period)
        delay_ms = max(1, round(1000.0 * (self.next_deadline - now)))
        self.play_after = self.root.after(delay_ms, self._tick)

    def _tick(self):
        self.play_after = None
        if not self.playing or not self.photo_frames:
            return
        self._show_frame(self.frame_idx + 1)
        self._schedule_next()

    def toggle_play(self):
        if not self.photo_frames:
            return
        self.playing = not self.playing
        self.play_btn.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self.next_deadline = time.perf_counter()
            self._schedule_next()
        elif self.play_after is not None:
            self.root.after_cancel(self.play_after)
            self.play_after = None

    def step_frame(self, delta: int):
        if not self.photo_frames:
            return
        if self.playing:
            self.toggle_play()
        self._show_frame(self.frame_idx + delta)

    def replay(self):
        if not self.photo_frames:
            return
        self.next_deadline = time.perf_counter()
        self._show_frame(0)
        if not self.playing:
            self.toggle_play()

    def stop_playback(self):
        if self.play_after is not None:
            self.root.after_cancel(self.play_after)
            self.play_after = None
        self.playing = False
        self.play_btn.config(text="Play", state="disabled")
        self.save_btn.config(state="disabled")

    def save_mp4(self):
        if not self.frames:
            return
        out = filedialog.asksaveasfilename(
            title="Save 3D Sign Video",
            defaultextension=".mp4",
            initialdir=str(OUTPUT_DIR),
            initialfile=f"{self.current_word or 'sign'}.mp4",
            filetypes=[("MP4 video", "*.mp4")],
        )
        if not out:
            return
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x550", "-r", str(self.fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for raw in self.frames:
                proc.stdin.write(raw)
            proc.stdin.close()
            if proc.wait():
                messagebox.showerror("Save Failed", "FFmpeg failed to encode the MP4 video.")
                return
        self.status_label.config(text=f"Saved video to {out}")

    def close(self):
        if self.poll_after is not None:
            self.root.after_cancel(self.poll_after)
            self.poll_after = None
        self.stop_playback()
        self.renderer.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AmharicSignApp(root)
    root.mainloop()
