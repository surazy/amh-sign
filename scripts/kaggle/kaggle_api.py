"""Shared Kaggle API v1 client and Range-resume downloader (no hardcoded tokens)."""
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://www.kaggle.com/api/v1"
DEFAULT_USERNAME = os.environ.get("KAGGLE_USERNAME", "surazy")
PINNED_GPU_DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"


def load_token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if tok:
        return tok
    tok_file = Path.home() / ".kaggle" / "access_token"
    if tok_file.is_file():
        return tok_file.read_text(encoding="utf-8").strip()
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        if data.get("key"):
            return str(data["key"]).strip()
    raise RuntimeError("Missing Kaggle API token: set KAGGLE_API_TOKEN or create ~/.kaggle/access_token")


def api_req(endpoint: str, method: str = "GET", data: dict | None = None, token: str | None = None):
    tok = token or load_token()
    url = f"{BASE_URL}/{endpoint}"
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=payload, method=method)
    req.add_header("Authorization", f"Bearer {tok}")
    req.add_header("User-Agent", "Kaggle/1.7.4")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"error": str(exc)}


def make_notebook(code_cells: list[str], gpu: bool = False) -> dict:
    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta,
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell.splitlines(keepends=True)}
            for cell in code_cells
        ],
    }


def download_stream(url: str, dest: Path, expected_zip: bool = False, token: str | None = None) -> None:
    tok = token or (load_token() if url.startswith(BASE_URL) else "")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    total = 0
    for attempt in range(15):
        try:
            done = tmp.stat().st_size if tmp.is_file() else 0
            req = urllib.request.Request(url)
            req.add_header("User-Agent", "Kaggle/1.7.4")
            if tok and url.startswith(BASE_URL):
                req.add_header("Authorization", f"Bearer {tok}")
            if done > 0:
                req.add_header("Range", f"bytes={done}-")
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200)
                if status == 200:
                    done = 0
                    mode = "wb"
                    total = int(r.headers.get("Content-Length") or 0)
                elif status == 206:
                    mode = "ab"
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        total = int(cr.split("/")[-1])
                else:
                    raise RuntimeError(f"HTTP {status}")
                with tmp.open(mode) as f:
                    last_print = time.time()
                    while True:
                        chunk = r.read(512 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last_print >= 10:
                            tot_mb = total / 1e6 if total else 0
                            print(f"  {dest.name}: {done / 1e6:.1f} / {tot_mb:.1f} MB", flush=True)
                            last_print = time.time()
            if total and done != total:
                raise RuntimeError(f"Incomplete EOF: {done}/{total}")
            if expected_zip:
                with zipfile.ZipFile(tmp) as zf:
                    bad = zf.testzip()
                    if bad is not None:
                        raise RuntimeError(f"Corrupt zip member: {bad}")
            tmp.replace(dest)
            print(f"Saved {dest} ({dest.stat().st_size} bytes)", flush=True)
            return
        except Exception as exc:
            print(f"Attempt {attempt + 1} for {dest.name}: {exc}", flush=True)
            if "Corrupt zip" in str(exc):
                tmp.unlink(missing_ok=True)
            time.sleep(3)
    raise RuntimeError(f"Failed to download {dest.name}")
