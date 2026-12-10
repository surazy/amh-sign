"""Run local Amharic-to-sign inference with the fine-tuned AfroXLM-R checkpoint and optionally render on the 3D SMPL-X model."""
import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RENDERER_DIR = REPO_ROOT / "word-motion"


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


ASSETS_DIR = resolve_assets_dir()
DEFAULT_CKPT = ASSETS_DIR / "afroxlmr-sign"
DEFAULT_BASE = ASSETS_DIR / "afro-xlmr-base"


def load_local_predictor(checkpoint: Path, base_dir: Path | None = None):
    """Load TextMotion + tokenizer locally without Hugging Face network calls when base_dir exists."""
    search_dir = checkpoint if (checkpoint / "text_motion.py").is_file() else RENDERER_DIR
    sys.path.insert(0, str(search_dir.resolve()))
    from text_motion import TextMotion, to_motion

    cfg = json.loads((checkpoint / "settings.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_base = base_dir or DEFAULT_BASE
    use_local_base = (local_base / "config.json").is_file()
    backbone = str(local_base) if use_local_base else cfg["base"]
    revision = None if use_local_base else cfg["revision"]

    tok = AutoTokenizer.from_pretrained(checkpoint / "tokenizer")
    model = TextMotion(backbone, cfg["channels"], cfg["phases"], revision=revision)
    state = load_file(str(checkpoint / "motion.safetensors"))
    assert set(state) == {k for k, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(state, strict=False)
    model.float().to(dev).eval()
    with np.load(checkpoint / "stats.npz", allow_pickle=False) as stats_data:
        mean = stats_data["mean"].astype("float32")
        scale = stats_data["scale"].astype("float32")
        face_ids = stats_data["face_ids"]
    return cfg, dev, tok, model, mean, scale, face_ids, to_motion


def predict_motion(word: str, cfg, dev, tok, model, mean, scale, face_ids, to_motion) -> dict:
    norm = " ".join(unicodedata.normalize("NFC", word).split())
    inp = tok(norm, return_tensors="pt", truncation=True, max_length=64).to(dev)
    with torch.no_grad():
        phase_pred, log_seconds = model(inp.input_ids, inp.attention_mask)
    phase = phase_pred[0].cpu().numpy() * scale + mean
    frames = int(np.clip(round(float(log_seconds.clamp(-2, 3).exp()) * cfg["fps"]), 8, 500))
    sample = to_motion(phase, frames, cfg["fps"], cfg["aspect"], face_ids)
    assert all(np.isfinite(a).all() for a in sample.values())
    return sample


def generate(word: str, checkpoint: Path, out_npz: Path, out_video: Path | None = None, base_dir: Path | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg, dev, tok, model, mean, scale, face_ids, to_motion = load_local_predictor(checkpoint, base_dir)
    norm = " ".join(unicodedata.normalize("NFC", word).split())
    in_vocab = norm in cfg["vocabulary"]
    print(f"Word: {norm!r} | In vocabulary: {in_vocab} (vocab size: {len(cfg['vocabulary'])})")
    print(f"Running inference on: {dev}")

    sample = predict_motion(norm, cfg, dev, tok, model, mean, scale, face_ids, to_motion)
    frames = len(sample["pose3d"])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **sample)
    print(f"Saved {frames} frames ({frames / cfg['fps']:.2f}s) to {out_npz}")

    if out_video is not None:
        sys.path.insert(0, str(RENDERER_DIR.resolve()))
        from render_motion import render

        render(out_npz, out_video)
        print(f"Rendered 3D SMPL-X video to {out_video}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word", help="Amharic word or phrase to convert to sign motion")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT, help="Path to extracted afroxlmr-sign directory")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE, help="Path to local afro-xlmr-base directory")
    parser.add_argument("--out", type=Path, default=ASSETS_DIR / "local-predicted.npz", help="Output .npz path")
    parser.add_argument("--video", type=Path, default=ASSETS_DIR / "local-predicted.mp4", help="Output .mp4 path")
    parser.add_argument("--no-video", action="store_true", help="Skip 3D SMPL-X rendering")
    args = parser.parse_args()
    generate(args.word, args.checkpoint, args.out, None if args.no_video else args.video, args.base)


if __name__ == "__main__":
    main()
