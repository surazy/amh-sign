"""Push batch vocabulary inference notebook (1,611 signs) to Kaggle CPU."""
import argparse
import json

from kaggle_api import DEFAULT_USERNAME, api_req, make_notebook

PIP_CELL = '%pip install -q "transformers>=4.49,<5" sentencepiece safetensors\n'

INFER_CELL = r"""import json, shutil, sys, unicodedata, zipfile
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

ckpt_candidates = sorted(Path('/kaggle/input').rglob('settings.json'))
if not ckpt_candidates:
    raise FileNotFoundError('Trained checkpoint settings.json not found in /kaggle/input')
RUN = ckpt_candidates[0].parent
print('Using checkpoint:', RUN)
sys.path.insert(0, str(RUN.resolve()))
from text_motion import TextMotion, to_motion

cfg = json.loads((RUN / 'settings.json').read_text(encoding='utf-8'))
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tok = AutoTokenizer.from_pretrained(RUN / 'tokenizer')
model = TextMotion(cfg['base'], cfg['channels'], cfg['phases'], revision=cfg['revision'])
model.load_state_dict(load_file(str(RUN / 'motion.safetensors')), strict=False)
model.to(dev).eval()

words = cfg['vocabulary']
out_dir = Path('/kaggle/working/signs')
out_dir.mkdir(parents=True, exist_ok=True)
index = {}
with np.load(RUN / 'stats.npz', allow_pickle=False) as stats:
    mean, scale, face_ids = stats['mean'], stats['scale'], stats['face_ids']

batch_size = 64
with torch.no_grad():
    for start in range(0, len(words), batch_size):
        chunk = words[start:start + batch_size]
        norm_chunk = [' '.join(unicodedata.normalize('NFC', w).split()) for w in chunk]
        inp = tok(norm_chunk, return_tensors='pt', padding=True, truncation=True, max_length=64).to(dev)
        phases, log_secs = model(inp.input_ids, inp.attention_mask)
        phases_np = phases.cpu().numpy() * scale + mean
        secs_np = log_secs.clamp(-2, 3).exp().cpu().numpy()
        for j, word in enumerate(norm_chunk):
            frames = int(np.clip(round(float(secs_np[j]) * cfg['fps']), 8, 500))
            sample = to_motion(phases_np[j], frames, cfg['fps'], cfg['aspect'], face_ids)
            fname = f'sign_{start + j:04d}.npz'
            np.savez_compressed(out_dir / fname, **sample)
            index[word] = fname

(out_dir / 'index.json').write_text(json.dumps(index, ensure_ascii=False), encoding='utf-8')
zip_path = Path('/kaggle/working/vocab-signs.zip')
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(out_dir.iterdir()):
        zf.write(p, arcname=p.name)
shutil.rmtree(out_dir)
print('Generated', len(index), 'signs into', zip_path, zip_path.stat().st_size, 'bytes')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--slug", default="amharic-sign-batch-inference")
    parser.add_argument("--ckpt-kernel", default="amharic-text-to-smplx-temporal-cont")
    args = parser.parse_args()

    payload = {
        "slug": f"{args.user}/{args.slug}",
        "newTitle": "Amharic Sign Batch Inference",
        "text": json.dumps(make_notebook([PIP_CELL, INFER_CELL], gpu=False)),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": False,
        "enableTpu": False,
        "enableInternet": True,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [f"{args.user}/{args.ckpt_kernel}"],
        "modelDataSources": [],
        "categoryIds": [],
    }
    code, res = api_req("kernels/push", method="POST", data=payload)
    print(f"kernels/push -> {code}: {res}")
    if code not in (200, 201):
        raise RuntimeError(f"Push failed: {res}")


if __name__ == "__main__":
    main()
