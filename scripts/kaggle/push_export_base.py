"""Export fp16 base AfroXLM-R backbone on Kaggle CPU for offline local CPU inference."""
import argparse
import json

from kaggle_api import DEFAULT_USERNAME, api_req, make_notebook

PIP_CELL = '%pip install -q "transformers>=4.49,<5" sentencepiece safetensors\n'

EXPORT_CELL = r"""import json, shutil, sys, zipfile
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

OUT = Path('/kaggle/working')
BASE_DIR = OUT / 'afro-xlmr-base'
ckpt = sorted(Path('/kaggle/input').rglob('settings.json'))[0].parent
sys.path.insert(0, str(ckpt.resolve()))
from text_motion import TextMotion

cfg = json.loads((ckpt / 'settings.json').read_text(encoding='utf-8'))
base = AutoModel.from_pretrained(cfg['base'], revision=cfg['revision']).half()
base.save_pretrained(BASE_DIR, safe_serialization=True)

tok = AutoTokenizer.from_pretrained(ckpt / 'tokenizer')
inp = tok('ሰላም', return_tensors='pt')
state = load_file(str(ckpt / 'motion.safetensors'))

m32 = TextMotion(cfg['base'], cfg['channels'], cfg['phases'], revision=cfg['revision']).eval()
m32.load_state_dict(state, strict=False)
m16 = TextMotion(str(BASE_DIR), cfg['channels'], cfg['phases'], revision=None).float().eval()
m16.load_state_dict(state, strict=False)
with torch.no_grad():
    p32, d32 = m32(inp.input_ids, inp.attention_mask)
    p16, d16 = m16(inp.input_ids, inp.attention_mask)
print('Max phase abs diff:', float((p32 - p16).abs().max()), 'dur diff:', float((d32 - d16).abs().max()))

zip_path = OUT / 'afro-xlmr-base.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(BASE_DIR.iterdir()):
        zf.write(p, arcname=p.name)
shutil.rmtree(BASE_DIR)
print('Zipped', zip_path, zip_path.stat().st_size, 'bytes')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--slug", default="amharic-sign-export-base")
    parser.add_argument("--ckpt-kernel", default="amharic-text-to-smplx-temporal-cont")
    args = parser.parse_args()

    payload = {
        "slug": f"{args.user}/{args.slug}",
        "newTitle": "Amharic Sign Export Base",
        "text": json.dumps(make_notebook([PIP_CELL, EXPORT_CELL], gpu=False)),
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
