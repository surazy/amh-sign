"""Push Temporal Transformer continuation training (200 epochs, beta=0.05) to Kaggle T4 GPU."""
import argparse
import json

from kaggle_api import DEFAULT_USERNAME, PINNED_GPU_DOCKER, api_req, make_notebook

PIP_CELL = '%pip install -q "transformers>=4.49,<5" sentencepiece safetensors\n'

TRAIN_CELL = r"""import json, math, random, shutil, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

SEED, BATCH, CONT_EPOCHS = 42, 20, 200
OUT = Path('/kaggle/working')
RUN = OUT / 'afroxlmr-sign'
RUN.mkdir(exist_ok=True, parents=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE, flush=True)

data_path = sorted(Path('/kaggle/input').rglob('amharic-sign-targets.npz'))[0]
ckpt_dir = sorted(Path('/kaggle/input').rglob('settings.json'))[0].parent
sys.path.insert(0, str(ckpt_dir.resolve()))
from text_motion import TextMotion, masked_mean, to_motion

cfg = json.loads((ckpt_dir / 'settings.json').read_text(encoding='utf-8'))
with np.load(data_path, allow_pickle=False) as data:
    motion = data['motion'].astype('float32')
    meta = json.loads(str(data['metadata']))
    face_ids = data['face_ids']

totals = Counter(m['word'] for m in meta)
seen_cnt = defaultdict(int)
words = []
for m in meta:
    w = m['word']
    seen_cnt[w] += 1
    k = seen_cnt[w]
    if totals[w] == 1 or k == 1:
        words.append(w)
    else:
        lbl = (m.get('label') or '').strip()
        words.append(f'{w} ({k}: {lbl})' if lbl and lbl != w and not lbl.startswith(w + ' ') else f'{w} ({k})')

phases, channels = motion.shape[1:]
with np.load(ckpt_dir / 'stats.npz', allow_pickle=False) as st:
    mean_np, scale_np = st['mean'].astype('float32'), st['scale'].astype('float32')

y = torch.from_numpy(np.nan_to_num((motion - mean_np) / scale_np))
valid = torch.from_numpy(np.isfinite(motion))
mean, scale = torch.from_numpy(mean_np).to(DEVICE), torch.from_numpy(scale_np).to(DEVICE)
lengths = torch.tensor([math.log(m['frames'] / m['fps']) for m in meta], dtype=torch.float32)

tokenizer = AutoTokenizer.from_pretrained(ckpt_dir / 'tokenizer')
tokens = tokenizer(words, padding=True, truncation=True, max_length=64, return_tensors='pt')

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

net = TextMotion(cfg['base'], channels, phases, revision=cfg['revision']).to(DEVICE)
state = load_file(str(ckpt_dir / 'motion.safetensors'))
net.load_state_dict(state, strict=False)


def objective_beta(pred, log_duration, target, valid_m, duration, beta=0.05):
    groups = [(0,51,1.0), (51,114,1.35), (114,177,1.35), (177,237,1.25), (237,297,1.25), (297,pred.shape[-1],0.8)]
    position = sum(w * masked_mean(F.smooth_l1_loss(pred[:,:,a:b], target[:,:,a:b], reduction='none', beta=beta),
                                   valid_m[:,:,a:b]) for a,b,w in groups) / sum(w for _,_,w in groups)
    velocity = masked_mean((pred.diff(dim=1) - target.diff(dim=1)).abs(), valid_m[:,1:] & valid_m[:,:-1])
    def quats(x):
        return F.normalize((x[:,:,177:297]*scale[177:297]+mean[177:297]).reshape(*x.shape[:2],30,4), dim=-1)
    dot = (quats(pred) * quats(target)).sum(-1).abs().clamp(max=1)
    rotation = masked_mean(1 - dot, valid_m[:,:,177:297:4])
    return position + .25*velocity + .75*rotation + .15*F.smooth_l1_loss(log_duration, duration, beta=beta)


enc = [p for p in net.encoder.parameters() if p.requires_grad]
head = [p for n, p in net.named_parameters() if not n.startswith('encoder.')]
opt = torch.optim.AdamW([{'params': enc, 'lr': 1e-5}, {'params': head, 'lr': 2e-4}], weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lr_lambda=lambda ep: (ep + 1) / 5 if ep < 5 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (ep - 5) / (CONT_EPOCHS - 5)))
)
scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))


def save_weights(path):
    save_file({k: v.detach().cpu().contiguous() for k, v in net.named_parameters() if v.requires_grad}, str(path))


all_ids = list(range(len(words)))
best_loss = float('inf')
for epoch in range(CONT_EPOCHS):
    net.train(True)
    tot = 0.0
    for idx in DataLoader(all_ids, batch_size=BATCH, shuffle=True):
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
            pred, dur = net(tokens.input_ids[idx].to(DEVICE), tokens.attention_mask[idx].to(DEVICE))
        loss = objective_beta(pred.float(), dur.float(), y[idx].to(DEVICE), valid[idx].to(DEVICE), lengths[idx].to(DEVICE), beta=0.05)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tot += loss.item() * len(idx)
    sched.step()
    tr = tot / len(words)
    if tr < best_loss:
        best_loss = tr
        save_weights(RUN / 'motion.safetensors')
    if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == CONT_EPOCHS - 1:
        print(f'Epoch {epoch+1:03d}/{CONT_EPOCHS}  loss(b=.05) {tr:.4f} (best {best_loss:.4f})', flush=True)

shutil.copy2(ckpt_dir / 'text_motion.py', RUN / 'text_motion.py')
shutil.copy2(ckpt_dir / 'settings.json', RUN / 'settings.json')
shutil.copy2(ckpt_dir / 'stats.npz', RUN / 'stats.npz')
tokenizer.save_pretrained(RUN / 'tokenizer')
archive = shutil.make_archive(str(OUT / 'afroxlmr-sign-checkpoint'), 'zip', RUN)
print('Saved checkpoint:', archive, flush=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--slug", default="amharic-text-to-smplx-temporal-cont")
    parser.add_argument("--base-ckpt-kernel", default="amharic-text-to-smplx-temporal")
    parser.add_argument("--dataset", default="amharic-sign-targets")
    args = parser.parse_args()

    payload = {
        "slug": f"{args.user}/{args.slug}",
        "newTitle": "Amharic Text to SMPLX Temporal Cont",
        "text": json.dumps(make_notebook([PIP_CELL, TRAIN_CELL], gpu=True)),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "dockerImage": PINNED_GPU_DOCKER,
        "dockerPinningType": "original",
        "datasetDataSources": [f"{args.user}/{args.dataset}"],
        "competitionDataSources": [],
        "kernelDataSources": [f"{args.user}/{args.base_ckpt_kernel}"],
        "modelDataSources": [],
        "categoryIds": ["gpu"],
    }
    code, res = api_req("kernels/push", method="POST", data=payload)
    print(f"kernels/push -> {code}: {res}")
    if code not in (200, 201):
        raise RuntimeError(f"Push failed: {res}")


if __name__ == "__main__":
    main()
