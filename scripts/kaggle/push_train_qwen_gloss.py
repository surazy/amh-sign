"""Push Qwen2.5-1.5B-Instruct LoRA Amharic-to-EthSL translator training to Kaggle T4 GPU."""
import argparse
import json

from kaggle_api import DEFAULT_USERNAME, PINNED_GPU_DOCKER, api_req, make_notebook

PIP_CELL = '%pip uninstall -y -q torchao\n%pip install -q "transformers>=4.49,<5" "peft>=0.13,<0.16" accelerate safetensors sentencepiece\n'

TRAIN_CELL = r"""import json, math, random, shutil, time
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

SEED = 42
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EPOCHS = 2
BATCH = 4
GRAD_ACCUM = 8
LR = 2e-4
MAX_LEN = 160
MAX_PER_SYNTH_FAMILY = 900
OUT = Path("/kaggle/working")
ADAPTER_DIR = OUT / "qwen-ethsl-lora"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "", flush=True)

data_dir = sorted(Path("/kaggle/input").rglob("train.jsonl"))[0].parent
print("Dataset dir:", data_dir, flush=True)


def read_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


tr_raw = read_jsonl(data_dir / "train.jsonl")
va_raw = read_jsonl(data_dir / "validation.jsonl")
te_raw = read_jsonl(data_dir / "test.jsonl")

# Balance synthetic families + upsample real human CESLR & motion-practice examples
rng = random.Random(SEED)
by_fam = defaultdict(list)
for r in tr_raw:
    by_fam[r.get("family", "other")].append(r)

balanced_train = []
for fam, items in sorted(by_fam.items()):
    if fam == "ceslr_human":
        balanced_train.extend(items * 15)
    elif fam == "motion_practice":
        balanced_train.extend(items * 3)
    else:
        rng.shuffle(items)
        balanced_train.extend(items[:MAX_PER_SYNTH_FAMILY])
rng.shuffle(balanced_train)
print(f"Raw train={len(tr_raw)} -> Balanced epoch rows={len(balanced_train)} | val={len(va_raw)} | test={len(te_raw)}", flush=True)

PROMPT_HDR = "Convert the Amharic sentence to Ethiopian Sign Language gloss format.\nAmharic: "


def format_target(row: dict) -> str:
    units = row.get("lexical_units")
    if units:
        return f"{row['target_text']} || Signs: {' | '.join(units)}"
    return row["target_text"]


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"


class GlossDataset(Dataset):
    def __init__(self, rows):
        self.samples = []
        for r in rows:
            prompt = f"<|im_start|>user\n{PROMPT_HDR}{r['amharic']}<|im_end|>\n<|im_start|>assistant\n"
            answer = f"{format_target(r)}<|im_end|>"
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            a_ids = tokenizer.encode(answer, add_special_tokens=False)
            ids = (p_ids + a_ids)[:MAX_LEN]
            labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
            self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate(batch):
    max_l = max(len(x[0]) for x in batch)
    pad_id = tokenizer.pad_token_id
    input_ids, attn, labels = [], [], []
    for ids, lbl in batch:
        pad = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn.append([1] * len(ids) + [0] * pad)
        labels.append(lbl + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


train_ds = GlossDataset(balanced_train)
val_synth = [r for r in va_raw if r.get("source") == "synthetic_ethsl"][:250]
val_real = [r for r in va_raw if r.get("source") != "synthetic_ethsl"]
val_ds = GlossDataset(val_real + val_synth)

torch.manual_seed(SEED)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
base_model.config.use_cache = False

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(base_model, lora_cfg).to(DEVICE)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, collate_fn=collate)
total_steps = max(1, (len(loader) // GRAD_ACCUM) * EPOCHS)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
warmup = max(20, int(0.06 * total_steps))


def lr_fn(step):
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))


def eval_loss():
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for ids, attn, lbl in val_loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                loss = model(input_ids=ids.to(DEVICE), attention_mask=attn.to(DEVICE), labels=lbl.to(DEVICE)).loss
            tot += float(loss.item()) * len(ids)
            n += len(ids)
    return tot / max(1, n)


best_val = float("inf")
t0 = time.time()
global_step = 0
print(f"Initial val loss: {eval_loss():.4f}", flush=True)

for ep in range(EPOCHS):
    model.train()
    opt.zero_grad(set_to_none=True)
    run_loss = 0.0
    for step, (ids, attn, lbl) in enumerate(loader):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            loss = model(input_ids=ids.to(DEVICE), attention_mask=attn.to(DEVICE), labels=lbl.to(DEVICE)).loss / GRAD_ACCUM
        scaler.scale(loss).backward()
        run_loss += float(loss.item()) * GRAD_ACCUM
        if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(loader):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            global_step += 1
            if global_step % 100 == 0:
                print(f"[{int(time.time()-t0)}s] ep {ep+1}/{EPOCHS} step {global_step}/{total_steps} tr_loss={run_loss/(step+1):.4f}", flush=True)
    vl = eval_loss()
    torch.cuda.empty_cache()
    print(f"Epoch {ep+1}/{EPOCHS} finished: train_loss={run_loss/len(loader):.4f} val_loss={vl:.4f}", flush=True)
    if vl < best_val:
        best_val = vl
        model.save_pretrained(ADAPTER_DIR)
        tokenizer.save_pretrained(ADAPTER_DIR)

# Free training graph before loading best adapter cleanly for held-out evaluation
del model, base_model, opt, sched, scaler
import gc
gc.collect()
torch.cuda.empty_cache()

from peft import PeftModel
eval_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16).to(DEVICE)
eval_model = PeftModel.from_pretrained(eval_base, ADAPTER_DIR).to(DEVICE)
eval_model.eval()
tokenizer.padding_side = "left"


def predict_batch(texts):
    prompts = [f"<|im_start|>user\n{PROMPT_HDR}{t}<|im_end|>\n<|im_start|>assistant\n" for t in texts]
    inp = tokenizer(prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        out = eval_model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    preds = []
    prompt_len = inp.input_ids.shape[1]
    for seq in out:
        txt = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
        ethsl = txt.split("|| Signs:")[0].strip()
        signs = [s.strip() for s in txt.split("|| Signs:")[1].split("|") if s.strip()] if "|| Signs:" in txt else []
        preds.append((txt, ethsl, signs))
    return preds


eval_rows = (
    [r for r in va_raw if r.get("source") != "synthetic_ethsl"]
    + [r for r in te_raw if r.get("source") != "synthetic_ethsl"]
    + [r for r in te_raw if r.get("source") == "synthetic_ethsl"][:120]
)

results = []
for i in range(0, len(eval_rows), 16):
    chunk = eval_rows[i : i + 16]
    preds = predict_batch([r["amharic"] for r in chunk])
    for r, (raw_pred, ethsl, signs) in zip(chunk, preds):
        results.append({
            "source": r.get("source"),
            "family": r.get("family"),
            "amharic": r["amharic"],
            "expected_target": r["target_text"],
            "pred_target": ethsl,
            "expected_units": r.get("lexical_units"),
            "pred_units": signs,
            "raw_pred": raw_pred,
            "target_exact": ethsl == r["target_text"],
        })

for src in ("ceslr_validation", "ceslr_test", "motion_practice_validation", "motion_practice_test", "synthetic_ethsl"):
    sub = [x for x in results if x["source"] == src]
    if sub:
        ex = sum(1 for x in sub if x["target_exact"])
        print(f"Eval {src}: exact {ex}/{len(sub)} ({100*ex/len(sub):.1f}%)", flush=True)

(OUT / "qwen_eval_predictions.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
archive = shutil.make_archive(str(OUT / "qwen-ethsl-lora"), "zip", ADAPTER_DIR)
print("Saved HuggingFace-ready LoRA adapter zip:", archive, flush=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--slug", default="amharic-sentence-to-ethsl-qwen2-5-1-5b-lora")
    parser.add_argument("--dataset", default="amharic-sentence-translation")
    args = parser.parse_args()

    payload = {
        "slug": f"{args.user}/{args.slug}",
        "newTitle": "Amharic Sentence to EthSL Qwen2.5-1.5B LoRA",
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
        "kernelDataSources": [],
        "modelDataSources": [],
        "categoryIds": ["gpu"],
    }
    code, res = api_req("kernels/push", method="POST", data=payload)
    print(f"kernels/push -> {code}: {res}")
    if code not in (200, 201):
        raise RuntimeError(f"Push failed: {res}")


if __name__ == "__main__":
    main()
