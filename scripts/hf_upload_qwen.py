"""Upload the trained Qwen2.5-1.5B EthSL LoRA adapter to Hugging Face Hub (uses HF_TOKEN or cached HF login)."""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTER = REPO_ROOT.parent / "outputs" / "cloud-training" / "kaggle-output" / "qwen-ethsl-lora"

MODEL_CARD = """---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
tags:
- ethiopian-sign-language
- amharic
- sign-language
- qwen2.5
- lora
language:
- am
---

# Qwen2.5-1.5B-Instruct EthSL Sentence-to-Gloss LoRA

Fine-tuned with PEFT LoRA (`r=16`, `lora_alpha=32`, `18.5M` trainable parameters) on `20,163` Amharic -> Ethiopian Sign Language (EthSL) gloss pairs from the `amh-sign` project.

## Prompt Format

```text
<|im_start|>user
Convert the Amharic sentence to Ethiopian Sign Language gloss format.
Amharic: እንጀራ በላሁ።<|im_end|>
<|im_start|>assistant
```

Output:

```text
እኔ እንጀራ በላሁ || Signs: አኔ | እንጀራ | መመገብ
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="Target Hugging Face Hub repo ID, e.g. surazy/qwen2.5-1.5b-ethsl-lora")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    args = parser.parse_args()

    if not (args.adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {args.adapter_dir}")

    readme = args.adapter_dir / "README.md"
    readme.write_text(MODEL_CARD, encoding="utf-8")

    token = os.environ.get("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload Qwen2.5-1.5B EthSL sentence-to-gloss LoRA adapter",
    )
    print(f"Uploaded {args.adapter_dir} -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
