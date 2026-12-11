"""Stage-1 Amharic-sentence -> EthSL sign-gloss translator (local Qwen LoRA / Hugging Face / rule fallback)."""
import os
import re
import unicodedata
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT_HDR = "Convert the Amharic sentence to Ethiopian Sign Language gloss format.\nAmharic: "

ETHIOPIC_NORM = str.maketrans({
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
})


def normalize_amharic_surface(text: str) -> str:
    cleaned = re.sub(r"[።፣፤፥፦፧፨?!.,;:\"()\[\]]+", " ", unicodedata.normalize("NFC", text))
    return " ".join(cleaned.split())


def rule_normalize_to_ethsl(text: str) -> list[str]:
    """Fast deterministic EthSL token cleaner (fallback when Qwen adapter is not loaded)."""
    text = normalize_amharic_surface(text)
    tokens = []
    for raw in text.split():
        # Split trailing conjunction -ና when length > 2 and keep tokens clean
        t = raw
        if len(t) > 2 and t.endswith("ና") and t not in ("እና", "ሁሉም", "ጤና", "ቡና", "መኪና"):
            t = t[:-1]
        if t in ("ወደ", "እና"):
            continue
        tokens.append(t)
    return tokens


class QwenGlossTranslator:
    """Loads the fine-tuned Qwen2.5-1.5B LoRA adapter (local dir or Hugging Face repo ID)."""

    def __init__(self, adapter_source: str | Path, base_model: str = BASE_MODEL, token: str | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        src = str(adapter_source)
        hf_tok = token or os.environ.get("HF_TOKEN") or None
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(src, token=hf_tok)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, token=hf_tok)
        self.model = PeftModel.from_pretrained(base, src, token=hf_tok).to(self.device).eval()

    def translate(self, amharic: str) -> tuple[str, list[str]]:
        import torch

        prompt = f"<|im_start|>user\n{PROMPT_HDR}{amharic.strip()}<|im_end|>\n<|im_start|>assistant\n"
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        decoded = self.tokenizer.decode(out[0][inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        ethsl = decoded.split("|| Signs:")[0].strip()
        signs = [s.strip() for s in decoded.split("|| Signs:")[1].split("|") if s.strip()] if "|| Signs:" in decoded else ethsl.split()
        return ethsl, signs
