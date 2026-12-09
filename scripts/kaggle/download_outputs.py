"""Download trained Temporal Transformer weights, offline AfroXLM-R backbone, and 1,611-sign vocabulary into studio/artifacts/."""
import argparse
import os
import zipfile
from pathlib import Path

from kaggle_api import DEFAULT_USERNAME, api_req, download_stream

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "studio" / "artifacts"


def fetch_file(user: str, slug: str, filename: str, dest: Path, expected_zip: bool = False):
    code, out_res = api_req(f"kernels/output?userName={user}&kernelSlug={slug}")
    if code != 200 or not isinstance(out_res, dict):
        raise RuntimeError(f"Failed to query {user}/{slug} outputs ({code}): {out_res}")
    url = next((f["url"] for f in out_res.get("files", []) if f.get("fileName") == filename), None)
    if not url:
        raise FileNotFoundError(f"{filename} not found in {user}/{slug} outputs")
    download_stream(url, dest, expected_zip=expected_zip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--train-slug", default="amharic-text-to-smplx-temporal-cont")
    parser.add_argument("--infer-slug", default="amharic-sign-batch-inference")
    parser.add_argument("--base-slug", default="amharic-sign-export-base")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    ckpt_zip = out / "afroxlmr-sign-checkpoint.zip"
    fetch_file(args.user, args.train_slug, "afroxlmr-sign-checkpoint.zip", ckpt_zip, expected_zip=True)
    with zipfile.ZipFile(ckpt_zip) as zf:
        zf.extractall(out / "afroxlmr-sign")

    base_zip = out / "afro-xlmr-base.zip"
    fetch_file(args.user, args.base_slug, "afro-xlmr-base.zip", base_zip, expected_zip=True)
    with zipfile.ZipFile(base_zip) as zf:
        zf.extractall(out / "afro-xlmr-base")

    fetch_file(args.user, args.infer_slug, "vocab-signs.zip", out / "vocab-signs.zip", expected_zip=True)
    print(f"Studio artifacts ready in {out}")


if __name__ == "__main__":
    main()
