"""Upload data/sentence_translation splits as a private Kaggle dataset (uses KAGGLE_API_TOKEN or ~/.kaggle/access_token)."""
import argparse
import time
import urllib.request
import zipfile
from pathlib import Path

from kaggle_api import DEFAULT_USERNAME, api_req

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "sentence_translation"


def upload_blob(path: Path) -> str:
    size = path.stat().st_size
    mtime = int(path.stat().st_mtime)
    code, res = api_req(
        "blobs/upload",
        method="POST",
        data={"type": "DATASET", "name": path.name, "contentLength": size, "lastModifiedEpochSeconds": mtime},
    )
    if code != 200:
        raise RuntimeError(f"blobs/upload failed ({code}): {res}")
    put_req = urllib.request.Request(res["createUrl"], data=path.read_bytes(), method="PUT")
    put_req.add_header("Content-Length", str(size))
    put_req.add_header("Content-Type", "application/octet-stream")
    with urllib.request.urlopen(put_req, timeout=300) as resp:
        print(f"Uploaded {path.name} ({size} bytes) -> GCS HTTP {resp.status}", flush=True)
    return res["token"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=DEFAULT_USERNAME)
    parser.add_argument("--slug", default="amharic-sentence-translation")
    args = parser.parse_args()

    zip_path = DATA_DIR / "amharic-sentence-translation.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "stats.json"):
            zf.write(DATA_DIR / fname, arcname=fname)
    print(f"Packed {zip_path.name}: {zip_path.stat().st_size} bytes", flush=True)

    blob_token = upload_blob(zip_path)
    code, _ = api_req(f"datasets/view/{args.user}/{args.slug}")
    if code == 200:
        vc, vres = api_req(
            f"datasets/create/version/{args.user}/{args.slug}",
            method="POST",
            data={"versionNotes": "Update sentence translation dataset", "files": [{"token": blob_token}], "convertToCsv": False},
        )
        print(f"datasets/create/version -> {vc}: {vres}")
        if vc not in (200, 201):
            raise RuntimeError(f"Version update failed: {vres}")
    else:
        cc, cres = api_req(
            "datasets/create/new",
            method="POST",
            data={
                "ownerSlug": args.user,
                "slug": args.slug,
                "title": "Amharic Sentence to EthSL Gloss",
                "isPrivate": True,
                "licenses": [{"name": "CC0-1.0"}],
                "files": [{"token": blob_token}],
                "convertToCsv": False,
            },
        )
        print(f"datasets/create/new -> {cc}: {cres}")
        if cc not in (200, 201):
            raise RuntimeError(f"Dataset creation failed: {cres}")

    for _ in range(25):
        sc, status = api_req(f"datasets/status/{args.user}/{args.slug}")
        print(f"Dataset status ({sc}): {status}", flush=True)
        if isinstance(status, str) and "ready" in status.lower():
            break
        if isinstance(status, dict) and str(status.get("status", "")).lower() == "ready":
            break
        time.sleep(3)
    zip_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
