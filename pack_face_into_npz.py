"""Packs sparse Kalidokit face landmarks from *_hamer_landmarks.json into *_hamer_motion.npz
and builds a clean dataset_index.json for Text-to-Sign training.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATA_DIR = Path("public/ethsl_hamer")
KALIDOKIT_FACE_IDXS = sorted([
    21, 251, 397, 172,
    130, 133, 160, 159, 158, 144, 145, 153,
    263, 362, 387, 386, 385, 373, 374, 380,
    35, 244, 63, 105, 66, 229, 230, 231,
    265, 464, 293, 334, 296, 449, 450, 451,
    468, 473,
    13, 14, 61, 291,
])
FACE_IDX_STRS = [str(i) for i in KALIDOKIT_FACE_IDXS]
FACE_IDXS_ARR = np.array(KALIDOKIT_FACE_IDXS, dtype=np.int16)


def extract_gloss(stem: str) -> str:
    """Extracts the Amharic sign gloss from `<ytid>_seg<num>_<gloss>_hamer_motion`."""
    base = stem.removesuffix("_hamer_motion")
    parts = base.split("_", 2)
    return parts[2] if len(parts) >= 3 else base


def process_clip(npz_path_str: str) -> dict:
    npz_path = Path(npz_path_str)
    stem = npz_path.stem.removesuffix("_hamer_motion")
    json_path = npz_path.with_name(f"{stem}_hamer_landmarks.json")
    if not json_path.exists():
        return {"stem": stem, "status": "missing_json"}

    with np.load(npz_path) as data:
        payload = {k: data[k] for k in data.files}

    T = int(payload["pose3d"].shape[0])
    fps = float(payload["fps"]) if "fps" in payload else 25.0

    with open(json_path, "r", encoding="utf-8") as f:
        jdata = json.load(f)

    frames = jdata.get("frames", [])
    face_arr = np.zeros((T, len(KALIDOKIT_FACE_IDXS), 3), dtype=np.float16)
    face_valid = np.zeros(T, dtype=bool)

    for t in range(min(T, len(frames))):
        sp = frames[t].get("faceSparse")
        if not sp:
            continue
        for j, k_str in enumerate(FACE_IDX_STRS):
            pt = sp.get(k_str)
            if pt is not None and len(pt) >= 3:
                face_arr[t, j, 0] = pt[0]
                face_arr[t, j, 1] = pt[1]
                face_arr[t, j, 2] = pt[2]
        face_valid[t] = True

    payload["face_sparse"] = face_arr
    payload["face_valid"] = face_valid
    payload["face_indices"] = FACE_IDXS_ARR

    tmp_path = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    os.replace(tmp_path, npz_path)

    l_cov = float(np.any(payload["left_hand3d"] != 0, axis=(1, 2)).mean()) if T else 0.0
    r_cov = float(np.any(payload["right_hand3d"] != 0, axis=(1, 2)).mean()) if T else 0.0
    f_cov = float(face_valid.mean()) if T else 0.0

    return {
        "stem": stem,
        "gloss": extract_gloss(npz_path.stem),
        "npz": npz_path.name,
        "frames": T,
        "fps": round(fps, 2),
        "face_cov": round(f_cov, 3),
        "left_cov": round(l_cov, 3),
        "right_cov": round(r_cov, 3),
        "status": "ok",
    }


def main():
    npz_files = sorted(str(p) for p in DATA_DIR.glob("*_hamer_motion.npz"))
    print(f"Packing faceSparse into {len(npz_files)} .npz files...")

    records = []
    missing = 0
    with ProcessPoolExecutor() as pool:
        for i, res in enumerate(pool.map(process_clip, npz_files, chunksize=32), 1):
            if res["status"] == "ok":
                res.pop("status")
                records.append(res)
            else:
                missing += 1
            if i % 300 == 0 or i == len(npz_files):
                print(f"Processed {i}/{len(npz_files)}...")

    index_path = DATA_DIR / "dataset_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    total_frames = sum(r["frames"] for r in records)
    avg_face = sum(r["face_cov"] for r in records) / max(len(records), 1)
    print(f"Done! Updated {len(records)} .npz files (missing JSON: {missing}).")
    print(f"Total frames: {total_frames}, Mean face coverage: {avg_face:.1%}")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
