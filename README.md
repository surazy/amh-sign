# Amh Sign — Amharic Text to 3D Ethiopian Sign Language (EthSL)

A research pipeline and Windows desktop studio that maps Amharic text and English gloss aliases to 3D **SMPL-X** motion for experimental Ethiopian Sign Language (EthSL) animation. The browser VRM viewer and the Windows clip-comparison tester are separate tools.

## Repository Structure

```text
amh-sign/
├── studio/                     # Windows 3D Sign AI Studio GUI & CLI
│   ├── amharic_sign_gui.py     # Tkinter + OpenGL/SMPL-X 3D studio (vocabulary preview, motion blending, and local CPU inference)
│   ├── infer_and_render.py     # CLI text-to-motion + optional MP4 rendering
│   ├── Open Amharic Sign AI.cmd
│   ├── requirements.txt
│   └── artifacts/              # Uncommitted runtime weights (afroxlmr-sign/, afro-xlmr-base/, vocab-signs.zip)
├── word-motion/                # TextMotion / TextMotionTemporal architectures & Kaggle/local training
│   ├── text_motion.py          # TextMotionTemporal (Cross-Attention Decoder) & TextMotionCosine
│   ├── Amharic_Text_to_SMPLX.ipynb
│   ├── word_motion.py
│   ├── neural_decoder.py
│   ├── render_motion.py
│   ├── glosses.json
│   └── README.md
├── smplx-tester/               # Interactive side-by-side clip viewer & offscreen SMPL-X mesh renderer
├── scripts/kaggle/             # Token-free Kaggle training, batch inference & base-backbone export scripts
├── data/                       # Lightweight manifests, homograph/outlier audit & multiword text splits
│   ├── vocabulary.csv
│   ├── homograph_and_outlier_audit.json
│   ├── evaluation.json
│   └── multiword/
└── src/ & public/              # Three.js VRM browser viewer prototype
```

## Model Benchmarks (1,611 Sense/Variant-Tagged Sequences)

Each model is evaluated over the aligned `1,611`-sequence dataset (`72` temporal steps, `387` channels: body, hands, MANO quaternions, `30` face landmarks):

| Run | Architecture | Trainable Params | Loss (`beta=0.15`) | Loss (`beta=1.0`) | Median Wrist Error | Median Finger Angle |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline v9 (`amharic-text-to-smplx`) | AfroXLM-R + Residual MLP + Cosine Basis | `90.3M` | `0.0867` | — | `0.0345` | `4.56°` |
| Resumed Cont v3 (`amharic-text-to-smplx-cont`) | AfroXLM-R + Residual MLP + Cosine Basis | `90.3M` | `0.0697` | `0.0321` | `0.0278` | `3.98°` |
| Temporal 180 ep (`amharic-text-to-smplx-temporal`) | AfroXLM-R + Temporal Transformer Decoder | `74.1M` | `0.0821` | `0.0372` | `0.0322` | `4.10°` |
| **Temporal Cont 380 ep (`amharic-text-to-smplx-temporal-cont`)** | **AfroXLM-R + Temporal Transformer Decoder** | **`74.1M`** | **`0.0562`** | **`0.0263`** | **`0.0250`** | **`3.02°`** |

These are motion-model metrics, not a measure of intelligibility or translation accuracy. See the [separate held-out evaluation](data/evaluation.json) and the [multiword dataset limitations](data/multiword/README.md).

## Quickstart

### 1. Windows 3D Sign AI Studio (GUI & CLI)

Run the following from the **repository root** in PowerShell:

```powershell
py -m venv .\studio\.venv
& ".\studio\.venv\Scripts\python.exe" -m pip install -r ".\studio\requirements.txt"
```

To provision the runtime assets, configure Kaggle authentication (`KAGGLE_API_TOKEN` or `~/.kaggle/access_token`) and run the downloader from the repository root. It writes the model checkpoint, base backbone and vocabulary archive to `studio/artifacts/`.

```powershell
& ".\studio\.venv\Scripts\python.exe" ".\scripts\kaggle\download_outputs.py"
```

For 3D renders, place the separately obtained `SMPLX_NEUTRAL_2020.npz` model in Downloads or configure it as described in the [SMPL-X tester setup](smplx-tester/README.md). Launch the GUI from the repository root:

```powershell
& ".\studio\Open Amharic Sign AI.cmd"
```

Or generate a motion file without rendering:

```powershell
& ".\studio\.venv\Scripts\python.exe" ".\studio\infer_and_render.py" "ሰላም" --out ".\studio\artifacts\selam.npz" --no-video
```

For MP4 rendering, omit `--no-video` and add `--video ".\studio\artifacts\selam.mp4"`. Once provisioned, the studio can use local or pre-generated assets. If required files are absent, the GUI may fall back to Kaggle and the CLI may fetch its configured base model. Initial provisioning requires network access.

### 2. Cloud Training & Vocabulary Generation (Kaggle)

Scripts under `scripts/kaggle/` read authentication exclusively from `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`:

```powershell
python scripts/kaggle/push_train_temporal.py
python scripts/kaggle/push_batch_inference.py
python scripts/kaggle/push_export_base.py
```

### 3. Browser VRM Viewer Prototype

```sh
npm install
npm run dev
```

In **Select Sign Motion**, choose **Baseline Landmark Tests → Selam (High-Fidelity RTMLib 3D - 172 frames)**. Wait for the motion to load, then press **Play**. The default HaMeR choice and the EthSL Dataset Signs choices reference generated files that are not included in a fresh checkout. Select the bundled Selam clip if Play is disabled after startup.

### 4. Windows comparison tool

The [SMPL-X tester](smplx-tester/README.md) compares a source signing clip side by side with avatar playback. It supports caption-based sign ranges and [paired source and avatar frame export](smplx-tester/TRAINING.md). It needs matching motion and source-video archives, which are separate from the browser demo assets. Verify permissions before sharing source footage or renders publicly.

## Notes & Disclaimers

- Model checkpoints (`*.safetensors`, `*.bpe.model`), dataset NPZ packages (`amharic-sign-targets.npz`), and pre-generated vocab ZIPs (`vocab-signs.zip`) exceed GitHub's file size limits and are intentionally excluded via `.gitignore`.
- Treat generated animations as research prototypes; fluent Ethiopian Sign Language signers should review handshapes, orientation, non-manual facial markers, and contextual meaning before educational or accessibility deployment.
