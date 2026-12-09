# Amh Sign — Amharic Text to 3D Ethiopian Sign Language (EthSL)

End-to-end pipeline and offline desktop studio for converting Amharic text (and English gloss aliases) into 3D **SMPL-X** upper-body, hand, MANO finger rotation, and facial expression motion for Ethiopian Sign Language.

## Repository Structure

```text
amh-sign/
├── studio/                     # Offline 3D Sign AI Studio GUI & CLI
│   ├── amharic_sign_gui.py     # Tkinter + OpenGL/SMPL-X 3D studio (1,611 signs, sentence SLERP blending, offline CPU AI)
│   ├── infer_and_render.py     # CLI offline text-to-motion + MP4 rendering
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

## Model Benchmarks (All 1,611 Sense/Variant-Tagged Signs)

Each model is evaluated over the aligned `1,611`-sequence dataset (`72` temporal steps, `387` channels: body, hands, MANO quaternions, `30` face landmarks):

| Run | Architecture | Trainable Params | Loss (`beta=0.15`) | Loss (`beta=1.0`) | Median Wrist Error | Median Finger Angle |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline v9 (`amharic-text-to-smplx`) | AfroXLM-R + Residual MLP + Cosine Basis | `90.3M` | `0.0867` | — | `0.0345` | `4.56°` |
| Resumed Cont v3 (`amharic-text-to-smplx-cont`) | AfroXLM-R + Residual MLP + Cosine Basis | `90.3M` | `0.0697` | `0.0321` | `0.0278` | `3.98°` |
| Temporal 180 ep (`amharic-text-to-smplx-temporal`) | AfroXLM-R + Temporal Transformer Decoder | `74.1M` | `0.0821` | `0.0372` | `0.0322` | `4.10°` |
| **Temporal Cont 380 ep (`amharic-text-to-smplx-temporal-cont`)** | **AfroXLM-R + Temporal Transformer Decoder** | **`74.1M`** | **`0.0562`** | **`0.0263`** | **`0.0250`** | **`3.02°`** |

## Quickstart

### 1. Offline 3D Sign AI Studio (GUI & CLI)

Install Python dependencies into a virtual environment inside `studio/`:

```powershell
cd studio
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the large runtime artifacts (checkpoint `afroxlmr-sign-checkpoint.zip`, offline fp16 base backbone `afro-xlmr-base.zip`, and pre-generated `1,611`-sign archive `vocab-signs.zip`) from Kaggle into `studio/artifacts/`:

```powershell
# Set KAGGLE_API_TOKEN or place your token in ~/.kaggle/access_token
python scripts/kaggle/download_outputs.py
```

Make sure `SMPLX_NEUTRAL_2020.npz` is placed in your `Downloads` folder (or configured for [smplx-tester](smplx-tester/README.md)), then launch the desktop GUI:

```powershell
.\studio\"Open Amharic Sign AI.cmd"
```

Or run single-phrase offline CLI inference + MP4 rendering:

```powershell
.\studio\.venv\Scripts\python.exe .\studio\infer_and_render.py "ሰላም" --out .\studio\artifacts\selam.npz --video .\studio\artifacts\selam.mp4
```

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

## Notes & Disclaimers

- Model checkpoints (`*.safetensors`, `*.bpe.model`), dataset NPZ packages (`amharic-sign-targets.npz`), and pre-generated vocab ZIPs (`vocab-signs.zip`) exceed GitHub's file size limits and are intentionally excluded via `.gitignore`.
- Treat generated animations as research prototypes; fluent Ethiopian Sign Language signers should review handshapes, orientation, non-manual facial markers, and contextual meaning before educational or accessibility deployment.
