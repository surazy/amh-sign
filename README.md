# Amh Sign

A browser prototype that plays sign-language motion on a 3D VRM avatar. The viewer uses Three.js to render the avatar and retargets recorded motion to its arm, hand, finger, and facial controls.

## Run locally

```sh
git clone https://github.com/surazy/amh-sign.git
cd amh-sign
npm install
npm run dev
```

Open the local URL printed by Vite. Use `npm run build` to make a static build, then `npm run preview` to inspect it locally.

### Try the bundled demo

In **Select Sign Motion**, choose **Baseline Landmark Tests → Selam (High-Fidelity RTMLib 3D - 172 frames)**. Wait for the motion to load, then press **Play**. The default HaMeR choice and the EthSL Dataset Signs choices reference generated files that are not included in a fresh checkout. Select the bundled Selam clip if Play is disabled after startup.

## Windows comparison tool

The separate [SMPL-X tester](https://github.com/surazy/amh-sign/blob/main/smplx-tester/README.md) plays a source signing clip next to its avatar animation for frame-by-frame comparison. It supports caption-based playback ranges, adjusts hand lift near contact, and can export paired source and avatar frames. See the [frame export and label notes](https://github.com/surazy/amh-sign/blob/main/smplx-tester/TRAINING.md).

The tester requires a separately obtained SMPL-X model and matching motion and source-video archives. These inputs are not required for the browser demo above. Check model and source-footage rights before sharing footage or renders publicly.

## Where to look

- [Viewer and playback](src/main.js)
- [Motion retargeting](src/retarget.js)
- [Facial data preprocessing](pack_face_into_npz.py)
- [Experimental voice-to-sign notebook](voice-to-sign-pipeline.ipynb)

The viewer and notebook are prototypes. The repository does not establish that arbitrary speech or text can be translated accurately into Ethiopian Sign Language. Treat the animations as demonstrations, and validate individual signs with fluent signers before using them in educational or accessibility materials. Check permissions before redistributing any source clips or avatar assets.
