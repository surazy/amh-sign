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

## Where to look

- [Viewer and playback](src/main.js)
- [Motion retargeting](src/retarget.js)
- [Facial data preprocessing](pack_face_into_npz.py)
- [Experimental voice-to-sign notebook](voice-to-sign-pipeline.ipynb)

The viewer and notebook are prototypes. The repository does not establish that arbitrary speech or text can be translated accurately into Ethiopian Sign Language. Treat the animations as demonstrations, and validate individual signs with fluent signers before using them in educational or accessibility materials. Check permissions before redistributing any source clips or avatar assets.
