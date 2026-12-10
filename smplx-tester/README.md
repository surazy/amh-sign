# SMPL-X sign tester

The Windows tester plays the original sign video beside its SMPL-X animation. Search by sign or clip ID. The first run prepares comparison videos in the background. Sign ranges split reviewed multi-word clips for playback. The renderer lifts the hands up to 12 mm and reduces the lift close to contact.

From this directory, create the Python environment and install the tester dependencies.

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Place the official `SMPLX_NEUTRAL_2020.npz`, the `ethsl_hamer*.zip` motion archive, and the matching `clips-*.zip` originals in your Downloads folder. Double-click **Open SMPL-X Tester.cmd**. The bundled caption ranges and clip audit refer to the Amharic sign dataset used for this version.

To export training frames, start the tester at least once to initialize its catalog and begin rendering. Run the following from this directory.

```powershell
.\.venv\Scripts\python training_frames.py manifest
.\.venv\Scripts\python training_frames.py original
.\.venv\Scripts\python training_frames.py avatar
```

The avatar export waits for the rendered clips. Images and the frame manifest are written under `training-frames/`. The video cache is stored in `../work/playback-cache/`. [Training labels and Python loading example](TRAINING.md)
