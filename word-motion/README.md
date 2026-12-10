# Amharic word-to-sign motion

Generate a sign by entering a covered Amharic word or phrase. The output NPZ contains 25 fps body and hand landmarks, left and right MANO axis-angle rotations, and sparse face landmarks. The optional video renders the generated motion with the SMPL-X tester.

## Generate a word

In the current workspace, run this PowerShell command from the directory containing `amh-sign`, `outputs`, and `work`.

```powershell
& .\work\smplx-env\Scripts\python.exe .\amh-sign\word-motion\word_motion.py generate "ልጅ" --model .\outputs\word-motion\word-motion.npz --out .\outputs\word-motion\my-sign.npz --video .\outputs\word-motion\my-sign.mp4
```

`vocabulary.csv` lists the accepted spellings, variants, and training examples. Add `--variant 2` for words with a second demonstration. Omit `--video` to generate the numeric motion with NumPy alone. Video rendering uses the tester's Windows dependencies and the official model in Downloads. To generate the entire vocabulary, use `generate-all --model CHECKPOINT --out generated-signs.zip`. The archive includes a UTF-8 index and one default NPZ per word.

## Train

```powershell
$archive = (Get-ChildItem "$env:USERPROFILE\Downloads\ethsl_hamer*.zip" | Select-Object -First 1).FullName
& .\work\smplx-env\Scripts\python.exe .\amh-sign\word-motion\word_motion.py train --manifest .\outputs\training-frames\frames.csv --archive $archive --out .\outputs\word-motion
```

Training joins the frame manifest to the corresponding HaMeR arrays at the original frame indices. Only eligible continuous sign intervals enter training. Reviewed English glosses map to Amharic through `glosses.json`. Other labels retain their manifest spelling. Visually identical spellings or ambiguous meanings can have multiple variants.

Each demonstration is aligned to 72 points in time. Missing tracking samples are interpolated within the sign. An orthogonal temporal basis and a learned motion projection compress the trajectories. A shared neural decoder learns word embeddings, variant offsets, and a nonlinear transformation into motion coefficients over 100 full-batch Adam updates. Inference decodes the selected word and variant and resamples to the demonstration duration.

## Reading the evaluation

Four whole source recordings are held out for evaluation. The conditional model can be scored on held-out signs only when their word is present in the remaining recordings. Wrist error measures shoulder-relative 2D distance in shoulder widths. Finger rotation error measures the angular difference between matching MANO joints in degrees. Each evaluated sign contributes one mean to each reported held-out metric. These measurements compare motions at equal normalized time. A fluent Ethiopian Sign Language signer should assess handshape, orientation, contact, and meaning. The distributed checkpoint is subsequently fitted on all eligible intervals.
