# Training frames

Start with `frames.csv` (UTF-8). Each row identifies one original video frame, its matching raised-hand avatar frame, and the corresponding row of the HaMeR motion file. Each image directory has one ZIP per clip. The same JPEG member name identifies the same instant in both ZIPs.

For example, `ልጅ-Child__jFIqV04G4Bc-s059__f000079.jpg` is source frame 79, 3.12 seconds into clip 059. It is motion index 78 in the NPZ. Frame numbering stays tied to the original full recording segment when one clip contains several signs.

## Using the labels

Use rows with `use_for_sign_training=1` for labelled examples. Sort by `source_frame` within each `(clip_id, part)` to reconstruct a sign sequence. Keep all frames from the same source recording together when creating validation and test splits. The `source_video` column identifies that recording.

`filename_label` comes from the archived clip name. `caption_range` uses a selected interval in the caption manifest. Labels retain the available Amharic or English wording. The `fragment` and `excluded_edge` rows preserve the remaining source frames for traceability. The original videos have captions burned into the pixels. Mask the captions when training or evaluating a visual sign recognizer so it cannot read its target label.

## Reading a pair in Python

Run this from the folder containing `frames.csv`. The manifest also records the exact `motion_member` within the downloaded HaMeR ZIP.

```python
import csv
import io
import zipfile
from pathlib import Path
from PIL import Image

with open("frames.csv", encoding="utf-8-sig", newline="") as stream:
    row = next(r for r in csv.DictReader(stream) if r["use_for_sign_training"] == "1")

def load_frame(kind):
    with zipfile.ZipFile(Path(kind) / row["frame_archive"]) as clip:
        with Image.open(io.BytesIO(clip.read(row["image_member"]))) as image:
            return image.convert("RGB")

original = load_frame("original")
avatar = load_frame("avatar")
```
