"""Read the source recording paired with a motion file in the Downloads archives."""
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import zipfile

import imageio_ffmpeg
from PIL import Image


class OriginalClips:
    def __init__(self, directory):
        self.entries = {}
        for path in sorted(directory.glob("clips-*.zip")):
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if member.lower().endswith(".mp4"):
                        self.entries[Path(member).stem] = (path, member)

    def frames(self, motion_name, size):
        # The archive contains some duplicate motion files with a "(1)" suffix.
        stem = Path(motion_name).stem.rsplit("_hamer_motion", 1)[0]
        if stem not in self.entries:
            raise FileNotFoundError("Matching original clip was not found in Downloads.")
        archive_path, member = self.entries[stem]
        width, height = size
        scaling = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x14212e")
        with TemporaryDirectory(prefix="smplx-clip-") as directory:
            # MP4 decoding needs a seekable file. Only stage the active clip.
            path = Path(directory) / "original.mp4"
            with zipfile.ZipFile(archive_path) as archive, archive.open(member) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            decoder = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", scaling, "-fps_mode", "passthrough"])
            with closing(decoder):
                next(decoder)  # stream metadata
                for frame in decoder:
                    # Keep one clip available for looping without retaining a large
                    # uncompressed RGB buffer for every source frame.
                    image = Image.frombytes("RGB", size, frame)
                    encoded = BytesIO()
                    image.save(encoded, format="JPEG", quality=90)
                    yield encoded.getvalue()
