"""Render a generated motion NPZ with the existing Windows SMPL-X tester."""
import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def render(source, output):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'smplx-tester'))
    from avatar_motion import draw_mesh, render_meshes
    from offscreen_renderer import OffscreenRenderer
    with np.load(source,allow_pickle=False) as data:
        motion={k:data[k] for k in data.files}
    motion['face']=[{str(k):p.tolist() for k,p in zip(motion['face_ids'],row) if p.any()}
                    for row in motion['face_xyz']]
    try:
        renderer=OffscreenRenderer()
    except (OSError,RuntimeError):
        renderer=None
    output.parent.mkdir(exist_ok=True,parents=True)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s','640x550','-r',str(float(motion['fps'])),'-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for mesh in render_meshes(motion):
            frame=renderer.render(mesh) if renderer else draw_mesh(mesh).convert('RGB').tobytes()
            encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',type=Path)
    parser.add_argument('video',type=Path)
    args=parser.parse_args()
    render(args.motion,args.video)
