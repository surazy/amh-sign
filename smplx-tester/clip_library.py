"""Build and reuse a local library of synchronized comparison videos."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
import hashlib
import gzip
import json
import msvcrt
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
import zipfile

import imageio_ffmpeg
from original_clips import OriginalClips
from mesh_report import MeshReport

HERE = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"
BASE = HERE.parent / "work" / "playback-cache"
ARCHIVE = next(DOWNLOADS.glob("ethsl_hamer*.zip"))
WORKERS = min(4, max(1,(os.cpu_count() or 2)//2))


def library_path():
    signature = hashlib.sha256(b"paired-video-format-v1")
    for filename in ("avatar_motion.py","upper_body_motion.py","finger_clearance.py","offscreen_renderer.py","contact_adjustment.py","contact-adjustments.json"):
        signature.update((HERE / filename).read_bytes())
    for path in [ARCHIVE, DOWNLOADS/"SMPLX_NEUTRAL_2020.npz", *sorted(DOWNLOADS.glob("clips-*.zip"))]:
        stat = path.stat()
        signature.update(f"{path.name} {stat.st_size} {stat.st_mtime_ns}".encode())
    digest = signature.hexdigest()
    for marker in BASE.glob("*/render-signature.txt"):
        if marker.read_text().strip() == digest:
            return marker.parent
    return BASE / digest[:16]


def database(folder):
    con=sqlite3.connect(folder/"catalog.sqlite",timeout=20)
    return con


def initialize(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with closing(database(folder)) as con:
        con.execute("pragma journal_mode=WAL")
        con.execute("""create table if not exists clips (
            id integer primary key, name text unique, state text default 'queued',
            priority real default 0, tries integer default 0, error text,
            frames integer, fps real)""")
        if not con.execute("select 1 from clips limit 1").fetchone():
            with zipfile.ZipFile(ARCHIVE) as archive:
                names=sorted(n for n in archive.namelist() if n.endswith(".npz"))
            with con:
                con.executemany("insert or ignore into clips(name) values (?)",[(n,) for n in names])
                # Prepare the signs used for the comparison tests first.
                for i,seg in enumerate([1,2,5,8]):
                    con.execute("update clips set priority=? where name like ?",(5-i,f"%/3PZRau8NEUY_seg{seg:03d}_%"))
                con.execute("update clips set priority=6 where id=1")


def worker_start():
    global renderer, clips, archive
    from offscreen_renderer import OffscreenRenderer
    try:
        renderer=OffscreenRenderer()
    except (OSError,RuntimeError):
        renderer=None
    clips=OriginalClips(DOWNLOADS)
    archive=zipfile.ZipFile(ARCHIVE)


def build(folder, clip_id, name):
    import numpy as np
    from avatar_motion import load_clip, render_meshes, draw_mesh, weights, joints, crossing_pairs, FINGER_FACES, clearance_shifts
    # Estimate anatomical joint centers from nearby surface vertices. Report these
    # as projected mesh proxies rather than ground-truth joint centers.
    from contact_adjustment import measured_clearance
    from avatar_motion import vertices
    groups=[np.argsort(np.linalg.norm(vertices-joints[k],axis=1))[:12] for k in (16,17,20,21)]
    centers=np.array([vertices[g].mean(0) for g in groups])
    offsets=joints[[16,17,20,21]]-centers
    tips=([5361,4933,5058,5169,5286],[8079,7669,7794,7905,8022])
    frame_checks=[]
    front=None
    clip=load_clip(archive,name)
    fps=float(clip["fps"])
    count=len(clip["pose3d"])
    if not count or not (0<fps<=240):
        raise ValueError("Invalid motion timing")
    final=Path(folder)/f"{clip_id}.mp4"
    with TemporaryDirectory(prefix="render-",dir=folder) as scratch:
        tmp=Path(scratch)
        entry=clips.entries.get(Path(name).stem.rsplit("_hamer_motion",1)[0])
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error",
             "-filter_complex_threads","1","-f","rawvideo","-pixel_format","rgb24",
             "-video_size","640x550","-framerate",str(fps),"-i","pipe:0"]
        if entry:
            path, member=entry
            with zipfile.ZipFile(path) as sources, sources.open(member) as src, (tmp/"source.mp4").open("wb") as dst:
                shutil.copyfileobj(src,dst)
            cmd+=["-threads","1","-i",str(tmp/"source.mp4")]
        else:
            cmd+=["-f","lavfi","-i",f"color=c=0x14212e:s=640x550:r={fps}"]
        graph=(f"[1:v]setpts=N/({fps}*TB),scale=640:550:force_original_aspect_ratio=decrease,"
               "pad=640:550:(ow-iw)/2:(oh-ih)/2:color=0x14212e,setsar=1,tpad=stop=-1:stop_mode=add[src];"
               "[src][0:v]hstack=inputs=2:shortest=1[v]")
        cmd+=["-filter_complex",graph,"-map","[v]","-an","-frames:v",str(count),
              "-c:v","libx264","-preset","veryfast","-crf","18","-threads","1",
              "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp/"paired.mp4")]
        with (tmp/"encoder.log").open("wb") as log:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                for index,mesh in enumerate(render_meshes(clip,name)):
                    m=np.array([mesh[g].mean(0) for g in groups])+offsets
                    src=clip["pose3d"][index,[5,6,9,10],:2]*[1,-1]
                    errors=[None,None]
                    if np.any(src[:2],axis=1).all() and np.linalg.norm(src[0]-src[1])>.12:
                        source=(src[2:]-src[:2].mean(0))/np.linalg.norm(src[0]-src[1])
                        projected=(m[2:,:2]-m[:2,:2].mean(0))/max(1e-6,np.linalg.norm(m[0,:2]-m[1,:2]))
                        for side in range(2):
                            if np.any(src[side+2]):
                                errors[side]=round(float(np.linalg.norm(projected[side]-source[side])),4)
                    penetration,front=measured_clearance(mesh,front)
                    pairs=[crossing_pairs(mesh,g) for g in FINGER_FACES]
                    shape_errors=[]
                    for side,label in enumerate(("left","right")):
                        source_tips=clip[label+"_hand3d"][index,[4,8,12,16,20]]*[1,-1,-1]
                        source_tips-=source_tips.mean(axis=0)
                        predicted=mesh[tips[side]]-mesh[tips[side]].mean(axis=0)
                        if np.linalg.norm(source_tips)>1e-5 and np.linalg.norm(predicted)>1e-5:
                            diff=source_tips/np.linalg.norm(source_tips)-predicted/np.linalg.norm(predicted)
                            shape_errors.append(round(float(np.linalg.norm(diff)),4))
                        else:
                            shape_errors.append(None)
                    frame_checks.append([*errors,round(float(max(penetration))*1000,2),sum(map(len,pairs)),*shape_errors])

                    frame=renderer.render(mesh) if renderer else draw_mesh(mesh).convert("RGB").tobytes()
                    proc.stdin.write(frame)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Video encoding failed")
            except BaseException as exc:
                proc.kill();proc.wait()
                detail=(tmp/"encoder.log").read_text(errors="replace")[-1000:]
                if detail:
                    raise RuntimeError(detail) from exc
                raise
        actual, duration=imageio_ffmpeg.count_frames_and_secs(str(tmp/"paired.mp4"))
        if actual!=count:
            raise RuntimeError(f"Encoded {actual} of {count} frames")
        # A file moved out of a private Windows temp directory keeps its ACL.
        # Create the published copy in the library to inherit the user's access.
        staged = final.with_name(f".{clip_id}-{uuid4().hex}.part")
        try:
            with (tmp/"paired.mp4").open("rb") as src, staged.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(staged, final)
        finally:
            staged.unlink(missing_ok=True)
        report=final.with_suffix(".qa.json.gz")
        staged_report=report.with_suffix(".part")
        with gzip.open(staged_report,"wt",encoding="utf8") as dst:
            json.dump({"motion":name,"fps":fps,"columns":["left_wrist_error_shoulder_widths","right_wrist_error_shoulder_widths","clearance_residual_mm","crossing_pairs","left_fingertip_shape_error","right_fingertip_shape_error"],"frames":frame_checks},dst,separators=(",",":"))
        os.replace(staged_report,report)
        return count,fps


def batch():
    folder=library_path()
    initialize(folder)
    with (folder/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return
        with closing(database(folder)) as con, ProcessPoolExecutor(WORKERS,initializer=worker_start) as pool:
            with con:
                con.execute("update clips set state='queued',tries=max(0,tries-1) where state='running'")
            report=MeshReport(folder,HERE/"rendered-mesh-audit.csv")
            last_report=0
            active={}
            while True:
                while len(active)<WORKERS:
                    row=con.execute("""select id,name from clips where state='queued'
                                        order by priority desc,id limit 1""").fetchone()
                    if not row:break
                    with con:
                        con.execute("update clips set state='running',tries=tries+1 where id=?",(row[0],))
                    active[pool.submit(build,folder,*row)]=row[0]
                if not active or time.monotonic()-last_report>30:
                    report.write()
                    last_report=time.monotonic()
                if not active:break
                done,_=wait(active,return_when=FIRST_COMPLETED)
                for future in done:
                    key=active.pop(future)
                    try:
                        frames,fps=future.result()
                        with con:
                            con.execute("update clips set state='ready',error=null,frames=?,fps=? where id=?",(frames,fps,key))
                    except Exception as exc:
                        with con:
                            con.execute("""update clips set state=case when tries<2 then 'queued' else 'failed' end,
                                           error=? where id=?""",(str(exc),key))


def start_batch(folder):
    env=os.environ.copy()
    env["OPENBLAS_NUM_THREADS"]="1"
    with (folder/"batch.log").open("ab") as log:
        return subprocess.Popen([sys.executable,str(HERE/"clip_library.py")],
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)


if __name__=="__main__":
    batch()
