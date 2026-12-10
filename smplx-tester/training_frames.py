"""Export matching, named source and avatar frames, with links to HaMeR arrays."""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
import zipfile

import clip_library as library
from original_clips import OriginalClips

HERE=Path(__file__).resolve().parent
DEST=HERE/'training-frames'
RANGES=json.loads((HERE/'caption-ranges.json').read_text(encoding='utf8'))
ORIGINALS=OriginalClips(library.DOWNLOADS).entries
with (HERE/'clip-audit.csv').open(encoding='utf-8-sig',newline='') as stream:
    AUDIT={row['motion']:row for row in csv.DictReader(stream)}


def frame_rows(clip):
    key,motion=clip
    stem=Path(motion).stem.removesuffix('_hamer_motion')
    video,segment,word=re.fullmatch(r'(.+)_seg(\d+)_(.+)',stem).groups()
    group=f'{video}-s{segment}'
    meta=AUDIT[Path(motion).stem]
    count=int(meta['frames'])
    labels=[('', 'excluded_edge',0)]*count
    if stem in RANGES:
        for part,(start,end,label) in enumerate(RANGES[stem],1):
            status='fragment' if label.endswith(' (fragment)') else 'caption_range'
            labels[start:end]=[(label.removesuffix(' (fragment)'),status,part)]*(end-start)
    else:
        labels=[(word.replace('_',' '),'filename_label',1)]*count
    for index,(label,status,part) in enumerate(labels):
        clean=re.sub(r'[^\w-]+','-',label,flags=re.UNICODE).strip('-_') or 'unlabelled'
        frame_id=f'{clean}__{group}__f{index+1:06d}'
        yield dict(frame_id=frame_id,label=label,label_status=status,source_video=video,
                   clip_id=group,part=part,source_frame=index+1,motion_index=index,
                   seconds=round(index/float(meta['motion_fps']),6),
                   use_for_sign_training=int(status not in ('fragment','excluded_edge')),
                   frame_archive=group+'.zip',image_member=frame_id+'.jpg',
                   motion_member=motion,original_member=ORIGINALS[stem][1])


def clips(folder):
    with closing(library.database(folder)) as db:
        entries=db.execute('select id,name from clips order by id').fetchall()
    return [(k,n) for k,n in entries if Path(n).stem.endswith('_hamer_motion')]


def write_manifest(entries):
    DEST.mkdir(exist_ok=True)
    staging=DEST/'frames.csv.tmp'
    count=0
    with staging.open('w',encoding='utf-8-sig',newline='') as f:
        writer=None
        for clip in entries:
            for row in frame_rows(clip):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                count+=1
    assert count==sum(int(AUDIT[Path(n).stem]['frames']) for _,n in entries)
    os.replace(staging,DEST/'frames.csv')


def export(clip,kind,folder):
    key,motion=clip
    rows=list(frame_rows(clip))
    output=DEST/kind/rows[0]['frame_archive']
    if output.exists():
        with zipfile.ZipFile(output) as archive:
            if archive.namelist()==[r['image_member'] for r in rows]:
                return
    with TemporaryDirectory(dir=library.BASE.parent,prefix='frame-export-') as scratch:
        tmp=Path(scratch)
        if kind=='original':
            src,member=ORIGINALS[Path(motion).stem.removesuffix('_hamer_motion')]
            path=tmp/'input.mp4'
            with zipfile.ZipFile(src) as archive,archive.open(member) as f,path.open('wb') as dest:
                shutil.copyfileobj(f,dest)
            filters=[]
        else:
            path=folder/f'{key}.mp4'
            filters=['-vf','crop=640:550:640:0']
        cmd=[library.imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-xerror',
             '-threads','1','-i',str(path),'-filter_threads','1',*filters,'-an',
             '-fps_mode','passthrough','-threads','1','-q:v','3',str(tmp/'%06d.jpg')]
        subprocess.run(cmd,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        files=sorted(tmp.glob('*.jpg'))
        if len(files)!=len(rows):
            raise ValueError(f'{motion}: {len(files)} decoded, {len(rows)} expected')
        staged=output.with_suffix(f'.{uuid4().hex}.part')
        try:
            with zipfile.ZipFile(staged,'w') as bundle:
                for row,file in zip(rows,files):
                    bundle.write(file,row['image_member'])
            os.replace(staged,output)
        finally:
            staged.unlink(missing_ok=True)


def main(kind):
    folder=library.library_path()
    entries=clips(folder)
    if kind=='manifest':
        write_manifest(entries)
        return
    (DEST/kind).mkdir(exist_ok=True,parents=True)
    pending=dict(entries)
    with ThreadPoolExecutor(max_workers=4) as pool,closing(library.database(folder)) as db:
        while pending:
            if kind=='original':
                ready=list(pending)
            else:
                states=dict(db.execute('select id,state from clips'))
                failed=[k for k in pending if states[k]=='failed']
                if failed:raise RuntimeError(f'Avatar rendering failed for {failed}')
                ready=[k for k in pending if states[k]=='ready']
            if not ready:
                time.sleep(10)
                continue
            for _ in pool.map(lambda k:export((k,pending[k]),kind,folder),ready):
                pass
            for k in ready:del pending[k]
    print(f'{kind}: {len(entries)} clips exported',flush=True)


if __name__=='__main__':
    main(sys.argv[1])
