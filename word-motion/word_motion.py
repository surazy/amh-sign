"""Train and run a word-conditioned low-rank temporal motion model."""
import argparse
import csv
import io
import json
import os
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from neural_decoder import fit_decoder, coefficients

HERE = Path(__file__).resolve().parent
TESTER = HERE.parent / 'smplx-tester'
PHASES = 72
RANK = 28
KEYS = ('pose3d','left_hand3d','right_hand3d','left_mano_aa','right_mano_aa')
FACE_IDS = sorted({21,251,130,263,133,362,172,397,13,14,61,291,385,386,387,380,374,373,
                   293,296,473,160,159,158,144,145,153,63,66,468})
WIDTHS = (51,63,63,60,60,len(FACE_IDS)*3)


def normalize(word):
    return ' '.join(unicodedata.normalize('NFC',word).replace('_',' ').split())


def word_label(label,glosses):
    if label in glosses:
        return glosses[label]
    word = normalize(re.sub(r'\s+\([A-Za-z][^()]*\)$','',label))
    if not re.search('[\u1200-\u137f]',word):
        raise ValueError(f'Missing Amharic label for {label!r}')
    return word


def axis_to_quat(a):
    angle = np.linalg.norm(a,axis=-1,keepdims=True)
    q = np.concatenate([np.cos(angle/2),a*(.5*np.sinc(angle/(2*np.pi)))],axis=-1)
    # Antipodal quaternions encode the same rotation. Stay on one continuous branch.
    signs = np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1)
    q[1:] *= np.cumprod(signs,axis=0)[...,None]
    return q


def quat_to_axis(q):
    q = q/np.maximum(1e-9,np.linalg.norm(q,axis=-1,keepdims=True))
    q = np.where(q[...,:1]<0,-q,q)
    v = q[...,1:]
    n = np.linalg.norm(v,axis=-1,keepdims=True)
    return v*(2*np.arctan2(n,q[...,:1])/np.maximum(n,1e-9))


def resample(x,length):
    t = np.linspace(0,len(x)-1,length)
    i = t.astype(int)
    mix = (t-i).reshape((-1,)+(1,)*(x.ndim-1))
    return (x[i]*(1-mix)+x[np.minimum(i+1,len(x)-1)]*mix).astype('float32')


def phase_track(x,valid):
    # Fill gaps using observations within this sign only. Never observed channels stay masked.
    out = np.full((PHASES,*x.shape[1:]),np.nan,dtype='float32')
    time = np.linspace(0,len(x)-1,PHASES)
    for joint in range(x.shape[1]):
        idx = np.flatnonzero(valid[:,joint])
        if len(idx):
            for axis in range(x.shape[2]):
                out[:,joint,axis] = np.interp(time,idx,x[idx,joint,axis])
    return out.reshape(PHASES,-1)


def read_data(manifest,archive):
    glosses = json.loads((HERE/'glosses.json').read_text(encoding='utf8'))
    groups = defaultdict(dict)
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['use_for_sign_training']!='1':
                continue
            key = (r['clip_id'],int(r['part']),r['label'],r['source_video'])
            groups[r['motion_member']].setdefault(key,[]).append(int(r['motion_index']))
    sequences,meta = [],[]
    with zipfile.ZipFile(archive) as z:
        for member,parts in groups.items():
            with np.load(io.BytesIO(z.read(member)),allow_pickle=False) as f:
                motion = {k:f[k].astype('float32') for k in KEYS}
                fps = float(f['fps'])
            partner = member.removesuffix('_motion.npz')+'_landmarks.json'
            face = json.loads(z.read(partner))
            for (clip,part,label,source),indices in parts.items():
                first,last = indices[0],indices[-1]
                if indices!=list(range(first,last+1)):
                    raise ValueError(f'Non-contiguous frames in {clip} part {part}')
                sl = slice(first,last+1)
                tracks = []
                for key in KEYS:
                    x = motion[key][sl]
                    if key.endswith('_aa'):
                        observed = motion[key.split('_')[0]+'_hand3d'][sl].any(axis=(1,2))
                        valid = np.broadcast_to(observed[:,None],x.shape[:2])
                        x = axis_to_quat(x)
                    else:
                        valid = x.any(axis=-1)
                    tracks.append(phase_track(x,valid))
                face_xyz = np.array([[(r.get('faceSparse') or {}).get(str(k),[np.nan]*3)
                                       for k in FACE_IDS] for r in face['frames'][sl]],dtype='float32')
                tracks.append(phase_track(face_xyz,np.isfinite(face_xyz).all(axis=-1)))
                sequences.append(np.concatenate(tracks,axis=1))
                meta.append(dict(word=word_label(label,glosses),label=label,clip=clip,part=part,
                                 source=source,start=first+1,frames=len(indices),fps=fps,
                                 aspect=face['height']/face['width']))
    return np.stack(sequences),meta


def fit(x,meta):
    # Fit an orthogonal temporal decoder and per-demonstration coefficients by least squares.
    valid = np.isfinite(x[:,0,:])
    total = valid.sum(0).clip(1)
    mean = np.nansum(x,axis=(0,1),dtype='float64')/(total*x.shape[1])
    filled = np.where(valid[:,None,:],x,mean.astype('float32'))
    scale = filled.std(axis=(0,1)).clip(.005)
    scaled = (filled-mean.astype('float32'))/scale
    changes = scaled-scaled.mean(axis=1,keepdims=True)
    covariance = np.einsum('ntd,nud->tu',changes,changes,optimize=True,dtype=np.float64)
    _,eig = np.linalg.eigh(covariance)
    basis = np.column_stack([np.ones(PHASES)/np.sqrt(PHASES),eig[:,-(RANK-1):][:,::-1]]).astype('float32')
    coeff = basis.T @ scaled
    network=fit_decoder(coeff,[m['word'] for m in meta])
    return dict(basis=basis,mean=mean.astype('float32'),scale=scale,valid=valid,**network)


def decode(model,i):
    return model['mean']+(model['basis']@coefficients(model,i))*model['scale']


def by_word(meta):
    groups = defaultdict(list)
    for i,m in enumerate(meta):
        groups[m['word']].append(i)
    return groups


def default_variant(model,indices):
    if len(indices)<3:
        return indices[0]
    # Pick a central observed variant to avoid averaging unrelated senses of a word.
    c = coefficients(model,indices)
    return indices[np.argmin(np.sum((c-c.mean(0))**2,axis=(1,2)))]


def wrist_error(trajectory,target):
    pred = trajectory[:,:51].reshape(-1,17,3)[:,:,:2]
    ref = target[:,:51].reshape(-1,17,3)[:,:,:2]
    def relative(p):
        sh = p[:,5:7]
        width = np.linalg.norm(sh[:,0]-sh[:,1],axis=-1)
        return (p[:,9:11]-sh.mean(1)[:,None])/np.maximum(.01,width[:,None,None])
    dif = np.linalg.norm(relative(pred)-relative(ref),axis=-1)
    return dif[np.isfinite(dif)]


def finger_angle_error(trajectory,target):
    start=sum(WIDTHS[:3])
    end=start+sum(WIDTHS[3:5])
    pred=trajectory[:,start:end].reshape(-1,30,4)
    ref=target[:,start:end].reshape(-1,30,4)
    norms=np.linalg.norm(pred,axis=-1)*np.linalg.norm(ref,axis=-1)
    valid=np.isfinite(norms)&(norms>1e-6)
    dot=np.sum(pred*ref,axis=-1)[valid]/norms[valid]
    return np.degrees(2*np.arccos(np.clip(abs(dot),0.,1.)))


def train(args):
    x,meta = read_data(args.manifest,args.archive)
    sources = sorted({m['source'] for m in meta})
    rng = np.random.default_rng(42)
    held = set(rng.choice(sources,max(1,round(.2*len(sources))),replace=False).tolist())
    train_ids = [i for i,m in enumerate(meta) if m['source'] not in held]
    test_ids = [i for i,m in enumerate(meta) if m['source'] in held]
    evaluation = fit(x[train_ids],[meta[i] for i in train_ids])
    known = by_word([meta[i] for i in train_ids])
    generated,baseline,test_words = [],[],set()
    neutral = evaluation['mean']+(evaluation['basis']@evaluation['neutral_coeff'])*evaluation['scale']
    joint_errors,neutral_joint_errors=[],[]
    comparable = 0
    for i in test_ids:
        word = meta[i]['word']
        if word not in known:
            continue
        chosen=default_variant(evaluation,known[word])
        prediction=decode(evaluation,chosen)
        a=wrist_error(prediction,x[i])
        joint=finger_angle_error(prediction,x[i]); neutral_joint=finger_angle_error(neutral,x[i])
        if len(joint) and len(neutral_joint):
            joint_errors.append(float(np.mean(joint)))
            neutral_joint_errors.append(float(np.mean(neutral_joint)))
        b=wrist_error(neutral,x[i])
        if len(a) and len(b):
            generated.append(float(np.mean(a)))
            baseline.append(float(np.mean(b)))
            comparable+=1
            test_words.add(word)
    del evaluation
    model = fit(x,meta)
    groups = by_word(meta)
    for word,indices in groups.items():
        meta[default_variant(model,indices)]['default']=True
    fit_errors = [wrist_error(decode(model,i),target) for i,target in enumerate(x)]
    report = dict(words=len(groups),sequences=len(meta),frames=sum(m['frames'] for m in meta),
        single_example_words=sum(len(v)==1 for v in groups.values()),sources=len(sources),
        validation_sources=sorted(held),validation_sequences=len(test_ids),
        validation_seen_word_sequences=comparable,validation_seen_words=len(test_words),
        validation_mean_wrist_error=float(np.mean(generated)) if generated else None,
        validation_mean_finger_rotation_degrees=float(np.mean(joint_errors)) if joint_errors else None,
        unconditional_mean_finger_rotation_degrees=float(np.mean(neutral_joint_errors)) if neutral_joint_errors else None,
        unconditional_mean_wrist_error=float(np.mean(baseline)) if baseline else None,
        training_median_wrist_error=float(np.median(np.concatenate(fit_errors))),temporal_rank=RANK,phase_samples=PHASES,decoder_loss_trace=model['loss_trace'].tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'word-motion.npz',**model,metadata=np.array(json.dumps(meta,ensure_ascii=False)))
    with (args.out/'vocabulary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['word','variant','default','manifest_label','clip','part','first_frame','frames'])
        for word in sorted(groups):
            for number,i in enumerate(groups[word],1):
                m=meta[i];w.writerow([word,number,int(m.get('default',False)),m['label'],m['clip'],m['part'],m['start'],m['frames']])
    (args.out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


def load_model(path):
    with np.load(path,allow_pickle=False) as checkpoint:
        model={k:checkpoint[k] for k in checkpoint.files if k!='metadata'}
        meta=json.loads(str(checkpoint['metadata']))
    return model,meta


def synthesize(model,meta,i):
    m=meta[i]
    phase=decode(model,i)
    phase[:,~model['valid'][i]]=0
    result=resample(phase,m['frames'])
    arrays=np.split(result,np.cumsum(WIDTHS)[:-1],axis=-1)
    motion={}
    for key,data in zip(KEYS,arrays):
        if key.endswith('_aa'):
            motion[key]=quat_to_axis(data.reshape(len(result),15,4))
        else:
            motion[key]=data.reshape(len(result),-1,3)
    face=arrays[-1].reshape(len(result),-1,3)
    motion.update(fps=np.array(m['fps']),face_xyz=face,face_ids=np.array(FACE_IDS),aspect=np.array(m['aspect']))
    if not all(np.isfinite(a).all() for a in motion.values()):
        raise ValueError('Invalid generated motion')
    return motion


def generate(args):
    model,meta=load_model(args.model)
    choices=by_word(meta).get(normalize(args.word))
    if not choices:
        raise ValueError('Unknown Amharic word. Choose an entry from vocabulary.csv.')
    if args.variant is not None and not 1<=args.variant<=len(choices):
        raise ValueError(f'Variant must be between 1 and {len(choices)}')
    i=choices[args.variant-1] if args.variant else next(j for j in choices if meta[j].get('default'))
    m=meta[i]
    motion=synthesize(model,meta,i)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**motion)
    if args.video:
        import subprocess
        import imageio_ffmpeg
        sys.path.insert(0,str(TESTER))
        from avatar_motion import render_meshes,draw_mesh
        from offscreen_renderer import OffscreenRenderer
        try:
            renderer=OffscreenRenderer()
        except (OSError,RuntimeError):
            renderer=None
        motion['face']=[{str(k):p.tolist() for k,p in zip(FACE_IDS,row) if p.any()} for row in motion['face_xyz']]
        args.video.parent.mkdir(parents=True,exist_ok=True)
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-f','rawvideo',
             '-pixel_format','rgb24','-video_size','640x550','-framerate',str(m['fps']),'-i','pipe:0',
             '-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(args.video)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for mesh in render_meshes(motion):
                frame=renderer.render(mesh) if renderer else draw_mesh(mesh).convert('RGB').tobytes()
                proc.stdin.write(frame)
            proc.stdin.close()
            if proc.wait():raise RuntimeError('Video encoding failed')
    print(f"{m['word']} | {len(motion['pose3d'])} frames | {m['fps']} fps | {args.out}")




def generate_all(args):
    model,meta=load_model(args.model)
    groups=by_word(meta)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    staged=args.out.with_suffix('.partial')
    with zipfile.ZipFile(staged,'w') as bundle:
        listing=io.StringIO()
        writer=csv.writer(listing)
        writer.writerow(['word','motion_file','frames','fps'])
        for index,word in enumerate(sorted(groups),1):
            i=next(j for j in groups[word] if meta[j].get('default'))
            motion=synthesize(model,meta,i)
            stem=re.sub(r'[^\w-]+','-',word).strip('-')
            filename=f'{index:04d}_{stem}.npz'
            buf=io.BytesIO()
            np.savez_compressed(buf,**motion)
            bundle.writestr(filename,buf.getvalue())
            writer.writerow([word,filename,len(motion['pose3d']),float(motion['fps'])])
        bundle.writestr('index.csv',listing.getvalue().encode('utf-8-sig'))
    staged.replace(args.out)
    print(f'Generated {len(groups)} word motions in {args.out}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True)
    t=sub.add_parser('train');t.add_argument('--manifest',required=True,type=Path)
    t.add_argument('--archive',required=True,type=Path);t.add_argument('--out',required=True,type=Path)
    t.set_defaults(action=train)
    g=sub.add_parser('generate');g.add_argument('word');g.add_argument('--model',type=Path,required=True)
    g.add_argument('--variant',type=int);g.add_argument('--out',type=Path,required=True)
    g.add_argument('--video',type=Path);g.set_defaults(action=generate)
    bulk=sub.add_parser('generate-all')
    bulk.add_argument('--model',type=Path,required=True);bulk.add_argument('--out',type=Path,required=True)
    bulk.set_defaults(action=generate_all)
    args=parser.parse_args()
    try:
        args.action(args)
    except ValueError as exc:
        parser.exit(1,f'{exc}\n')
