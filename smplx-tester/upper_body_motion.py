"""Recover relative upper-body motion and mouth measurements from a clip."""
import io
import json
import numpy as np


def load_clip(archive, name):
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
        clip = {k: data[k].astype(float) for k in
                ("fps", "pose3d", "left_hand3d", "right_hand3d", "left_mano_aa", "right_mano_aa")}
    partner = name.replace("_hamer_motion", "_hamer_landmarks")[:-4] + ".json"
    try:
        payload = json.loads(archive.read(partner))
    except KeyError:
        base=name.replace("(1).npz",".npz")
        if base==name or base not in archive.namelist() or archive.getinfo(base).CRC!=archive.getinfo(name).CRC:
            return clip
        partner=base.replace("_hamer_motion.npz","_hamer_landmarks.json")
        if partner not in archive.namelist():
            return clip
        payload=json.loads(archive.read(partner))
    frames = payload.get("frames", [])
    if len(frames) == len(clip["pose3d"]) and payload.get("width", 0) and payload.get("height", 0):
        clip["face"] = [f.get("faceSparse") or {} for f in frames]
        clip["aspect"] = payload["height"] / payload["width"]
    return clip


def smooth(values, valid):
    if not valid.any():
        return np.zeros_like(values)
    t = np.arange(len(values))
    x = np.column_stack([np.interp(t, t[valid], col[valid]) for col in values.T])
    rows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((1,1),(0,0)), mode="edge"),3,axis=0)
    x = np.median(rows, axis=-1)
    padded = np.pad(x, ((2,2),(0,0)), mode="edge")
    return sum(w*padded[k:k+len(x)] for k,w in enumerate([1,4,6,4,1]))/16


def fit_rotation(a,b):
    u,_,v = np.linalg.svd(b.T@a)
    u[:,-1] *= np.linalg.det(u@v)
    return u@v


def angles(matrix):
    # XYZ angles composed as Rz @ Ry @ Rx.
    return np.array([np.arctan2(matrix[2,1],matrix[2,2]),
                     np.arcsin(np.clip(-matrix[2,0],-1,1)),
                     np.arctan2(matrix[1,0],matrix[0,0])])


def relative_pose(points, valid, limit):
    out = np.zeros((len(points),3))
    if valid.any():
        centered = points[valid] - points[valid].mean(axis=1,keepdims=True)
        ref = np.median(centered,axis=0)
        out[valid] = [angles(fit_rotation(ref,row)) for row in centered]
    return np.clip(smooth(out,valid),-np.radians(limit),np.radians(limit))


def motion_channels(clip):
    body = clip["pose3d"] * [1,-1,-1]
    count = len(body)
    # Nose, eyes, and ears also provide head motion when the face track is missing.
    def body_track(ids,limit):
        pts=body[:,ids]
        valid=np.isfinite(pts).all(axis=(1,2)) & np.all(np.linalg.norm(pts,axis=2)>1e-8,axis=1)
        return relative_pose(pts,valid,limit)

    torso = .55 * body_track([5,6,11,12],16)
    # Cropped hips are common. Retain the visible shoulder-line roll and yaw.
    shoulders = body[:,5]-body[:,6]
    valid = np.all(np.linalg.norm(body[:,5:7],axis=2)>.01,axis=1) & np.isfinite(shoulders).all(axis=1)
    if valid.any():
        tilts=np.stack((-np.arctan2(shoulders[:,2],shoulders[:,0]),
                         np.arctan2(shoulders[:,1],shoulders[:,0])),axis=1)
        tilts-=np.median(tilts[valid],axis=0)
        torso[:,1:]=.60*np.clip(smooth(tilts,valid),-.35,.35)
    head = body_track([0,1,2,3,4],28)
    mouth=np.zeros((count,3))
    ids=[21,251,130,263,133,362,172,397,13,14,61,291]
    pts=np.full((count,len(ids),3),np.nan)
    for i,frame in enumerate(clip.get("face",[])):
        if all(str(k) in frame for k in ids):
            pts[i]=np.asarray([frame[str(k)] for k in ids])*[1,-clip["aspect"],-1]
    valid=np.isfinite(pts).all(axis=(1,2))
    if valid.any():
        head=relative_pose(pts[:,:8],valid,28)
        for i in np.flatnonzero(valid):
            p=pts[i]
            horizontal=p[3]-p[2]
            span=np.linalg.norm(horizontal)
            if span<1e-6:
                valid[i]=False
                continue
            horizontal/=span
            vertical=p[:2].mean(axis=0)-p[6:8].mean(axis=0)
            vertical-=horizontal*(horizontal@vertical)
            vertical/=max(np.linalg.norm(vertical),1e-8)
            # Rescale source eye width to the model's 90 mm outer-eye span.
            scale=.090/span
            mouth[i]=scale*np.array([(p[8]-p[9])@vertical,
                                     (p[11]-p[10])@horizontal,
                                     ((p[10]+p[11]-p[8]-p[9])/2)@vertical])
        if valid.any():
            mouth[:,1:]-=np.median(mouth[valid,1:],axis=0)
        mouth=smooth(mouth,valid)
        mouth[:,0]=np.clip(mouth[:,0]-.00035,0,.035)
        mouth[:,1:]=np.clip(mouth[:,1:],-.009,.009)
    return torso,head,mouth

def eye_channels(clip):
    """Per eye: change in lid aperture (m), outer/inner brow lift (m), and gaze (rad)."""
    count=len(clip["pose3d"])
    result=np.zeros((count,2,5))
    # Model joint 23 is the signer's left eye (image right).
    tracks=[
        (362,263,[385,386,387],[380,374,373],293,296,473),
        (130,133,[160,159,158],[144,145,153],63,66,468),
    ]
    for side,(corner_a,corner_b,upper,lower,outer,inner,iris) in enumerate(tracks):
        samples=np.full((count,5),np.nan)
        for t,frame in enumerate(clip.get("face",[])):
            def points(ids):
                return np.array([frame.get(str(i),[np.nan]*3) for i in ids])*[1,-clip["aspect"],-1]
            a,b=points([corner_a,corner_b])
            axis=b-a
            width=np.linalg.norm(axis)
            if not np.isfinite(width) or width<1e-5:
                continue
            axis/=width
            # Vertical tangent on the face, independent of head roll.
            up=points([21,251]).mean(0)-points([172,397]).mean(0)
            up-=axis*(axis@up)
            up/=max(np.linalg.norm(up),1e-8)
            origin=(a+b)/2
            screen_width=np.linalg.norm((b-a)[:2])
            screen_up=np.array([-axis[1],axis[0]])/max(np.linalg.norm(axis[:2]),1e-8)
            samples[t,0]=((points(upper)[:,:2]-points(lower)[:,:2])@screen_up).mean()/max(screen_width,1e-8)
            samples[t,1:3]=(points([outer,inner])-origin)@up/width
            offset=(points([iris])[0]-origin)/width
            samples[t,3:]=[offset@axis,offset@up]
        for k in range(5):
            valid=np.isfinite(samples[:,k])
            if k>=3 and np.isfinite(samples[:,0]).any():
                # A hidden iris is unreliable. Hold briefly, then fade across gaps.
                valid &= samples[:,0] > .5*np.nanpercentile(samples[:,0],75)
            if not valid.any():
                continue
            s=samples[:,k]
            baseline=np.percentile(s[valid],75 if k==0 else 50)
            if k==0:
                values=np.clip(s*.026-.00908,-.009,.004)
            elif k<3:
                values=np.clip((s-baseline)*.026,-.009,.009)
            else:
                values=np.clip((s-baseline)*2.1,-.42,.42)
            # Preserve short blinks while reducing one-frame gaze jitter.
            idx=np.arange(count)
            v=np.interp(idx,idx[valid],values[valid])
            kernel=[.12,.76,.12] if k==0 else [.2,.6,.2]
            pad=np.pad(v,(1,1),mode="edge")
            v=sum(w*pad[j:j+count] for j,w in enumerate(kernel))
            nearest_left=np.maximum.accumulate(np.where(valid,idx,-count))
            nearest_right=np.minimum.accumulate(np.where(valid,idx,2*count)[::-1])[::-1]
            distance=np.minimum(idx-nearest_left,nearest_right-idx)
            result[:,side,k]=v*np.clip(1-np.maximum(distance-2,0)/5,0,1)
    # The two eyes usually track together. Keep a small measured disparity
    # without allowing one noisy iris estimate to swing an eye independently.
    if all(any(str(k) in row for row in clip.get("face",[])) for k in (468,473)):
        common=result[:,:,3:].mean(axis=1,keepdims=True)
        result[:,:,3:]=common+np.clip(result[:,:,3:]-common,-.045,.045)
    return result
