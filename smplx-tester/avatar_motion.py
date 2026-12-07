import io
import zipfile
from time import perf_counter
import tkinter as tk
from tkinter import ttk

from pathlib import Path

import numpy as np
from original_clips import OriginalClips
from upper_body_motion import load_clip, motion_channels, eye_channels
from finger_clearance import FingerSurface, crosses, crossing_pairs, finger_faces
from PIL import Image, ImageDraw, ImageTk


source = Path.home() / 'Downloads/SMPLX_NEUTRAL_2020.npz'
with np.load(source, allow_pickle=False) as model:
    vertices = model['v_template']
    faces = model['f']
    joints = model['J_regressor'] @ vertices
    weights = model['weights']
    parents = model['kintree_table'][0]
    blend_shapes = model['posedirs']
    # Fit two low-amplitude lip controls using the model's expression space.
    expr = model['shapedirs'][:,:,300:]
    lm_tri = faces[model['lmk_faces_idx']]
    lm_bary = model['lmk_bary_coords']
    lm_expr = (expr[lm_tri] * lm_bary[:,:,None,None]).sum(axis=1)
    target = np.zeros((51,3,2))
    for left,right,amount in [(31,37,.5),(43,47,.48),(32,36,.28),(42,38,.28),
                               (44,46,.16),(50,48,.16)]:
        target[left,0,0],target[right,0,0] = -amount,amount
        target[[left,right],1,1] = 2*amount
    design=lm_expr.reshape(-1,expr.shape[-1])
    coefficients=np.linalg.solve(design.T@design + .000001*np.eye(design.shape[1]),design.T@target.reshape(-1,2))
    lip_shapes=(expr@coefficients).astype(np.float32)
    # Eyelid gap and medial/lateral brow motion in the two FLAME eye regions.
    eye_targets=np.zeros((51,3,6))
    for side,(upper,lower,brows) in enumerate([
        ([26,27],[29,30], [9,8,7,6,5]),
        ([20,21],[23,24], [0,1,2,3,4]),
    ]):
        column=3*side
        eye_targets[upper,1,column]=.77
        eye_targets[lower,1,column]=-.23
        eye_targets[brows,1,column+1]=np.linspace(1,0,5)
        eye_targets[brows,1,column+2]=np.linspace(0,1,5)
    coefs=np.linalg.solve(design.T@design + 2e-8*np.eye(design.shape[1]),
                          design.T@eye_targets.reshape(-1,6))
    eye_shapes=(expr@coefs).astype(np.float32)
    # Keep fitted expression displacements local to the skin around each eye.
    for side,bone in enumerate((23,24)):
        delta=vertices-joints[bone]
        radial=np.sqrt((delta[:,0]/.052)**2+((delta[:,1]-.007)/.042)**2+((delta[:,2]-.014)/.041)**2)
        mask=np.clip((1.35-radial)/.40,0,1)*(1-weights[:,23:25].sum(1))
        eye_shapes[:,:,3*side:3*side+3]*=mask[:,None,None]
    del expr


def rotation(axis, degrees):
    a = np.eye(3)[axis]
    x, y, z = a
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.deg2rad(degrees)
    return np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * cross @ cross


def pose(rotations, geometry=None):
    points, influences, shapes = geometry if geometry is not None else (vertices, weights, blend_shapes)
    offsets = shapes @ (rotations[1:] - np.eye(3)).ravel().astype(blend_shapes.dtype)
    transforms = np.tile(np.eye(4), (len(joints), 1, 1))
    for i, joint in enumerate(joints):
        parent = int(parents[i])
        transforms[i, :3, :3] = rotations[i]
        transforms[i, :3, 3] = joint if i == 0 else joint - joints[parent]
        if i:
            transforms[i] = transforms[parent] @ transforms[i]
    transforms[:, :3, 3] -= np.einsum('nij,nj->ni', transforms[:, :3, :3], joints)
    skin = (influences @ transforms.reshape(-1, 16)).reshape(-1, 4, 4)
    return np.einsum('nij,nj->ni', skin[:, :3, :3], points + offsets) + skin[:, :3, 3]



def unit(v):
    return v / max(1e-12, np.linalg.norm(v))

def skew(v):
    x,y,z = v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def aim(a,b):
    a,b = unit(a),unit(b)
    dot = np.clip(a@b,-1,1)
    if dot < -0.999999:
        axis = unit(np.cross(a,np.eye(3)[np.argmin(abs(a))]))
        return 2*np.outer(axis,axis)-np.eye(3)
    k = skew(np.cross(a,b))
    return np.eye(3) + k + k@k/(1+dot)

def axis_angle(v):
    angle = np.linalg.norm(v)
    k = skew(unit(v))
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*k@k

def fit(a,b):
    u,_,vt = np.linalg.svd(b.T@a)
    return u @ np.diag([1,1,np.linalg.det(u@vt)]) @ vt

# One-based source frames. Tip offsets from the signer's nose are expressed
# in face widths (positive x to screen right, positive y upward).
# Columns: frame, blend, left x/y, right x/y, depth ahead of model nose (m).
UGLY_FACE_TARGETS = np.array([
    [10, 0,    .18, -.55, -.10, -.40, .04],
    [14, .65,  .18, -.55,  .04, -.26, .03],
    [17, 1,    .11, -.27,  .10, -.10, .025],
    [20, 1,    .06, -.18,  .12,  .00, .025],
    [27, 1,    .06, -.18,  .12,  .00, .025],
    [30, 1,    .22, -.24,  .01, -.03, .025],
    [36, 1,    .68, -.14, -.36, -.06, .01],
    [47, 1,    .70, -.17, -.36, -.09, .01],
    [52, 1,    .72, -.40, -.38, -.30, .02],
    [58, 0,    .72, -.85, -.38, -.85, .04],
])

def shift_wrist(rotations, side, displacement):
    sh, el, wr = 16 + side, 18 + side, 20 + side
    upper = joints[el] - joints[sh]
    fore = joints[wr] - joints[el]
    shoulder = rotations[sh]
    elbow = shoulder @ rotations[el]
    wrist = elbow @ rotations[wr]
    old_elbow = shoulder @ upper
    old_wrist = old_elbow + elbow @ fore
    target_wrist = old_wrist + displacement
    # Two-link IK, keeping the bend on the observed side of the arm.
    u, v = np.linalg.norm(upper), np.linalg.norm(fore)
    direction = unit(target_wrist)
    reach = np.clip(np.linalg.norm(target_wrist), abs(u-v)+1e-6, u+v-1e-6)
    along = (u*u - v*v + reach*reach) / (2*reach)
    pole = unit(old_elbow - direction*(direction @ old_elbow))
    new_elbow = along*direction + np.sqrt(max(0, u*u-along*along))*pole
    shoulder = aim(old_elbow, new_elbow) @ shoulder
    elbow = aim(elbow @ fore, reach*direction - new_elbow) @ elbow
    rotations[sh] = shoulder
    rotations[el] = shoulder.T @ elbow
    rotations[wr] = elbow.T @ wrist

def correct_face_reach(rotations, mesh, frame):
    blend, lx, ly, rx, ry, depth = [
        np.interp(frame, UGLY_FACE_TARGETS[:, 0], col)
        for col in UGLY_FACE_TARGETS[:, 1:].T
    ]
    if not blend:
        return mesh
    nose = mesh[9120]
    face_width = .15  # metres on the neutral mesh
    for side, (x, y, tip) in enumerate([(lx, ly, 4933), (rx, ry, 7669)]):
        target_tip = nose + np.array([face_width*x, face_width*y, depth])
        shift_wrist(rotations, side, blend*(target_tip - mesh[tip]))
    return pose(rotations)

def tracked_rotations(clip):
    camera_axes = np.array([1,-1,-1])
    previous = np.tile(np.eye(3),(55,1,1))
    for t, body in enumerate(clip["pose3d"]):
        rotations = previous.copy()
        for side, label in enumerate(["left","right"]):
            sh,el,wr = 16+side,18+side,20+side
            a,b,c = body[[5+side,7+side,9+side]] * camera_axes
            if not all(p.any() for p in [a,b,c]):
                continue
            shoulder = aim(joints[el]-joints[sh], b-a)
            elbow = aim(shoulder@(joints[wr]-joints[el]), c-b) @ shoulder
            rotations[sh] = shoulder
            rotations[el] = shoulder.T@elbow
            hand = clip[label+"_hand3d"][t] * camera_axes
            if not hand.any():
                continue
            start = 25+side*15
            source = joints[start+np.array([0,3,9,6])]-joints[wr]
            target = hand[[5,9,13,17]]-hand[0]
            wrist = fit(source,target)
            rotations[wr] = elbow.T@wrist
            rotations[start:start+15] = [axis_angle(v) for v in clip[label+"_mano_aa"][t]]
        previous = rotations
        yield rotations

# Sample skin surfaces at vertices and triangle centers. Search nearby
# screen-plane cells for depth crossings against the opposing hand and trunk.
dominant = weights.argmax(axis=1)
def surface_indices(bones):
    mask = np.isin(dominant, bones)
    return np.flatnonzero(mask), faces[mask[faces].all(axis=1)]

HAND_SURFACES = [surface_indices([20, *range(25,40)]),
                 surface_indices([21, *range(40,55)])]
TRUNK_SURFACE = surface_indices([0,3,6,9,12,13,14,15,22,23,24])

def surface(mesh, indices):
    points, triangles = indices
    return np.concatenate((mesh[points], mesh[triangles].mean(axis=1)))

def front_shift(front, back):
    cell = .009
    low = front[:,:2].min(axis=0) - 2*cell
    high = front[:,:2].max(axis=0) + 2*cell
    nearby = back[np.all((back[:,:2]>=low) & (back[:,:2]<=high), axis=1)]
    if not len(nearby):
        return None
    size = np.ceil((high-low)/cell).astype(int) + 3
    depth = np.full(tuple(size), -np.inf)
    ij = np.floor((nearby[:,:2]-low)/cell).astype(int)
    np.maximum.at(depth, tuple(ij.T), nearby[:,2])
    x,y = np.floor((front[:,:2]-low)/cell).astype(int).T
    closest = np.maximum.reduce([depth[x+i,y+j] for i in (-1,0,1) for j in (-1,0,1)])
    gap = np.max(closest - front[:,2])
    return max(0., gap+.004) if np.isfinite(gap) else None

def clearance_shifts(mesh, front_side, minimum=None):
    hands = [surface(mesh, indices) for indices in HAND_SURFACES]
    trunk = surface(mesh, TRUNK_SURFACE)
    shifts = np.array([front_shift(hand, trunk) or 0. for hand in hands])
    if minimum is not None:
        shifts = np.maximum(shifts, minimum)
    for hand, shift in zip(hands, shifts):
        hand[:,2] += shift
    options = [front_shift(hands[i],hands[1-i]) for i in (0,1)]
    if options[0] is None or options[1] is None:
        return shifts, None
    if front_side is None:
        front_side = int(np.argmin(options))
    shifts[front_side] += options[front_side]
    return shifts, front_side

FINGER_FACES = finger_faces(weights, faces)
FINGER_GEOMETRY = []
for groups in FINGER_FACES:
    indices = np.unique(np.concatenate(groups))
    local_faces = [np.searchsorted(indices, group) for group in groups]
    FINGER_GEOMETRY.append(((vertices[indices], weights[indices], blend_shapes[indices]), local_faces))


def apply_finger_clearance(rotations, side, previous):
    """Resolve true digit intersections by swinging the knuckle, retaining curl."""
    first = 25 + 15*side
    roots = np.arange(first, first+15, 3)
    original = rotations[roots].copy()
    geometry, groups = FINGER_GEOMETRY[side]
    sh, el, wr = 16+side, 18+side, 20+side
    upper = rotations[sh]
    fore = upper @ rotations[el]
    palm = fore @ rotations[wr]
    wrist_pos = joints[sh] + upper @ (joints[el]-joints[sh]) + fore @ (joints[wr]-joints[el])
    pivots = wrist_pos + (joints[roots] - joints[wr]) @ palm.T
    # Release a previous correction smoothly as the source fingers separate.
    u, _, v = np.linalg.svd(.8*previous + .2*np.eye(3))
    offsets = u @ v
    rotations[roots] = offsets @ original
    mesh = pose(rotations, geometry)
    for _ in range(8):
        surfaces = [FingerSurface(mesh[g]) for g in groups]
        pairs = [(i,j) for i in range(5) for j in range(i+1,5) if crosses(surfaces[i],surfaces[j])]
        if not pairs:
            break
        best = None
        i,j = pairs[0]
        # Search small rotations first. Rank solutions by actual surface
        # displacement so a thumb-index pinch can stay close to contact.
        for angle in (3, 6, 10, 16, 24, 36, 52):
            candidates = []
            for digit, other in ((i,j),(j,i)):
                points = surfaces[digit].triangles - pivots[digit]
                for axis in (0,1,2):
                    for sign in (1,-1):
                        change = rotation(axis, sign*angle)
                        world = palm @ change @ palm.T
                        moved = points @ world.T + pivots[digit]
                        if crosses(FingerSurface(moved), surfaces[other]):
                            continue
                        cost = np.mean((moved - surfaces[digit].triangles)**2)
                        candidates.append((cost, digit, change))
            for _, digit, change in sorted(candidates, key=lambda item:item[0]):
                candidate = change @ offsets[digit]
                rotations[roots[digit]] = candidate @ original[digit]
                test = pose(rotations, geometry)
                remaining = crossing_pairs(test,groups)
                rotations[roots[digit]] = offsets[digit] @ original[digit]
                if len(remaining) < len(pairs) and (i,j) not in remaining:
                    best = digit, candidate, test
                    break
            if best is not None:
                break
        if best is None:
            break
        digit, correction, mesh = best
        offsets[digit] = correction
        rotations[roots[digit]] = offsets[digit] @ original[digit]
    return offsets


def orientation(angles):
    x, y, z = np.degrees(angles)
    return rotation(2,z) @ rotation(1,y) @ rotation(0,x)


# Spine rotation moves each entire arm and hand rigidly. Blend at the
# pelvis using the official skinning weights for the spine's descendants.
spine_chain = {3}
for bone, parent in enumerate(parents):
    if int(parent) in spine_chain:
        spine_chain.add(bone)
spine_weight = weights[:, sorted(spine_chain)].sum(axis=1, keepdims=True)
spine_weight[spine_weight > .9999] = 1.
face_indices = np.flatnonzero(weights[:,[15,22,23,24]].sum(axis=1) > .5)
face_geometry = weights[face_indices], blend_shapes[face_indices]


def animate_upper_body(mesh, rotations, spine, lip_control, eye_control):
    if lip_control.any() or eye_control.any():
        expressive = vertices[face_indices] + lip_shapes[face_indices] @ lip_control + eye_shapes[face_indices] @ eye_control
        mesh[face_indices] = pose(rotations, (expressive, *face_geometry))
    delta = (mesh - joints[3]) @ (spine - np.eye(3)).T
    return mesh + spine_weight * delta


def wrist_targets(body):
    """Wrist screen positions in source shoulder widths, with short-window smoothing."""
    xy=body[:,:,:2]*[1,-1]
    shoulders=xy[:,5:7]
    span=np.linalg.norm(shoulders[:,0]-shoulders[:,1],axis=1)
    targets=(xy[:,9:11]-shoulders.mean(axis=1)[:,None])/np.maximum(span[:,None,None],1e-8)
    valid=(np.any(body[:,5:7],axis=2).all(axis=1) & (span>.12))[:,None] & np.any(body[:,7:9],axis=2) & np.any(body[:,9:11],axis=2)
    valid &= np.isfinite(targets).all(axis=2) & (np.linalg.norm(targets,axis=2)<2.7)
    clean=np.where(valid[:,:,None],targets,0)
    weights=np.pad(valid.astype(float),((1,1),(0,0)),mode="edge")
    pad=np.pad(clean,((1,1),(0,0),(0,0)),mode="edge")
    result=(pad[:-2]+2*pad[1:-1]+pad[2:])/np.maximum(weights[:-2]+2*weights[1:-1]+weights[2:],1)[:,:,None]
    return np.where(valid[:,:,None],result,np.nan)


def align_wrists(rotations,spine,targets):
    shoulders=(joints[16:18]-joints[3])@spine.T+joints[3]
    span=np.linalg.norm(shoulders[0,:2]-shoulders[1,:2])
    for side,target in enumerate(targets):
        if not np.isfinite(target).all():
            continue
        sh,el,wr=16+side,18+side,20+side
        arm=rotations[sh]@(joints[el]-joints[sh]+rotations[el]@(joints[wr]-joints[el]))
        wrist=shoulders[side]+spine@arm
        delta=shoulders.mean(axis=0)[:2]+span*target-wrist[:2]
        # Bound the pull when detections are noisy; depth stays with the tracked arm.
        delta*=min(.80,.085/max(np.linalg.norm(delta),1.e-9))
        shift_wrist(rotations,side,spine.T@np.array([*delta,0.]))


def render_meshes(clip, clip_name=""):
    from contact_adjustment import apply_adjustment,clip_adjustments,lift_hands
    adjustments=clip_adjustments(clip_name)
    lift_height,lift_front=.012,None
    face_reach = Path(clip_name).name.startswith("3PZRau8NEUY_seg001_")
    rotations_by_frame = np.array(list(tracked_rotations(clip)))
    # Filter the wrist in world space to avoid borrowing shake from the elbow.
    for sh, el, wr in [(16,18,20),(17,19,21)]:
        rotations_by_frame[:,wr] = rotations_by_frame[:,sh] @ rotations_by_frame[:,el] @ rotations_by_frame[:,wr]
    kernel = np.array([1, 4, 6, 4, 1]) / 16
    padded = np.pad(rotations_by_frame, ((2,2),(0,0),(0,0),(0,0)), mode="edge")
    means = sum(w*padded[k:k+len(rotations_by_frame)] for k,w in enumerate(kernel))
    u, _, v = np.linalg.svd(means)
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    filtered = u @ v
    for sh, el, wr in [(16,18,20),(17,19,21)]:
        filtered[:,wr] = (filtered[:,sh] @ filtered[:,el]).transpose(0,2,1) @ filtered[:,wr]
    torsos, heads, mouths = motion_channels(clip)
    eyes = eye_channels(clip)
    targets = wrist_targets(clip["pose3d"])
    previous_shift = np.zeros(2)
    front_side = None
    finger_offsets = np.tile(np.eye(3), (2,5,1,1))
    for t, rotations in enumerate(filtered):
        spine = orientation(torsos[t])
        # Arm IK runs in torso coordinates. Add the spine after solving the hands.
        rotations[15] = spine.T @ orientation(heads[t])
        if not face_reach:
            align_wrists(rotations,spine,targets[t])
        for side, eye in enumerate(eyes[t]):
            rotations[23+side] = rotation(1,np.degrees(eye[3])) @ rotation(0,-np.degrees(eye[4]))
        rotations[22] = rotation(0, np.degrees(mouths[t,0]/.092))
        for side in range(2):
            finger_offsets[side] = apply_finger_clearance(rotations, side, finger_offsets[side])
        mesh = pose(rotations)
        if face_reach:
            mesh = correct_face_reach(rotations, mesh, t + 1)
        shifts, front_side = clearance_shifts(mesh, front_side, previous_shift - .008)
        # Release depth corrections gradually to avoid a jump after contact.
        previous_shift = shifts
        if shifts.any():
            for side, depth in enumerate(shifts):
                if depth:
                    shift_wrist(rotations, side, np.array([0, 0, depth]))
            mesh = pose(rotations)
            # Skinning around a bent wrist can leave a small residual after IK.
            residual, _ = clearance_shifts(mesh, front_side)
            if residual.max() > .005:
                for side, depth in enumerate(residual):
                    if depth:
                        shift_wrist(rotations, side, np.array([0, 0, depth]))
                mesh = pose(rotations)
        # Wrist IK also changes the pose-dependent skin surface. Verify the
        # final mesh and repair any digit contacts introduced by that step.
        if shifts.any() or face_reach:
            for side, groups in enumerate(FINGER_FACES):
                if crossing_pairs(mesh, groups):
                    extra = apply_finger_clearance(rotations, side, np.tile(np.eye(3), (5,1,1)))
                    finger_offsets[side] = extra @ finger_offsets[side]
                    mesh = pose(rotations)
        mesh = animate_upper_body(mesh, rotations, spine, mouths[t,1:], eyes[t,:,:3].ravel())
        # A torso turn changes projected clearance at the face and chest.
        remaining, _ = clearance_shifts(mesh, front_side)
        if remaining.max() > .005:
            for side, depth in enumerate(remaining):
                if depth:
                    shift_wrist(rotations, side, spine.T @ np.array([0,0,depth]))
            mesh = pose(rotations)
            for side, groups in enumerate(FINGER_FACES):
                if crossing_pairs(mesh, groups):
                    extra = apply_finger_clearance(rotations, side, np.tile(np.eye(3),(5,1,1)))
                    finger_offsets[side] = extra @ finger_offsets[side]
                    mesh = pose(rotations)
            mesh = animate_upper_body(mesh, rotations, spine, mouths[t,1:], eyes[t,:,:3].ravel())
        correction=adjustments.get(str(t))
        if correction:
            mesh=apply_adjustment(mesh,correction)
        mesh,lift_height,lift_front=lift_hands(mesh,lift_height,lift_front)
        yield mesh

def render_frames(clip, clip_name=""):
    for mesh in render_meshes(clip, clip_name):
        yield draw_mesh(mesh)

# Tint the native eyeball faces so rotations are visible on the plain mesh.
eye_tint=np.ones((len(faces),3))
for eye_joint in (23,24):
    delta=vertices[faces].mean(axis=1)-joints[eye_joint]
    front=(weights[faces,eye_joint].mean(axis=1)>.9) & (delta[:,2]>.008)
    radius=np.linalg.norm(delta[:,:2],axis=1)
    eye_tint[front & (radius<.0058)]=[.36,.44,.46]
    eye_tint[front & (radius<.0026)]=[.13,.15,.16]


def brow_ribbons():
    # Anchor the brow tint to actual forehead triangles so it moves with skin
    # and disappears behind a hand that passes in front of the face.
    landmarks=(vertices[lm_tri]*lm_bary[:,:,None]).sum(axis=1)
    triangles=vertices[faces]
    skin=(triangles[:,:,2].mean(axis=1)>.03) & (triangles[:,:,1].mean(axis=1)>.27)
    ids=np.flatnonzero(skin)
    tri=triangles[ids]
    a=tri[:,0,:2]
    u=tri[:,1,:2]-a
    v=tri[:,2,:2]-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    det=np.where(abs(det)>1e-12,det,np.nan)
    anchors=[]; bary=[]; ribbon=[]
    for indices in (range(5),range(9,4,-1)):
        points=landmarks[list(indices)]
        start=len(anchors)
        for idx,t in enumerate(np.linspace(0,4,25)):
            k=min(int(t),3)
            f=t-k
            prev,p0,p1,nxt=points[[max(0,k-1),k,k+1,min(4,k+2)]]
            center=.5*((2*p0)+(-prev+p1)*f+(2*prev-5*p0+4*p1-nxt)*f*f+(-prev+3*p0-3*p1+nxt)*f**3)
            thickness=.00035+.0017*np.sin(np.pi*(.01+.96*t/4))**.65
            for sign in (-1,1):
                d=center[:2]+[0,sign*thickness]-a
                x=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/det
                y=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/det
                w=np.stack([1-x-y,x,y],axis=1)
                depth=np.where((w>=-1e-5).all(axis=1),(w*tri[:,:,2]).sum(axis=1),-np.inf)
                best=depth.argmax()
                anchors.append(faces[ids[best]])
                bary.append(w[best])
            if idx:
                i=start+2*idx
                ribbon.extend([[i-2,i-1,i],[i-1,i+1,i]])
    return np.asarray(anchors),np.asarray(bary),np.asarray(ribbon)

brow_anchors,brow_bary,brow_faces=brow_ribbons()


def draw_mesh(mesh, size=(640,550), scale=560, origin=None):
    if origin is None:
        origin=[320,20+vertices[:,1].max()*scale]
    brow=(mesh[brow_anchors]*brow_bary[:,:,None]).sum(axis=1)
    brow[:,2]+=.00035
    tri=np.concatenate([mesh[faces],brow[brow_faces]])
    xy=tri[:,:,:2]*[scale,-scale]+origin
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    light=np.clip(normals[:len(faces)]@[-.35,.5,.79],0,1)
    colors=((np.array([61,91,104])+light[:,None]*[147,143,135])*eye_tint).astype(int)
    colors=np.vstack((colors,np.tile([78,91,94],(len(brow_faces),1))))
    # Resolve depth per pixel so a passing hand or a closing lid can hide
    # the iris, and brow markings sit on the forehead without draw-order gaps.
    front=normals[:,2]>0
    front[len(faces):]=True
    lower=np.maximum(np.floor(xy.min(1)).astype(int),[0,0])
    upper=np.minimum(np.ceil(xy.max(1)).astype(int),np.array(size)-1)
    span=np.maximum(upper-lower+1,0)
    areas=span[:,0]*span[:,1]
    visible=np.flatnonzero(front & (areas>0))
    depth=np.full(size[0]*size[1],-np.inf)
    pixels=np.tile(np.uint8([20,33,46]),(len(depth),1))
    for faces_in_batch in np.array_split(visible,max(1,int(areas[visible].sum()//180000)+1)):
        area=areas[faces_in_batch]
        ids=np.repeat(faces_in_batch,area)
        off=np.arange(len(ids))-np.repeat(np.cumsum(area)-area,area)
        x=lower[ids,0]+off%span[ids,0]
        y=lower[ids,1]+off//span[ids,0]
        u=xy[ids,1]-xy[ids,0]
        v=xy[ids,2]-xy[ids,0]
        det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
        d=np.stack((x+.5,y+.5),axis=1)-xy[ids,0]
        det=np.where(abs(det)>1e-10,det,np.nan)
        a=(d[:,0]*v[:,1]-d[:,1]*v[:,0])/det
        b=(u[:,0]*d[:,1]-u[:,1]*d[:,0])/det
        inside=(a>=0)&(b>=0)&(a+b<=1)
        idx=ids[inside];a=a[inside];b=b[inside]
        z=(1-a-b)*tri[idx,0,2]+a*tri[idx,1,2]+b*tri[idx,2,2]
        pixel=y[inside]*size[0]+x[inside]
        np.maximum.at(depth,pixel,z)
        nearest=z>=depth[pixel]
        pixels[pixel[nearest]]=colors[idx[nearest]]
    return Image.fromarray(pixels.reshape(size[1],size[0],3)).quantize(colors=128)
