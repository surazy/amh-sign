"""Apply final contact corrections in model coordinates, after face and torso posing."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(None)
def forearm_blend(side):
    from avatar_motion import vertices,joints,weights,HAND_SURFACES
    elbow,wrist=joints[[18+side,20+side]]
    axis=wrist-elbow
    t=np.clip((vertices-elbow)@axis/(axis@axis),0,1)
    t=t*t*(3-2*t)
    bones=[18+side,20+side,*range(25+15*side,40+15*side)]
    blend=t*weights[:,bones].sum(axis=1)
    # Translate the hand rigidly and distribute the offset along the forearm.
    blend[HAND_SURFACES[side][0]]=1
    return blend


@lru_cache(None)
def digit_geometry(side,digit):
    from avatar_motion import joints,vertices,weights
    root=25+side*15+3*digit
    blend=np.clip(weights[:,root:root+3].sum(1)*1.5,0,1)
    ids=np.flatnonzero(blend>1e-5)
    anchor=np.argsort(np.linalg.norm(vertices-joints[root],axis=1))[:16]
    return ids,blend[ids,None],anchor


def rotate_digit(mesh,side,digit,axis,angle):
    ids,blend,anchor=digit_geometry(side,digit)
    pivot=mesh[anchor].mean(0)
    v=mesh[ids]-pivot
    u=np.asarray(axis)
    rad=np.radians(angle)
    delta=np.sin(rad)*np.cross(u,v)+(1-np.cos(rad))*(np.outer(v@u,u)-v)
    mesh[ids]+=blend*delta


def apply_adjustment(mesh,record):
    for side,digit,axis,angle in record.get('digits',()):
        if angle is None:
            ids,blend,_=digit_geometry(side,digit)
            mesh[ids]+=blend*np.asarray(axis)
        else:
            rotate_digit(mesh,side,digit,axis,angle)
    for side,depth in enumerate(record.get('depth',())):
        if depth:
            mesh[:,2]+=depth*forearm_blend(side)
    return mesh


@lru_cache(None)
def adjustment_tables():
    path=Path(__file__).with_name('contact-adjustments.json')
    return json.loads(path.read_text(encoding='utf8'))


def clip_adjustments(name):
    return adjustment_tables().get(Path(name).stem,{})

def measured_clearance(mesh,front):
    """Release a prior hand ordering when the opposite order already clears."""
    from avatar_motion import clearance_shifts
    shifts,side=clearance_shifts(mesh,front)
    if front is not None and side is not None and max(shifts)>.005:
        alternative,other=clearance_shifts(mesh,1-side)
        if max(alternative)<=.005:
            return alternative,other
    return shifts,side

@lru_cache(None)
def hand_lift_weights():
    return np.maximum(forearm_blend(0),forearm_blend(1))


def lift_hands(mesh,previous_height,front):
    """Raise both hands together while tapering at the elbows and preserving contact."""
    from avatar_motion import crossing_pairs,FINGER_FACES
    height=min(.012,previous_height+.003)
    while height>.0005:
        raised=mesh.copy()
        raised[:,1]+=height*hand_lift_weights()
        shifts,side=measured_clearance(raised,front)
        if max(shifts)<=.005 and not any(crossing_pairs(raised,g) for g in FINGER_FACES):
            return raised,height,side
        height*=.5
    return mesh,0.,measured_clearance(mesh,front)[1]
