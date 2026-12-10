"""Triangle crossing checks for the five finger surfaces on each SMPL-X hand."""
import numpy as np
from itertools import combinations


class FingerSurface:
    def __init__(self, triangles):
        self.triangles = triangles
        self.low = triangles.min(axis=1)
        self.high = triangles.max(axis=1)
        self.bounds = (self.low.min(axis=0), self.high.max(axis=0))


def edges_pierce(a, b):
    # Test all three edges of A against the interior of triangle B.
    edge = np.roll(a, -1, axis=1) - a
    u = b[:, 1] - b[:, 0]
    v = b[:, 2] - b[:, 0]
    normal = np.cross(u, v)
    rel = a - b[:, None, 0]
    denom = (edge * normal[:, None]).sum(axis=2)
    valid = abs(denom) > 1e-15
    t = -(rel * normal[:, None]).sum(axis=2) / np.where(valid, denom, 1)
    hit = rel + t[:, :, None] * edge
    nu = np.cross(v, normal)
    nv = np.cross(normal, u)
    area = (normal * normal).sum(axis=1)[:, None]
    x = (hit * nu[:, None]).sum(axis=2)
    y = (hit * nv[:, None]).sum(axis=2)
    return np.any(valid & (t > 1e-6) & (t < 1-1e-6) &
                  (x > area*1e-7) & (y > area*1e-7) & (x+y < area*(1-1e-7)), axis=1)


def crosses(a, b):
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    if np.any(lo > hi):
        return False
    def in_box(surface):
        return np.flatnonzero(((surface.high >= lo) & (surface.low <= hi)).all(axis=1))
    ia, ib = in_box(a), in_box(b)
    if not len(ia) or not len(ib):
        return False
    low_a, high_a = a.low[ia], a.high[ia]
    low_b, high_b = b.low[ib], b.high[ib]
    candidates = np.ones((len(ia),len(ib)), dtype=bool)
    for axis in range(3):
        candidates &= (low_a[:,None,axis] <= high_b[None,:,axis])
        candidates &= (high_a[:,None,axis] >= low_b[None,:,axis])
    i,j = np.where(candidates)
    if not len(i):
        return False
    ta, tb = a.triangles[ia[i]], b.triangles[ib[j]]
    return bool(edges_pierce(ta,tb).any() or edges_pierce(tb,ta).any())


def finger_faces(weights, faces):
    # Exclude shared webbing at each knuckle, where touching is anatomical.
    return [[faces[weights[:,b:b+3].sum(axis=1)[faces].min(axis=1) > .5]
             for b in range(start,start+15,3)] for start in (25,40)]


def crossing_pairs(mesh, groups):
    surfaces = [FingerSurface(mesh[group]) for group in groups]
    return [(i,j) for i,j in combinations(range(5),2) if crosses(surfaces[i],surfaces[j])]
