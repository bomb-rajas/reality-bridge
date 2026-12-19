"""Pinhole camera placement: visibility of task points and occlusion by arm capsules.

shortcut: capsules are approximated by spheres sampled along each link (per_link points), so
occlusion is conservative only up to sphere spacing; upgrade to exact segment-to-segment distance
if the sphere count becomes the bottleneck.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    position: tuple
    target: tuple
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def _world_to_cam(cam):
    """Rows: camera right, down, forward (OpenCV convention), world up = +z (+y when looking straight down)."""
    f = np.asarray(cam.target, float) - np.asarray(cam.position, float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.99 else np.array([0.0, 1.0, 0.0])  # fallback for overhead views
    down = -(up - up.dot(f) * f)
    down /= np.linalg.norm(down)
    right = np.cross(down, f)
    return np.stack([right, down, f])


def project(cam, pts):
    """Pixel coordinates (N, 2) and depth (N,) of world points."""
    pc = (np.asarray(pts, float) - np.asarray(cam.position, float)) @ _world_to_cam(cam).T
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.fx * pc[:, 0] / z + cam.cx
        v = cam.fy * pc[:, 1] / z + cam.cy
    return np.stack([u, v], axis=1), z


def in_view(cam, pts):
    uv, z = project(cam, pts)
    return (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)


def capsule_spheres(joints, per_link):
    """Sphere centres (M, 3) sampled along the polyline of joint origins (first joint excluded)."""
    joints = np.asarray(joints, float)
    t = np.linspace(0.0, 1.0, per_link + 1)[1:]
    segs = [a + t[:, None] * (b - a) for a, b in zip(joints[:-1], joints[1:])]
    return np.concatenate(segs) if segs else np.empty((0, 3))


def occluded(cam_pos, pts, centers, radius, eps=0.02):
    """True where the segment cam->point passes within radius of a sphere centre.

    Only occluders whose projection parameter lies in (0, 1 - eps) count, so spheres behind the
    camera, beyond the target, or touching the target itself are ignored.
    """
    c = np.asarray(cam_pos, float)
    d = np.asarray(pts, float) - c  # (N, 3)
    L2 = (d * d).sum(1)[:, None]  # (N, 1)
    w = np.asarray(centers, float) - c  # (M, 3)
    t = (d @ w.T) / L2  # (N, M)
    closest = c + t[..., None] * d[:, None, :]  # (N, M, 3)
    dist = np.linalg.norm(np.asarray(centers, float)[None] - closest, axis=-1)
    hit = (t > 0) & (t < 1 - eps) & (dist < radius)
    return hit.any(axis=1)


def score_camera(cam, task, sphere_sets, radius, eps=0.02):
    """(coverage, mean pixel density in px/mm) over task points and arm postures.

    coverage = mean over postures of the fraction of task points in view and not occluded.
    sphere_sets: one (M, 3) array of occluder sphere centres per sampled arm posture.
    """
    covs, depths = [], []
    in_v = in_view(cam, task)
    _, z_all = project(cam, task)
    for spheres in sphere_sets:
        vis = in_v & ~occluded(cam.position, task, spheres, radius, eps)
        covs.append(vis.mean())
        depths.append(z_all[vis])
    depths = np.concatenate(depths) if depths else np.empty(0)
    px_per_mm = float(np.mean(cam.fx / depths) / 1000.0) if depths.size else 0.0
    return float(np.mean(covs)), px_per_mm
