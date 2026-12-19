"""Camera placement: pinhole projection, visibility, capsule occlusion, coverage score."""
import numpy as np

from reality_bridge.workspace.camera import Camera, capsule_spheres, in_view, occluded, score_camera

CAM = Camera(position=(0, 0, 1.0), target=(0, 0, 0), fx=300, fy=300, cx=320, cy=240, width=640, height=480)
ORIGIN = np.array([[0.0, 0.0, 0.0]])


def test_point_behind_camera_not_visible():
    assert not in_view(CAM, np.array([[0.0, 0.0, 2.0]]))[0]


def test_on_axis_point_visible():
    assert in_view(CAM, ORIGIN)[0]


def test_sphere_on_ray_occludes():
    centers = np.array([[0.0, 0.0, 0.5]])
    assert occluded(CAM.position, ORIGIN, centers, radius=0.05)[0]


def test_capsule_straddling_ray_occludes_and_shifted_capsule_does_not():
    straddle = capsule_spheres(np.array([[-0.2, 0, 0.5], [0.2, 0, 0.5]]), per_link=8)
    shifted = capsule_spheres(np.array([[0.1, 0, 0.5], [0.5, 0, 0.5]]), per_link=8)
    assert occluded(CAM.position, ORIGIN, straddle, radius=0.03)[0]
    assert not occluded(CAM.position, ORIGIN, shifted, radius=0.03)[0]


def test_occluder_past_target_is_ignored():
    centers = np.array([[0.0, 0.0, -0.3]])  # behind the target, off the camera ray segment
    assert not occluded(CAM.position, ORIGIN, centers, radius=0.05)[0]


def test_empty_scene_wide_fov_covers_all_points():
    pts = np.random.default_rng(0).uniform(-0.05, 0.05, size=(50, 3))
    coverage, px_per_mm = score_camera(CAM, pts, [np.empty((0, 3))], radius=0.03)
    assert coverage == 1.0
    assert px_per_mm > 0
