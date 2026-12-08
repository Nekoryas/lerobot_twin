"""Resting-cube pose from the table plane and the colour silhouette (twin_depot.table_plane)."""

import cv2
import numpy as np
import pytest

from twin_depot import table_plane
from twin_depot.cuboid_pnp import CENTRED, HALF

K = np.array([[544.0, 0, 320], [0, 544.0, 180], [0, 0, 1]])
FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def camera_from_base(tilt_deg):
    """Camera 450 mm from the base origin, looking down at the table ``tilt_deg`` from vertical."""
    a = np.radians(tilt_deg)
    eye = np.array([-450 * np.sin(a), 60.0, 450 * np.cos(a)])
    target = np.array([0.0, 0.0, 0.0])
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, -r @ eye
    return t


def render(t_cb, centre_base, yaw_deg, bgr=(170, 80, 30)):
    """A blue cube with shaded faces on a grey table, plus its true camera pose."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    rot_base = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    pose = t_cb @ np.block([[rot_base, np.asarray(centre_base, float)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    pts_cam = CENTRED @ pose[:3, :3].T + pose[:3, 3]
    px = (pts_cam @ K.T)[:, :2] / pts_cam[:, 2:]
    img = np.full((360, 640, 3), 200, np.uint8)
    order = sorted(FACES, key=lambda f: -pts_cam[list(f), 2].mean())  # painter's algorithm
    for i, f in enumerate(order):
        shade = 0.65 + 0.35 * i / len(order)
        cv2.fillConvexPoly(img, np.rint(px[list(f)]).astype(np.int32), [int(v * shade) for v in bgr])
    return img, pose, px


def estimate(pose, px, noise_deg=12.0, noise_mm=35.0, seed=0):
    """What the corner detector + PnP hands over: right colour and box, a badly wrong 6-DoF pose."""
    rng = np.random.default_rng(seed)
    bad = pose.copy()
    bad[:3, :3] = cv2.Rodrigues(np.radians(noise_deg) * rng.normal(size=3))[0] @ pose[:3, :3]
    bad[:3, 3] = pose[:3, 3] * (1 + noise_mm / np.linalg.norm(pose[:3, 3]))
    x, y, w, h = cv2.boundingRect(np.float32(px))
    return {"color": "blue", "box": [x, y, w, h], "camera_pose": bad.tolist(), "camera_xyz": bad[:3, 3].tolist()}


@pytest.mark.parametrize("tilt", [25, 40, 55])
@pytest.mark.parametrize("yaw", [10, 37, 71])
def test_resting_cube_recovered_despite_bad_pnp(tilt, yaw):
    t_cb = camera_from_base(tilt)
    img, pose, px = render(t_cb, [40.0, -30.0, HALF], yaw)
    est = estimate(pose, px, seed=tilt + yaw)
    plane = table_plane.plane_from_base(t_cb)
    fit = table_plane.fit_resting(est, cv2.cvtColor(img, cv2.COLOR_BGR2HSV), K, None, plane)
    assert fit is not None and fit["table_fit"]
    assert np.linalg.norm(np.array(fit["camera_xyz"]) - pose[:3, 3]) < 1.5
    # yaw is only defined modulo the cube's 90-degree symmetry
    got = np.asarray(fit["camera_pose"])[:3, :3]
    rel = np.linalg.inv(t_cb[:3, :3]) @ got
    err = (np.degrees(np.arctan2(rel[1, 0], rel[0, 0])) - yaw + 45) % 90 - 45
    assert abs(err) < 2.5


def test_lifted_cube_keeps_pnp_pose():
    t_cb = camera_from_base(40)
    img, pose, px = render(t_cb, [40.0, -30.0, HALF + 70.0], 20)
    est = estimate(pose, px, noise_deg=3, noise_mm=5)
    plane = table_plane.plane_from_base(t_cb)
    assert table_plane.fit_resting(est, cv2.cvtColor(img, cv2.COLOR_BGR2HSV), K, None, plane) is table_plane.LIFTED
    before = dict(est)
    table_plane.apply([est], img, K, None, plane)
    assert est == before                                # lifted: the PnP pose is kept


def test_unclear_silhouette_stays_on_the_plane():
    """A hand over most of the cube: no silhouette fit, but the PnP direction is put back on the plane."""
    t_cb = camera_from_base(40)
    img, pose, px = render(t_cb, [40.0, -30.0, HALF], 30)
    x, y, w, h = cv2.boundingRect(np.float32(px))
    img[y - 5: y + int(0.8 * h), x - 5: x + w + 5] = (120, 160, 210)  # skin-coloured occluder
    est = estimate(pose, px, noise_deg=8, noise_mm=40, seed=3)
    ests = [est]
    table_plane.apply(ests, img, K, None, table_plane.plane_from_base(t_cb))
    assert ests[0]["table_fit"] == "bearing"
    n, d = table_plane.plane_from_base(t_cb)
    assert abs(n @ np.array(ests[0]["camera_xyz"]) - d) < 1e-6   # exactly on the plane of resting centres
    assert np.linalg.norm(np.array(ests[0]["camera_xyz"]) - pose[:3, 3]) < 15


def test_apply_without_plane_is_a_no_op():
    est = [{"color": "blue", "camera_xyz": [1, 2, 3]}]
    table_plane.apply(est, np.zeros((10, 10, 3), np.uint8), K, None, None)
    assert est == [{"color": "blue", "camera_xyz": [1, 2, 3]}]
