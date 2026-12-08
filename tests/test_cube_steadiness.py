"""Steadiness of resting cubes and the second look (see docs/base_marker.md, "方块抖动与丢失")."""

import cv2
import numpy as np
import pytest

from twin_depot import table_plane
from twin_depot.cube_pose_tracking import DEPTH_HOLD_S, YAW_CONFIRM, YAW_SNAP_DEG, RigidCubeTracker
from twin_depot.cube_trial_observer import CONFIDENT, TrialObserver

K = np.array([[544.0, 0, 320], [0, 544.0, 180], [0, 0, 1]])
NORMAL = np.array([0.0, -0.3, -1.0]) / np.linalg.norm([0.0, -0.3, -1.0])  # table normal, camera frame


def resting(yaw_deg, z=600.0, x=0.0, fit=True):
    """A table-fitted cube (third axis = table normal) as table_plane hands it to the tracker."""
    e1 = np.cross(NORMAL, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    rot = cv2.Rodrigues(NORMAL * np.radians(yaw_deg))[0] @ np.column_stack([e1, np.cross(NORMAL, e1), NORMAL])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, [x, 0, z]
    return {"color": "red", "camera_xyz": pose[:3, 3].tolist(), "camera_pose": pose.tolist(),
            "color_support": 0.9, "confidence": 0.9, "table_fit": fit}


def yaw_of(track):
    rot = np.asarray(track["camera_pose"])[:3, :3]
    e1 = np.cross(NORMAL, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return np.degrees(np.arctan2(NORMAL @ np.cross(e1, rot[:, 0]), e1 @ rot[:, 0]))


def test_table_fitted_depth_is_trusted_even_when_it_jumps():
    """A cube pushed across the table changes range quickly; the plane measures that range, so it is shown."""
    tracker = RigidCubeTracker()
    for i in range(4):
        tracker.update([resting(0, z=600)], i * 0.07, K, None)
    for i, z in enumerate(np.linspace(600, 700, 12), start=4):
        (p,) = tracker.update([resting(0, z=z, x=2 * i)], i * 0.07, K, None)
        assert p["source"] == "observed"
    assert p["camera_xyz"][2] == pytest.approx(700, abs=3)


def test_yaw_noise_of_a_resting_cube_is_damped_but_a_real_turn_is_taken():
    tracker = RigidCubeTracker()
    rng = np.random.default_rng(1)
    shown = []
    for i in range(40):
        (p,) = tracker.update([resting(20 + rng.normal(0, 2.5))], i * 0.07, K, None)
        shown.append(yaw_of(p))
    assert np.std(shown[5:]) < 1.2  # 2.5 deg of measurement noise
    before = shown[-1]
    for i in range(40, 40 + YAW_CONFIRM):  # turned by hand: the cube stays turned
        (p,) = tracker.update([resting(20 + YAW_SNAP_DEG + 15)], i * 0.07, K, None)
        if i < 40 + YAW_CONFIRM - 1:
            assert yaw_of(p) == pytest.approx(before, abs=0.1)
    assert yaw_of(p) == pytest.approx(20 + YAW_SNAP_DEG + 15, abs=0.1)


def test_a_fit_flipping_between_two_yaws_does_not_flicker():
    """Seen live: at some places the fit alternates between yaws 20 degrees apart, a few frames each."""
    tracker = RigidCubeTracker()
    pattern = [65] * 8 + [45] * 3 + [65] * 2 + [45] * 4 + [65] * 9 + [45, 65, 45, 45, 65]
    shown = [yaw_of(tracker.update([resting(y)], i * 0.07, K, None)[0]) for i, y in enumerate(pattern)]
    spread = (np.array(shown) - shown[0] + 45) % 90 - 45
    assert np.ptp(spread) < 0.5


def test_occluded_cube_keeps_its_yaw():
    tracker = RigidCubeTracker()
    for i in range(3):
        tracker.update([resting(30)], i * 0.07, K, None)
    for i, y in enumerate([3, 27, 85, 8, 25], start=3):  # the corners' yaw without a silhouette fit
        (p,) = tracker.update([dict(resting(y), table_fit="bearing", confidence=0.45)], i * 0.07, K, None)
        assert (yaw_of(p) - 30 + 45) % 90 - 45 == pytest.approx(0, abs=0.1)  # a cube looks alike every 90 deg


def test_a_cube_carried_by_hand_is_shown_although_its_range_keeps_jumping():
    """Lifted off the table towards the camera: the PnP range changes faster than the depth gate accepts."""
    tracker = RigidCubeTracker()
    lifted = lambda z: dict(resting(0, z=z), table_fit=None, color_support=0.9, confidence=0.9)  # noqa: E731
    for i in range(3):
        tracker.update([lifted(500)], i * 0.07, K, None)
    hidden = 0
    for i, z in enumerate([300, 420, 280, 400, 260, 380] * 4, start=3):
        hidden += not tracker.update([lifted(z)], i * 0.07, K, None)
    assert hidden <= DEPTH_HOLD_S / 0.07 + 1  # once, until the held range expires - not for good


def test_occluded_cube_on_the_plane_is_still_shown():
    tracker = RigidCubeTracker()
    for i in range(3):
        tracker.update([resting(0)], i * 0.07, K, None)
    for i in range(3, 20):  # silhouette fit lost (a hand over it): bearing on the plane only
        (p,) = tracker.update([dict(resting(0), table_fit="bearing", confidence=0.45)], i * 0.07, K, None)
        assert p["source"] == "observed"


def test_corner_yaw_kept_when_the_silhouette_is_not_clearly_better():
    from test_table_plane import camera_from_base, estimate, render

    t_cb = camera_from_base(30)
    img, pose, px = render(t_cb, [40.0, -30.0, table_plane.HALF], 25)
    est = estimate(pose, px, noise_deg=0.0, noise_mm=20.0)
    bad = np.asarray(est["camera_pose"])
    bad[:3, :3] = cv2.Rodrigues(t_cb[:3, :3] @ [0, 0, np.radians(1.5)])[0] @ bad[:3, :3]  # 1.5 deg yaw error
    est["camera_pose"] = bad.tolist()
    fit = table_plane.fit_resting(est, cv2.cvtColor(img, cv2.COLOR_BGR2HSV), K, None, table_plane.plane_from_base(t_cb))
    got = np.linalg.inv(t_cb[:3, :3]) @ np.asarray(fit["camera_pose"])[:3, :3]
    yaw = np.degrees(np.arctan2(got[1, 0], got[0, 0]))
    assert (yaw - 25 + 45) % 90 - 45 == pytest.approx(1.5, abs=0.3)  # the corners' yaw, not a searched one


def _observer(looks):
    obs = object.__new__(TrialObserver)
    obs.pose_tracks = []
    obs.looked_at = []

    def look_closer(source, ratio, box):
        obs.looked_at.append(list(np.round(box)))
        return looks.pop(0) if looks else None

    obs.look_closer = look_closer
    return obs


def test_second_look_replaces_only_under_rated_candidates():
    image = source = np.zeros((360, 640, 3), np.uint8)
    corners = np.zeros((8, 2))
    weak = {"cls": 0, "conf": 0.2, "xywh": np.array([300.0, 300, 26, 27]), "corners": corners}
    sure = {"cls": 1, "conf": CONFIDENT + 0.2, "xywh": np.array([100.0, 100, 26, 27]), "corners": corners}
    obs = _observer([(0, 0.95, np.array([301.0, 300, 26, 27]), corners + 1)])
    kept = obs.closer_candidates([weak, sure], image, source)
    assert obs.looked_at == [[300, 300, 26, 27]]  # the confident one keeps its own corners
    by_cls = {c["cls"]: c for c in kept}
    assert by_cls[0]["conf"] == 0.95 and by_cls[0]["closer"]
    assert by_cls[1]["conf"] == sure["conf"] and "closer" not in by_cls[1]


def test_second_look_searches_for_a_tracked_cube_the_full_frame_missed():
    image = source = np.zeros((360, 640, 3), np.uint8)
    obs = _observer([(0, 0.9, np.array([200.0, 150, 26, 27]), np.zeros((8, 2)))])
    px = np.array([[200, 150], [226, 150], [226, 177], [200, 177]] * 2, float)
    obs.pose_tracks = [{"color": "red", "pixels": px.tolist()}]
    kept = obs.closer_candidates([], image, source)
    assert len(obs.looked_at) == 1 and len(kept) == 1 and kept[0]["closer"]
