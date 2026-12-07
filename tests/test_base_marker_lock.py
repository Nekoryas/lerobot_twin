"""Locate-once base marker: lock after agreeing sightings, ignore occlusion and odd frames, relock on a real move."""

import cv2
import numpy as np
import pytest

from twin_depot import base_marker
from twin_depot.base_marker import DEFAULTS, LOCK_FRAMES, RELOCK_FRAMES, Locator, base_from_marker, dictionary

K = np.array([[1088.0, 0, 640], [0, 1088.0, 360], [0, 0, 1]])
SIDE_PX, MARGIN = 400, 100


def camera_from_base(tilt_deg, shift=(0.0, 0.0, 0.0)):
    a = np.radians(tilt_deg)
    target = np.array([-60.0, 0.0, 0.0])
    eye = target + 420 * np.array([-np.sin(a), 0.15, np.cos(a)]) / np.linalg.norm([-np.sin(a), 0.15, np.cos(a)])
    eye = eye + shift
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.stack([x, y, z])
    t[:3, 3] = -t[:3, :3] @ eye
    return t


def render(t_cb, rng=None):
    marker = cv2.aruco.generateImageMarker(dictionary(DEFAULTS["dictionary"]), DEFAULTS["id"], SIDE_PX)
    sheet = np.full((SIDE_PX + 2 * MARGIN,) * 2, 255, np.uint8)
    sheet[MARGIN:-MARGIN, MARGIN:-MARGIN] = marker
    s = DEFAULTS["side_mm"] / SIDE_PX
    a = np.array([[s, 0, -(MARGIN + SIDE_PX / 2) * s], [0, s, -(MARGIN + SIDE_PX / 2) * s], [0, 0, 1]])
    c_m = t_cb @ base_from_marker(DEFAULTS)
    h = K @ np.column_stack([c_m[:3, 0], c_m[:3, 1], c_m[:3, 3]]) @ a
    img = cv2.warpPerspective(sheet, h, (1280, 720), flags=cv2.INTER_AREA, borderValue=200)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def gap(pose, truth):
    return np.linalg.norm(np.asarray(pose)[:3, 3] - truth[:3, 3])


@pytest.fixture(autouse=True)
def lock_on(monkeypatch):
    monkeypatch.setattr(base_marker, "LOCK", True)


def test_locks_then_ignores_occlusion_and_odd_frames():
    rng = np.random.default_rng(0)
    truth = camera_from_base(40)
    loc = Locator(dict(DEFAULTS))
    for i in range(LOCK_FRAMES + 5):
        r = loc.locate(render(truth, rng), K, None)
    assert r["locked"] and gap(r["camera_from_base"], truth) < 2.0
    frozen = np.array(r["camera_from_base"])
    blank = np.full((720, 1280, 3), 200, np.uint8)
    for _ in range(20):                                   # hand over the marker
        r = loc.locate(blank, K, None)
        assert r["locked"] and np.array_equal(np.array(r["camera_from_base"]), frozen)
    for _ in range(RELOCK_FRAMES - 1):                    # a few frames from elsewhere: not enough to unlock
        r = loc.locate(render(camera_from_base(40, (60, 0, 0)), rng), K, None)
    assert r["locked"] and np.array_equal(np.array(r["camera_from_base"]), frozen)
    r = loc.locate(render(truth, rng), K, None)            # back to normal resets the count
    assert r["locked"] and np.array_equal(np.array(r["camera_from_base"]), frozen)


def test_relocks_after_the_camera_really_moves():
    rng = np.random.default_rng(1)
    loc = Locator(dict(DEFAULTS))
    for _ in range(LOCK_FRAMES + 2):
        loc.locate(render(camera_from_base(40), rng), K, None)
    assert loc.locked
    moved = camera_from_base(45, (40, -30, 0))
    for _ in range(RELOCK_FRAMES + LOCK_FRAMES + 2):
        r = loc.locate(render(moved, rng), K, None)
    assert r["locked"] and gap(r["camera_from_base"], moved) < 2.0


def test_continuous_mode_when_disabled(monkeypatch):
    monkeypatch.setattr(base_marker, "LOCK", False)
    loc = Locator(dict(DEFAULTS))
    r = loc.locate(render(camera_from_base(40)), K, None)
    assert not r["locked"] and r["lock_progress"] is None and r["camera_from_base"] is not None


def test_locks_even_when_single_sightings_scatter_by_a_centimetre():
    """An oblique or small marker: each sighting off by ~1 cm; the lock still forms and lands within ~3 mm."""
    rng = np.random.default_rng(7)
    truth = camera_from_base(40)
    loc = Locator(dict(DEFAULTS))
    for _ in range(3 * LOCK_FRAMES):
        noisy = truth.copy()
        noisy[:3, 3] += rng.normal(0, 6.0, 3)
        noisy[:3, :3] = cv2.Rodrigues(np.radians(0.8) * rng.normal(size=3))[0] @ noisy[:3, :3]
        loc._offer_locked(noisy @ np.eye(4), 0.2)
        if loc.locked:
            break
    assert loc.locked and gap(loc.pose, truth) < 3.0
    for _ in range(RELOCK_FRAMES + 2):                      # the same scatter must not look like a moved camera
        noisy = truth.copy()
        noisy[:3, 3] += rng.normal(0, 6.0, 3)
        loc._offer_locked(noisy, 0.2)
    assert loc.locked
