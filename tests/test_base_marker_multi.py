"""Several small markers on the robot base, solved together (twin_depot.base_marker)."""

import cv2
import numpy as np
import pytest

from twin_depot import base_marker
from twin_depot.base_marker import Locator, base_from_marker, dictionary, validate

K = np.array([[1088.0, 0, 640], [0, 1088.0, 360], [0, 0, 1]])
BASE_SET = {  # the three spots on the SO-101 base: top cap and the two wings (see base-markers-so101 sheet)
    "dictionary": "5X5_50",
    "markers": [
        {"id": 1, "side_mm": 22.0, "center_mm": [1.5, 0.0, 70.5], "heading_deg": 0.0},
        {"id": 2, "side_mm": 22.0, "center_mm": [34.5, 35.0, 15.5], "heading_deg": 0.0},
        {"id": 3, "side_mm": 22.0, "center_mm": [34.5, -35.0, 15.5], "heading_deg": 0.0},
    ],
}


def camera_from_base(tilt_deg=16, yaw_deg=-43, distance=560.0):
    # default: where the phone stood in the real workcell, ~(-54, 107, 568) mm in the base frame
    a, b = np.radians(tilt_deg), np.radians(yaw_deg)
    target = np.array([60.0, 0.0, 30.0])
    eye = target + distance * np.array([-np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a)])
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.stack([x, y, z])
    t[:3, 3] = -t[:3, :3] @ eye
    return t


def render(t_cb, markers, rng=None, px=240, margin=40):
    """Each marker as a white card with its pattern, warped into a grey 1280 x 720 frame."""
    img = np.full((720, 1280), 120, np.uint8)
    order = sorted(markers, key=lambda m: -(t_cb @ np.r_[m["center_mm"], 1])[2])   # far first
    for m in order:
        pattern = cv2.aruco.generateImageMarker(dictionary("5X5_50"), m["id"], px)
        card = np.full((px + 2 * margin,) * 2, 255, np.uint8)
        card[margin:-margin, margin:-margin] = pattern
        s = m["side_mm"] / px
        a = np.array([[s, 0, -(margin + px / 2) * s], [0, s, -(margin + px / 2) * s], [0, 0, 1]])
        c_m = t_cb @ base_from_marker(m)
        h = K @ np.column_stack([c_m[:3, 0], c_m[:3, 1], c_m[:3, 3]]) @ a
        warped = cv2.warpPerspective(card, h, (1280, 720), flags=cv2.INTER_AREA, borderValue=0)
        inside = cv2.warpPerspective(np.full_like(card, 255), h, (1280, 720), flags=cv2.INTER_NEAREST) > 0
        img[inside] = warped[inside]
    if rng is not None:
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def errors(pose, truth):
    change = np.linalg.inv(np.asarray(pose)) @ truth
    eye_err = np.linalg.norm(np.linalg.inv(np.asarray(pose))[:3, 3] - np.linalg.inv(truth)[:3, 3])
    tilt = np.degrees(np.arccos(np.clip(np.asarray(pose)[:3, 2] @ truth[:3, 2], -1, 1)))  # base +z in camera
    return eye_err, tilt, np.degrees(np.arccos(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1)))


@pytest.fixture(autouse=True)
def no_lock(monkeypatch):
    monkeypatch.setattr(base_marker, "LOCK", False)     # judge single frames


def test_validate_keeps_the_marker_list_and_rejects_duplicate_ids():
    params = validate(BASE_SET)
    assert [m["id"] for m in params["markers"]] == [1, 2, 3] and params["id"] == 1
    with pytest.raises(ValueError):
        validate({**BASE_SET, "markers": BASE_SET["markers"] + [dict(BASE_SET["markers"][0])]})


def test_three_markers_locate_the_base_in_one_frame():
    truth = camera_from_base()
    loc = Locator(validate(BASE_SET))
    r = loc.locate(render(truth, BASE_SET["markers"]), K, None)
    assert r["seen"] and r["seen_ids"] == [1, 2, 3] and r["error_px"] < 0.5
    eye, tilt, rot = errors(r["camera_from_base"], truth)
    assert eye < 2.0 and tilt < 0.3 and rot < 0.3


@pytest.mark.parametrize("visible, max_mm, max_deg", [([1, 3], 4.0, 0.5), ([1, 2], 4.0, 0.5), ([2, 3], 15.0, 1.5)])
def test_any_two_markers_still_locate_the_base(visible, max_mm, max_deg):
    """The top cap and a wing span two heights: nearly as good as all three. The two wings alone lie on one line
    in one plane, so the tilt about that line rests on each 22 mm marker: better than one marker, not more."""
    truth = camera_from_base()
    shown = [m for m in BASE_SET["markers"] if m["id"] in visible]
    r = Locator(validate(BASE_SET)).locate(render(truth, shown), K, None)
    assert r["seen_ids"] == visible
    eye, tilt, _ = errors(r["camera_from_base"], truth)
    assert eye < max_mm and tilt < max_deg


@pytest.mark.parametrize("visible", [[1], [2]])
def test_one_marker_alone_still_gives_a_rough_base(visible):
    """Seen from straight above one small planar marker is the weak case (tilt is poorly observed); the lock
    averaging and, better, a second marker in view take care of it."""
    truth = camera_from_base()
    shown = [m for m in BASE_SET["markers"] if m["id"] in visible]
    r = Locator(validate(BASE_SET)).locate(render(truth, shown), K, None)
    assert r["seen_ids"] == visible
    eye, tilt, _ = errors(r["camera_from_base"], truth)
    assert eye < 40.0 and tilt < 4.0


def test_from_a_low_side_view_the_top_marker_may_hide_a_wing_marker_and_it_still_works():
    truth = camera_from_base(40, 25, 520.0)
    r = Locator(validate(BASE_SET)).locate(render(truth, BASE_SET["markers"]), K, None)
    assert len(r["seen_ids"]) >= 2
    eye, tilt, _ = errors(r["camera_from_base"], truth)
    assert eye < 5.0 and tilt < 0.5


def test_three_small_markers_beat_one_small_marker_on_tilt():
    rng = np.random.default_rng(3)
    truth = camera_from_base()
    trio, single = [], []
    for _ in range(12):
        img = render(truth, BASE_SET["markers"], rng)
        trio.append(errors(Locator(validate(BASE_SET)).locate(img, K, None)["camera_from_base"], truth)[1])
        alone = {**BASE_SET, "markers": BASE_SET["markers"][:1]}
        single.append(errors(Locator(validate(alone)).locate(img, K, None)["camera_from_base"], truth)[1])
    assert np.median(trio) < 0.2 * np.median(single)


def test_lock_ignores_frames_where_the_arm_hides_some_markers(monkeypatch):
    """Locked on all three; then the arm covers two of them for many frames. A lone 22 mm marker is centimetres
    off, but it must not be taken for a moved camera. A real move with all three in view still relocks."""
    monkeypatch.setattr(base_marker, "LOCK", True)
    rng = np.random.default_rng(11)
    truth = camera_from_base()
    loc = Locator(validate(BASE_SET))
    for _ in range(base_marker.LOCK_FRAMES + 10):
        r = loc.locate(render(truth, BASE_SET["markers"], rng), K, None)
        if r["locked"]:
            break
    assert r["locked"] and errors(r["camera_from_base"], truth)[0] < 3.0
    frozen = np.array(r["camera_from_base"])
    for _ in range(3 * base_marker.RELOCK_FRAMES):                  # only the top cap marker in view
        r = loc.locate(render(truth, BASE_SET["markers"][:1], rng), K, None)
    assert r["locked"] and np.array_equal(np.array(r["camera_from_base"]), frozen)
    moved = camera_from_base(16, -60, 520.0)                          # the phone really was bumped
    for _ in range(base_marker.RELOCK_FRAMES + base_marker.LOCK_FRAMES + 12):
        r = loc.locate(render(moved, BASE_SET["markers"], rng), K, None)
    assert r["locked"] and errors(r["camera_from_base"], moved)[0] < 3.0
    # bumped again, to a spot where the top card hides one wing marker for good: it still relocks there
    hidden = camera_from_base(24, -30, 540.0)
    for _ in range(base_marker.RELOCK_FRAMES + base_marker.LOCK_FALLBACK + 5):
        r = loc.locate(render(hidden, BASE_SET["markers"], rng), K, None)
    assert r["locked"] and r["seen_ids"] == [1, 2] and errors(r["camera_from_base"], hidden)[0] < 20.0


def test_pairs_seen_in_turn_lock_like_all_three_together(monkeypatch):
    """The arm always hides one marker; swinging it shows {1, 2}, then {1, 3}. The phone and the base stand still,
    so the markers need not be seen together: the lock uses all three and is as good as one with all in view."""
    monkeypatch.setattr(base_marker, "LOCK", True)
    rng = np.random.default_rng(5)
    truth = camera_from_base()
    left = [m for m in BASE_SET["markers"] if m["id"] in (1, 2)]
    right = [m for m in BASE_SET["markers"] if m["id"] in (1, 3)]
    loc = Locator(validate(BASE_SET))
    r = None
    for n in range(4 * base_marker.MARKER_FRAMES):
        r = loc.locate(render(truth, left if (n // 5) % 2 == 0 else right, rng), K, None)
        if r["locked"]:
            break
    assert r["locked"] and n < base_marker.LOCK_FALLBACK            # did not wait for the fallback
    assert r["lock_error_px"] < 1.0 and all(m["used"] for m in r["markers"])
    eye, tilt, rot = errors(r["camera_from_base"], truth)
    assert eye < 2.0 and tilt < 0.3 and rot < 0.3


def test_a_marker_never_seen_does_not_hold_the_lock_back_and_is_added_later(monkeypatch):
    monkeypatch.setattr(base_marker, "LOCK", True)
    rng = np.random.default_rng(6)
    truth = camera_from_base()
    pair = [m for m in BASE_SET["markers"] if m["id"] in (1, 2)]
    loc = Locator(validate(BASE_SET))
    r = loc.locate(render(truth, pair, rng), K, None)
    assert not r["locked"] and "ID 3（右翼）" in r["hint"] and "往左翼那边摆" in r["hint"]
    for _ in range(base_marker.LOCK_FALLBACK):
        r = loc.locate(render(truth, pair, rng), K, None)
    assert r["locked"] and [m["used"] for m in r["markers"]] == [True, True, False]
    assert r["hint"].startswith("已锁定，还可补上 ID 3")
    for _ in range(base_marker.MARKER_FRAMES):                      # the arm swings away: ID 3 comes into view
        r = loc.locate(render(truth, BASE_SET["markers"], rng), K, None)
    assert r["locked"] and all(m["used"] for m in r["markers"]) and r["hint"] is None
    assert errors(r["camera_from_base"], truth)[0] < 2.0


def test_reset_forgets_the_lock_for_a_new_camera_connection(monkeypatch):
    monkeypatch.setattr(base_marker, "LOCK", True)
    loc = Locator(validate(BASE_SET))
    image = render(camera_from_base(), BASE_SET["markers"])
    for _ in range(base_marker.MARKER_FRAMES):
        r = loc.locate(image, K, None)
    assert r["locked"]
    loc.reset()
    r = loc.locate(np.zeros((720, 1280, 3), np.uint8), K, None)
    assert not r["locked"] and r["camera_from_base"] is None and not r["held"]
