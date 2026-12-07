"""The base marker: frame conventions, pose accuracy on synthetic frames, occlusion, a moved camera, printing."""

import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image
from twin_depot import base_marker as bm

K = np.array([[920.0, 0, 640.0], [0, 920.0, 360.0], [0, 0, 1]])  # a plausible 1280x720 phone camera
PARAMS = {"dictionary": "5X5_50", "id": 0, "side_mm": 50.0, "center_mm": [-80.0, 0.0, 0.0], "heading_deg": 0.0}
# Cameras standing in front of the arm, looking at it (base frame, mm): (eye, target).
CAMERAS = [([-380, -140, 300], [0, 0, 40]), ([-300, 220, 260], [-40, 0, 40]), ([-620, 0, 520], [0, 0, 0])]


def look_at(eye, target):
    """camera_from_base for a camera at ``eye`` looking at ``target`` (base frame, mm). OpenCV camera axes:
    X right, Y down, Z forward."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera = np.eye(4)
    camera[0, :3], camera[1, :3], camera[2, :3] = right, down, forward  # rows: the camera axes in the base frame
    camera[:3, 3] = -camera[:3, :3] @ np.asarray(eye, float)
    return camera


def rodtrig(transform):
    return cv2.Rodrigues(transform[:3, :3])[0], np.asarray(transform[:3, 3], np.float64).reshape(3, 1)


def frame(camera_from_base, params=PARAMS, size=(1280, 720)):
    """A grey scene with the printed marker on its white sheet, lying where that camera sees it.
    camera_from_marker = camera_from_base @ base_from_marker."""
    camera_from_marker = camera_from_base @ bm.base_from_marker(params)
    reach = params["side_mm"] / 2 * 1.6  # the printed sheet: the marker plus its white quiet zone
    sheet_corners = np.float32([[-reach, -reach, 0], [reach, -reach, 0], [reach, reach, 0], [-reach, reach, 0]])
    pixels = cv2.projectPoints(sheet_corners.reshape(1, -1, 3), *rodtrig(camera_from_marker), K, None)[0]
    side = 600
    sheet = np.full((side * 8 // 5, side * 8 // 5), 255, np.uint8)
    marker = cv2.aruco.generateImageMarker(bm.dictionary(params["dictionary"]), params["id"], side)
    offset = (sheet.shape[0] - side) // 2
    sheet[offset:offset + side, offset:offset + side] = marker
    n = sheet.shape[0]
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), pixels.reshape(4, 2))
    return cv2.warpPerspective(sheet, warp, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=140)


def errors(found, expected):
    change = np.linalg.inv(np.asarray(expected)) @ np.asarray(found)
    return float(np.linalg.norm(change[:3, 3])), math.degrees(math.acos(float(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1))))


def settle(locator, image, frames=40):
    result = {}
    for _ in range(frames):
        result = locator.locate(image, K, None)
    return result


def test_printed_top_edge_follows_the_entered_heading():
    top = np.array([0.0, -1.0, 0.0])  # -Y of the marker frame is the direction its printed top points to
    for heading, direction in ((0.0, [1, 0]), (90.0, [0, 1]), (-90.0, [0, -1]), (180.0, [-1, 0])):
        params = {**PARAMS, "heading_deg": heading, "center_mm": [12.0, -30.0, 1.5]}
        marker = bm.base_from_marker(params)
        assert marker[:3, 3].tolist() == [12.0, -30.0, 1.5]
        assert np.allclose(marker[:3, :3] @ top, [*direction, 0.0], atol=1e-9)
        assert np.isclose(np.linalg.det(marker[:3, :3]), 1.0)
        assert bm.validate(params) == params


@pytest.mark.parametrize("change, message", [
    ({"dictionary": "nope"}, "字典"),
    ({"id": 50}, "ID"),
    ({"id": 1.5}, "ID"),
    ({"side_mm": 5}, "边长"),
    ({"side_mm": float("nan")}, "边长"),
    ({"center_mm": [1, 2]}, "码中心需要"),
    ({"center_mm": [1, "a", 3]}, "码中心 Y"),
    ({"center_mm": [1, True, 3]}, "码中心 Y"),
    ({"heading_deg": 400}, "朝向"),
])
def test_invalid_marker_descriptions_are_rejected_with_a_reason(change, message):
    with pytest.raises(ValueError, match=message):
        bm.validate({**PARAMS, **change})


def test_defaults_are_valid_and_ids_follow_the_dictionary():
    assert bm.validate({}) == bm.DEFAULTS
    assert bm.validate({"dictionary": "4X4_50", "id": 49})["id"] == 49
    with pytest.raises(ValueError, match="ID"):
        bm.validate({"dictionary": "4X4_50", "id": 50})


@pytest.mark.parametrize("eye,target", CAMERAS)
def test_base_pose_is_recovered_from_the_marker(eye, target):
    truth = look_at(eye, target)  # camera_from_base
    image = frame(truth)
    assert image.shape == (720, 1280) and image.min() < 128 < image.max()
    result = settle(bm.Locator(PARAMS), image)
    assert result["seen"] and not result["held"]
    assert result["error_px"] < 0.5, result["error_px"]
    offset_mm, tilt_deg = errors(result["camera_from_base"], truth)
    # Measured on these synthetic frames: 1.5 mm at 370 mm, 2.5 mm at 440 mm and 4.4 mm at 650 mm from the marker,
    # with a 50 mm marker. It is the slant of a flat marker that turns sub-pixel corner bias into depth error, so
    # the bound is deliberately loose but still catches a wrong frame convention (tens to hundreds of mm).
    assert offset_mm < 6.0, (offset_mm, tilt_deg)
    assert tilt_deg < 1.5, (offset_mm, tilt_deg)
    found, expected = (cv2.projectPoints(bm.BASE_PLATE_MM.reshape(1, -1, 3), *rodtrig(np.asarray(pose)), K, None)[0]
                       for pose in (result["camera_from_base"], truth))
    assert np.allclose(found, expected, atol=15.0)  # a few mm at half a metre is a dozen or so pixels


def test_a_different_heading_or_centre_moves_the_base_frame_as_expected():
    image = frame(look_at(*CAMERAS[0]))
    plain = np.asarray(settle(bm.Locator(PARAMS), image)["camera_from_base"])
    turned = np.asarray(settle(bm.Locator({**PARAMS, "heading_deg": 90.0}), image)["camera_from_base"])
    # Same printed sheet: a heading entered 90 degrees larger means the base frame is taken 90 degrees clockwise
    # about the marker centre (x, y) = (-80, 0). ``inv(turned) @ plain`` maps a point's new base coordinates back
    # to its old ones, i.e. it turns them +90 degrees about that centre.
    change = np.linalg.inv(turned) @ plain
    assert abs(math.degrees(math.atan2(change[1, 0], change[0, 0])) - 90) < 1.0
    assert np.allclose(change[:3, 3], [-80.0, 80.0, 0.0], atol=4.0)
    # The marker entered 30 mm further +Y in the base frame: the base origin then sits 30 mm further -Y.
    shifted = np.asarray(settle(bm.Locator({**PARAMS, "center_mm": [-80.0, 30.0, 0.0]}), image)["camera_from_base"])
    assert np.allclose(shifted[:3, 3], plain[:3, :3] @ [0.0, -30.0, 0.0] + plain[:3, 3], atol=3.0)


def test_a_hidden_marker_holds_the_last_pose_and_it_recovers_when_it_is_back():
    image = frame(look_at(*CAMERAS[0]))
    locator = bm.Locator(PARAMS)
    seen = settle(locator, image)
    blank = locator.locate(np.full((720, 1280), 140, np.uint8), K, None)
    assert not blank["seen"] and blank["held"] and blank["corners"] is None and blank["error_px"] is None
    assert blank["camera_from_base"] == seen["camera_from_base"]
    # The hidden frames are simply skipped, so the average over the seen frames is unchanged.
    assert settle(locator, image)["camera_from_base"] == seen["camera_from_base"]


def test_a_moved_camera_is_not_averaged_with_the_old_pose():
    first, second = (look_at(*camera) for camera in CAMERAS[:2])
    locator = bm.Locator(PARAMS)
    settle(locator, frame(first))
    result = {}
    for _ in range(bm.SMOOTH_FRAMES):
        result = locator.locate(frame(second), K, None)
    assert errors(result["camera_from_base"], second)[0] < 6.0
    assert errors(result["camera_from_base"], first)[0] > 20  # the two cameras are 57 mm apart here


def test_the_small_search_window_agrees_with_a_full_frame_search():
    image = frame(look_at(*CAMERAS[1]))
    windowed, everywhere = bm.Locator(PARAMS), bm.Locator(PARAMS)
    windowed.locate(image, K, None)
    second = windowed.locate(image, K, None)  # from the second frame on the marker is looked up near the last corners
    everywhere._corners = None  # forced to scan the whole frame instead
    whole = everywhere.locate(image, K, None)
    assert second["seen"] and whole["seen"]
    assert np.allclose(second["corners"], whole["corners"], atol=0.01)
    assert np.allclose(second["camera_from_base"], whole["camera_from_base"], atol=1e-6)


def test_no_marker_means_no_pose():
    result = bm.Locator(PARAMS).locate(np.full((720, 1280), 255, np.uint8), K, None)
    expected = {"seen": False, "held": False, "corners": None, "error_px": None, "camera_from_base": None}
    assert {k: result[k] for k in expected} == expected and not result["locked"]


def test_marker_png_prints_at_the_true_size_and_scans():
    png = bm.marker_png({**PARAMS, "side_mm": 60.0}, dpi=300)
    sheet = Image.open(io.BytesIO(png))
    assert tuple(sheet.info["dpi"]) == pytest.approx((300, 300), abs=0.01)  # PNG stores whole pixels per metre
    side = round(60.0 / 25.4 * 300)
    gray = np.asarray(sheet.convert("L"))
    rows = np.where((gray[:gray.shape[0] * 3 // 4] < 128).any(axis=1))[0]  # the caption below is not the marker
    columns = np.where((gray[:rows[-1] + 1] < 128).any(axis=0))[0]
    assert abs(rows[-1] - rows[0] + 1 - side) <= 2
    assert abs(columns[-1] - columns[0] + 1 - side) <= 2
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    assert (gray[top - 1, left:right] > 200).all() and (gray[bottom, left:right] > 200).all()
    assert (gray[top:bottom, left - 1] > 200).all() and (gray[top:bottom, right] > 200).all()
    corners, ids, _ = cv2.aruco.ArucoDetector(bm.dictionary("5X5_50")).detectMarkers(gray[top - 20:bottom + 20, left - 20:right + 20])
    assert ids is not None and int(ids.ravel()[0]) == 0


@pytest.mark.parametrize("dictionary, drawn", [("5X5_50", 7), ("4X4_50", 6), ("6X6_250", 8), ("36h11", 8)])
def test_the_screen_bitmap_is_crisp_and_reads_back(dictionary, drawn):
    # For showing the marker on a screen: whole pixels per module, nothing but black and white, and a white
    # margin of one module so that the picture alone is a valid marker (one without any margin is not).
    stamp = bm.dictionary(dictionary)
    assert stamp.markerSize + 2 == drawn  # the dictionary counts the data modules; the border adds two
    png = bm.marker_bitmap({**PARAMS, "dictionary": dictionary}, cell_px=40)
    sheet = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
    assert sheet.shape == ((drawn + 2) * 40, (drawn + 2) * 40)
    assert set(np.unique(sheet)) == {0, 255}
    cells = sheet.reshape(drawn + 2, 40, drawn + 2, 40)
    assert (cells == cells[:, :1, :, :1]).all()  # every module is one flat tone: no resampled inner edges
    assert (cells[0, :, 0, :] == 255).all() and (cells[-1, :, -1, :] == 255).all()  # the margin is white
    corners, ids, _ = cv2.aruco.ArucoDetector(stamp).detectMarkers(sheet)
    assert ids is not None and int(ids.ravel()[0]) == PARAMS["id"]


def test_draw_outlines_the_marker_and_the_base_frame_on_a_scaled_preview():
    plain = frame(look_at(*CAMERAS[0]))
    locator = bm.Locator(PARAMS)
    image = cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR)
    result = locator.locate(image, K, None)
    bm.draw(image, result, locator, K, None)
    assert (image != cv2.cvtColor(plain, cv2.COLOR_GRAY2BGR)).any()
    small = cv2.cvtColor(cv2.resize(plain, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    untouched = small.copy()
    bm.draw(small, result, locator, K, None, scale=0.5)
    red = (small[:, :, 2] > 200) & (small[:, :, 1] < 110) & (small[:, :, 0] < 110)
    assert red.sum() > 20, "the base +X axis should be drawn in red"
    fresh = untouched.copy()
    bm.draw(fresh, {"corners": None, "camera_from_base": None}, locator, K, None, scale=0.5)  # nothing to draw
    assert (fresh == untouched).all()
