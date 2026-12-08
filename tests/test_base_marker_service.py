"""End to end over the workcell's own HTTP contract, on loopback with an isolated config and synthetic frames:
the ArUco marker on the robot base registers the base, the camera (and with it every cube) is reported in the robot
base frame, the 3-D scene shows the arm, and a hidden marker holds the registration."""

import base64
import io
import json
import os
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np
import pytest
from PIL import Image
from test_base_marker import CAMERAS, K, PARAMS, frame, look_at
from test_workcell_service import Client, launch_workcell
from twin_depot import base_marker as bm
from twin_depot import joint_beacon
from twin_depot.workcell_link import observation_poses

TRUTH = look_at(*CAMERAS[0])  # camera_from_base of the synthetic camera
EYE = np.asarray(CAMERAS[0][0], float)


def jpeg(image):
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()


def pixels(data_url):
    """A 'data:image/jpeg;base64,…' picture as a BGR array."""
    return cv2.imdecode(np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture(scope="module", autouse=True)
def joint_port():
    """A private port for the station's joint listener, so the test never competes with a running workcell."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    os.environ["TWIN_JOINT_BEACON_PORT"] = str(port)
    yield port
    os.environ.pop("TWIN_JOINT_BEACON_PORT", None)


@pytest.fixture(scope="module")
def station(tmp_path_factory):
    # The calibrated intrinsics of the synthetic camera, in the form the station saves them.
    config = {"intrinsics": {"image_size": [1280, 720], "K": K.tolist(), "dist": []}}
    with launch_workcell(tmp_path_factory.mktemp("base-marker"), config) as client:
        yield client


def test_the_base_frame_mode_needs_a_marker_description_first(station):
    with pytest.raises(HTTPError) as denied:
        station.call("/frame-mode", {"mode": "base", "pipeline": "fast"})
    assert denied.value.code == 400 and "底座码" in denied.value.read().decode("utf-8")
    with pytest.raises(HTTPError) as invalid:
        station.call("/base-marker", {**PARAMS, "side_mm": 0})
    assert invalid.value.code == 400 and "边长" in invalid.value.read().decode("utf-8")
    assert station.call("/base-marker", PARAMS) == {"ok": True, "params": PARAMS}
    assert station.call("/frame-mode", {"mode": "base", "pipeline": "fast"}) == {"mode": "base", "pipeline": "fast"}
    with pytest.raises(HTTPError) as mixed:  # the flat-measurement pipeline has no base-frame form
        station.call("/frame-mode", {"mode": "base", "pipeline": "precision"})
    assert mixed.value.code == 400
    assert station.call("/state")["base_marker"] == {
        "seen": False, "held": False, "corners": None, "error_px": None, "camera_from_base": None,
        "configured": True, "params": PARAMS,
    }


def test_the_sheet_to_print_is_served_at_its_true_size(station):
    with build_opener(ProxyHandler({})).open(Request(station.origin + "/base-marker.png"), timeout=8) as response:
        assert response.headers.get_content_type() == "image/png"
        sheet = Image.open(io.BytesIO(response.read()))
    assert tuple(sheet.info["dpi"]) == pytest.approx((300, 300), abs=0.01)
    dark_rows = np.where((np.asarray(sheet.convert("L")) < 128).any(axis=1))[0]
    marker = dark_rows[dark_rows < sheet.size[1] * 3 // 4]
    assert abs(marker[-1] - marker[0] + 1 - round(PARAMS["side_mm"] / 25.4 * 300)) <= 2


def test_the_marker_registers_the_robot_base(station):
    pin = station.camera()
    session = station.start(pin)
    picture = jpeg(frame(TRUTH))
    station.upload(pin, session, picture)
    state = station.wait_state(lambda s: (s.get("base_marker") or {}).get("seen"), timeout=40)
    until = time.monotonic() + 30  # keep sending until the base locks (a few frames) and the scene renders
    while time.monotonic() < until:
        station.upload(pin, session, picture)
        state = station.call("/state")
        if state.get("sim") and (state.get("base_marker") or {}).get("seen") and state["base_marker"].get("locked"):
            break
        time.sleep(0.1)
    assert state["base_marker"]["locked"], state.get("status")

    assert state["frame_mode"] == "base" and state["pipeline"] == "fast"
    assert state["registered"] and state["base_configured"]
    marker = state["base_marker"]
    assert marker["configured"] and marker["params"] == PARAMS and marker["seen"] and not marker["held"]
    assert marker["error_px"] < 0.5 and len(marker["corners"]) == 4
    assert state["status"].startswith("底座码已锁定")
    assert state["device"] and state["model_name"]

    # What the scene needs: base_from_camera. Its translation is where the camera stands in the robot base frame.
    base_from_camera = np.asarray(state["camera_pose"])
    assert np.allclose(base_from_camera[:3, 3], EYE, atol=8.0), base_from_camera[:3, 3]
    change = base_from_camera @ TRUTH
    assert abs(np.degrees(np.arccos(np.clip((np.trace(change[:3, :3]) - 1) / 2, -1, 1)))) < 1.5

    # The preview carries the marker outline and the base frame drawn over it.
    preview = pixels(state["image"])
    assert preview.shape[:2] == (360, 640)
    red = (preview[:, :, 2] > 200) & (preview[:, :, 1] < 110) & (preview[:, :, 0] < 110)
    assert red.sum() > 20

    # The 3-D scene is rendered with the arm model at the origin and the camera where it really stands.
    scene = pixels(state["sim"])
    assert scene.shape[:2] == (360, 540)
    assert np.ptp(scene.reshape(-1, 3).astype(int), axis=0).max() > 60, "an empty scene would be a flat colour"


def test_the_warehouse_twin_is_given_the_camera_in_the_robot_base_frame(station):
    # This is what the shift (play.py) reads to draw the camera and the cubes next to the arm that follows the
    # real joints.
    sim = station.call("/sim-state")
    assert sim["frame_mode"] == "base" and sim["fresh"] and sim["registered"] and sim["camera_pose"]
    poses, label = observation_poses(sim)
    assert label == "Registered arm base"
    assert poses[0][0] is None  # the camera comes first
    assert np.allclose(poses[0][1][:3, 3], EYE, atol=8.0)
    assert np.allclose(poses[0][1][:3, :3], np.asarray(sim["camera_pose"])[:3, :3], atol=1e-9)


def test_a_cube_in_the_camera_frame_lands_where_the_base_frame_puts_it(station):
    # The station multiplies a cube pose by base_from_camera. Check that product against the synthetic camera:
    # a point 400 mm in front of the lens is the point TRUTH maps into the base frame.
    base_from_camera = np.asarray(station.call("/state")["camera_pose"])
    point = np.array([0.0, 0.0, 400.0, 1.0])
    assert np.allclose(base_from_camera @ point, np.linalg.inv(TRUTH) @ point, atol=8.0)


def test_a_hidden_marker_keeps_the_registration_and_it_recovers(station):
    pin = station.camera()
    session = station.start(pin)
    picture = jpeg(frame(TRUTH))
    station.upload(pin, session, picture)
    station.wait_state(lambda s: (s.get("base_marker") or {}).get("seen"), timeout=20)
    # A frame is only good for 1.5 s. On a busy machine the blank one can expire before it is processed, which
    # leaves "等待新的相机画面" instead of "marker hidden": send another one until one gets processed.
    blank = jpeg(np.full((720, 1280), 140, np.uint8))
    state, hidden = None, False
    for _ in range(5):
        station.upload(pin, session, blank)
        until = time.monotonic() + 10
        while time.monotonic() < until:
            state = station.call("/state")
            marker = state.get("base_marker")
            if marker is not None and not marker["seen"] and state.get("fresh"):
                hidden = True
                break
            time.sleep(0.08)
        if hidden:
            break
    assert hidden, f"the blank frame was never processed; last status was {state.get('status')!r}"
    assert state["base_marker"]["held"] and state["registered"] and state["camera_pose"]
    # hidden after one frame: not locked yet, so the status says so and tells how to get the lock
    assert state["status"].startswith("底座码还没锁定") and "露出来" in state["status"]
    station.upload(pin, session, picture)
    state = station.wait_state(lambda s: (s.get("base_marker") or {}).get("seen"), timeout=20)
    assert state["registered"] and not state["base_marker"]["held"]
    time.sleep(1.8)  # nothing arrived: the registration lapses with the frame instead of lingering
    state = station.call("/state")
    assert not state["fresh"] and not state["registered"] and "camera_pose" not in state


def test_the_marker_can_be_shown_on_a_screen(station):
    # For a tablet or a phone that shows the marker to the camera: /marker, reached over the station's own LAN
    # address or, as here, on the desk port. No pairing code: it is a public picture.
    http = build_opener(ProxyHandler({}))

    def fetch(path, kind):
        with http.open(Request(station.origin + path), timeout=8) as response:
            assert response.headers.get_content_type() == kind
            return response.read()

    page = fetch("/marker", "text/html").decode("utf-8")
    assert 'src="marker.png"' in page and "image-rendering: pixelated" in page and "<iframe" not in page

    def shown():
        image = np.asarray(Image.open(io.BytesIO(fetch("/marker.png", "image/png"))).convert("L"))
        ids = cv2.aruco.ArucoDetector(bm.dictionary("5X5_50")).detectMarkers(image)[1]
        return image.shape, ids.ravel().tolist()

    # 5x5 marker: 7 modules across plus a one-module white margin, 40 pixels per module
    assert shown() == ((360, 360), [0])  # the description on record
    station.call("/base-marker", {**PARAMS, "id": 3})
    assert shown() == ((360, 360), [3])  # and it follows whatever is saved
    station.call("/base-marker", PARAMS)


def test_the_lan_setup_port_offers_the_marker_page_too():
    # The page a tablet opens to show the marker: answered by the camera handler on the LAN setup port, where the
    # station's LAN address leads.
    from http.server import ThreadingHTTPServer
    from twin_depot import vision

    describe = lambda: {**PARAMS, "id": 5}  # noqa: E731 - what the workcell hands over
    server = ThreadingHTTPServer(("127.0.0.1", 0), vision.handler("setup", None, "pair", "127.0.0.1", 8843, None,
                                                                  marker_reply=describe))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        origin = f"http://127.0.0.1:{server.server_port}"
        http = build_opener(ProxyHandler({}))
        with http.open(Request(origin + "/marker"), timeout=8) as response:
            assert 'src="marker.png"' in response.read().decode("utf-8")
        with http.open(Request(origin + "/marker.png"), timeout=8) as response:
            image = np.asarray(Image.open(io.BytesIO(response.read())).convert("L"))
        ids = cv2.aruco.ArucoDetector(bm.dictionary("5X5_50")).detectMarkers(image)[1]
        assert ids.ravel().tolist() == [5]
        with http.open(Request(origin + "/"), timeout=8) as response:  # the phone's setup page, as before
            setup = response.read().decode("utf-8")
        assert 'href="https://127.0.0.1:8843/"' in setup and 'href="/marker"' in setup
    finally:
        server.shutdown()
        server.server_close()


def test_a_tablet_is_given_the_marker_page_as_a_qr_code():
    # A tablet gets the marker page by scanning a QR code in the panel. It must lead to the station's own LAN
    # port and really decode: the QR code of the ``连接相机`` dialog leads to the camera page instead.
    from twin_depot import robot_view

    connection = robot_view.describe_screen_page({"pair": "12345678", "local_url": "http://127.0.0.1:8874/camera#12345678",
                                                  "setup_url": "http://192.0.2.10:8842/",
                                                  "camera_url": "https://192.0.2.10:8843/"})
    assert connection["marker_url"] == "http://192.0.2.10:8842/marker"
    decoded = cv2.QRCodeDetector().detectAndDecode(pixels(connection["marker_qr"]))[0]
    assert decoded == connection["marker_url"]
    # A camera plugged into this computer: no LAN address, so no page for a tablet to open.
    local = robot_view.describe_screen_page({"pair": "12345678", "local_url": "http://127.0.0.1:8874/camera#12345678"})
    assert "marker_url" not in local and "marker_qr" not in local


def test_the_other_frame_modes_are_untouched(station):
    assert station.call("/frame-mode", {"mode": "camera", "pipeline": "fast"}) == {"mode": "camera", "pipeline": "fast"}
    pin = station.camera()
    session = station.start(pin)
    station.upload(pin, session, jpeg(frame(TRUTH)))
    state = station.wait_state(lambda s: s["frame_mode"] == "camera" and s.get("fresh"), timeout=20)
    # Hand-held mode is camera-relative as before: no base registration, no camera pose, the marker is not sought.
    assert not state["registered"] and "camera_pose" not in state
    assert state["base_marker"]["params"] == PARAMS and not state["base_marker"]["seen"]
    # Saved for the next start, like the other settings.
    saved = json.loads(station.config.read_text(encoding="utf-8"))
    assert saved["base_marker"] == PARAMS


def test_the_arm_model_follows_the_joints_a_shift_publishes(station, joint_port):
    station.call("/base-marker", PARAMS)  # self-contained: this test must not rely on the ones before it
    assert station.call("/frame-mode", {"mode": "base", "pipeline": "fast"})["mode"] == "base"
    pin = station.camera()
    session = station.start(pin)
    picture = jpeg(frame(TRUTH))
    station.upload(pin, session, picture)
    state = station.wait_state(
        lambda s: (s.get("base_marker") or {}).get("seen") and s.get("sim") and s["arm"]["mode"] == "static", timeout=40)
    standing = state["sim"]  # the arm model in its zero pose
    rest = pixels(standing).astype(int)

    def differs(url):
        return np.abs(pixels(url).astype(int) - rest).mean()

    shift = joint_beacon.Publisher()  # stands in for a shift that reads the real arm
    shift.address = ("127.0.0.1", joint_port)
    try:
        posed = False
        for _ in range(12):  # keep the frames coming until one has been rendered with the published angles
            shift.publish([0.7, -0.8, 1.1, -0.3, 0.6, 0.4], "test shift")
            station.upload(pin, session, picture)
            time.sleep(0.12)
            state = station.call("/state")
            posed = state["arm"]["mode"] == "live" and differs(state["sim"]) > 0.5
            if posed:
                break
        assert posed, "the model never followed the published joint angles"
        assert state["arm"]["source"] == "test shift" and state["registered"] and state["base_marker"]["seen"]
        moving = differs(state["sim"])
        time.sleep(joint_beacon.STALE_S + 0.2)  # the shift stops publishing
        settled = False
        for _ in range(12):  # … and until one has been rendered without them
            station.upload(pin, session, picture)
            time.sleep(0.12)
            state = station.call("/state")
            settled = state["arm"]["mode"] == "static" and differs(state["sim"]) < 0.2 * moving
            if settled:
                break
        assert settled, f"the model did not return to its zero pose: it still differs by {differs(state['sim']):.2f}"
    finally:
        shift.close()


def test_a_new_camera_connection_locks_afresh(station):
    """The lock lasts one camera connection: reconnecting means the phone was placed again."""
    pin = station.camera()
    session = station.start(pin)
    picture = jpeg(frame(TRUTH))
    until = time.monotonic() + 30
    while time.monotonic() < until:
        station.upload(pin, session, picture)
        state = station.call("/state")
        if (state.get("base_marker") or {}).get("locked"):
            break
        time.sleep(0.1)
    assert state["base_marker"]["locked"]
    again = station.start(pin)
    blank = jpeg(np.full((720, 1280), 140, np.uint8))
    until = time.monotonic() + 20
    while time.monotonic() < until:
        station.upload(pin, again, blank)
        state = station.call("/state")
        if state.get("session") == again and state.get("fresh") and state.get("base_marker") is not None:
            break
        time.sleep(0.1)
    assert state.get("session") == again and not state["base_marker"].get("locked")
    assert station.call("/sim-state")["registered"] is False
