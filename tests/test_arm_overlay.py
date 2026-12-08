"""The workcell's arm model: skeleton points for the camera overlay."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin_depot.robot_view import Scene  # noqa: E402


def _points():
    scene = Scene(True, "base")
    try:
        scene.draw(np.eye(4), [], joints=np.zeros(6))
        return scene.arm_points()
    finally:
        scene.renderer.close()


def test_skeleton_ends_at_the_grasp_point_in_front_of_the_base():
    points = _points()
    assert points.shape == (7, 3)
    assert np.allclose(points[0], 0)
    assert points[-1][0] > 350  # zero pose: the arm reaches forward (+X)


def test_no_arm_model_no_skeleton():
    scene = Scene(False, "camera")
    try:
        assert scene.arm_points() is None
    finally:
        scene.renderer.close()


def _track_at(camera_from_base, base_xyz):
    pose = np.eye(4)
    pose[:3, 3] = base_xyz
    return {"camera_pose": (camera_from_base @ pose).tolist(), "source": "observed"}


def test_a_cube_seen_where_the_gripper_holds_it_is_drawn_between_the_jaws():
    from twin_depot.robot_view import grip_frame, hold_in_gripper

    camera_from_base = np.eye(4)
    camera_from_base[:3, 3] = [-200, 80, 600]
    q = np.radians([0, 10, 40, -60, 30, 11])  # gripper closed on a cube
    hold = [27.0, 9.0, 16.0]
    centre, rot = grip_frame(q)
    held = _track_at(camera_from_base, centre + rot @ hold + [5, -5, 5])
    far = _track_at(camera_from_base, centre + [200, 0, 0])
    hold_in_gripper([held, far], camera_from_base, q, hold)
    assert held["held_in_gripper"]
    base = np.linalg.inv(camera_from_base) @ np.array(held["camera_pose"])
    assert np.linalg.norm(base[:3, 3] - centre) < 10
    assert "held_in_gripper" not in far


def test_an_open_gripper_or_no_calibration_moves_nothing():
    from twin_depot.robot_view import grip_frame, hold_in_gripper

    camera_from_base = np.eye(4)
    hold = [27.0, 9.0, 16.0]
    for q, h in ((np.radians([0, 10, 40, -60, 30, 60]), hold), (np.radians([0, 10, 40, -60, 30, 11]), None)):
        centre, rot = grip_frame(q)
        track = _track_at(camera_from_base, centre + rot @ np.array(hold))
        before = track["camera_pose"]
        hold_in_gripper([track], camera_from_base, q, h)
        assert track["camera_pose"] == before


def test_a_held_cube_rides_with_the_closed_gripper_out_of_view_until_it_opens():
    from twin_depot.robot_view import CARRY_MIN_SIGHTINGS, CarriedCube, grip_frame, hold_in_gripper

    camera_from_base = np.eye(4)
    camera_from_base[:3, 3] = [-200, 80, 600]
    k = np.array([[544.0, 0, 320], [0, 544.0, 180], [0, 0, 1]])
    hold = [27.0, 9.0, 16.0]
    carried = CarriedCube()
    carried.grasping(np.radians([0, 10, 40, -60, 30, 40]))  # opened over the cube, then closed on it
    q = np.radians([0, 10, 40, -60, 30, 11])
    centre, rot = grip_frame(q)
    seen = dict(_track_at(camera_from_base, centre + rot @ hold), color="red", track_id=7)
    for _ in range(CARRY_MIN_SIGHTINGS):
        tracks = [dict(seen)]
        hold_in_gripper(tracks, camera_from_base, q, hold)
        carried.update(tracks, camera_from_base, q, k, None)
        assert len(tracks) == 1 and tracks[0]["source"] == "observed"  # seen in the jaws: nothing added
    seen = tracks[0]
    other = dict(_track_at(camera_from_base, centre + [150, 0, 0]), color="red", track_id=8)
    other_pose = other["camera_pose"]

    moved = np.radians([40, 30, 20, -40, 30, 11])  # carried on, out of the camera's view
    tracks = [dict(seen, source="held", held_in_gripper=False), other]  # the fading last sighting, left behind
    carried.update(tracks, camera_from_base, moved, k, None)
    assert tracks[0] is other and other["camera_pose"] == other_pose
    track = tracks[1]
    assert track["source"] == "gripper" and track["track_id"] == 7
    base = np.linalg.inv(camera_from_base) @ np.array(track["camera_pose"])
    assert np.linalg.norm(base[:3, 3] - grip_frame(moved)[0]) < 1  # still in the jaws

    near = dict(_track_at(camera_from_base, grip_frame(moved)[0] + [0, 30, 50]), color="red", track_id=7)  # a loose glimpse
    tracks = [near]
    carried.update(tracks, camera_from_base, moved, k, None)
    assert near["held_in_gripper"]  # drawn in the jaws, and the cube is still carried
    base = np.linalg.inv(camera_from_base) @ np.array(near["camera_pose"])
    assert np.linalg.norm(base[:3, 3] - grip_frame(moved)[0]) < 1
    tracks = []
    carried.update(tracks, camera_from_base, moved, k, None)
    assert tracks[0]["source"] == "gripper"
    put_down = dict(_track_at(camera_from_base, grip_frame(moved)[0] + [150, 0, 0]), color="red", track_id=7)
    carried.update([put_down], camera_from_base, moved, k, None)  # seen well away from the jaws: let go
    tracks = []
    carried.update(tracks, camera_from_base, moved, k, None)
    assert tracks == []

    opened = np.radians([40, 30, 20, -40, 30, 60])
    tracks = []
    carried.update(tracks, camera_from_base, opened, k, None)
    assert tracks == []
    carried.update(tracks, camera_from_base, moved, k, None)  # closed again, empty-handed
    assert tracks == []


def test_jaws_closed_all_the_way_hold_nothing():
    """Seen live: the jaws shut to 0 deg over a cube they missed, which the gripper then hid from the camera."""
    from twin_depot.robot_view import CarriedCube, grip_frame, hold_in_gripper

    camera_from_base = np.eye(4)
    camera_from_base[:3, 3] = [-200, 80, 600]
    hold = [27.0, 9.0, 16.0]
    q = np.radians([0, 10, 40, -60, 30, 0])
    centre, rot = grip_frame(q)
    track = dict(_track_at(camera_from_base, centre + rot @ hold), color="red", track_id=3)
    tracks = [track]
    hold_in_gripper(tracks, camera_from_base, q, hold)
    assert "held_in_gripper" not in track
    carried = CarriedCube()
    carried.update(tracks, camera_from_base, q, np.eye(3), None)
    tracks = []
    carried.update(tracks, camera_from_base, q, np.eye(3), None)
    assert tracks == []


def test_a_one_frame_glimpse_by_the_parked_gripper_is_not_carried_off():
    """Seen live: the parked gripper reads about 15 deg ("closed"); a false yellow detection next to it for one
    frame then rode along with the arm for half a minute."""
    from twin_depot.robot_view import CarriedCube, grip_frame, hold_in_gripper

    camera_from_base = np.eye(4)
    camera_from_base[:3, 3] = [-200, 80, 600]
    hold = [27.0, 9.0, 16.0]
    q = np.radians([0, -100, 88, -60, 98, 15])
    centre, rot = grip_frame(q)
    tracks = [dict(_track_at(camera_from_base, centre + rot @ hold), color="yellow", track_id=5)]
    hold_in_gripper(tracks, camera_from_base, q, hold)
    carried = CarriedCube()
    carried.update(tracks, camera_from_base, q, np.eye(3), None)
    tracks = []
    carried.update(tracks, camera_from_base, np.radians([30, 0, 40, -60, 98, 15]), np.eye(3), None)
    assert tracks == []


def test_a_gripper_parked_shut_holds_nothing_until_it_opens_and_closes():
    """Seen live: the parked gripper reads 15 deg, inside the range of a held cube (8-10 deg)."""
    from twin_depot.robot_view import CarriedCube

    carried = CarriedCube()
    parked = np.radians([0, -100, 88, -60, 98, 15])
    assert not carried.grasping(parked)
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 9]))
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 30]))  # opened
    assert carried.grasping(np.radians([0, -100, 88, -60, 98, 9]))  # closed on a cube
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 1]))  # shut empty
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 9]))
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 30]))
    assert carried.grasping(np.radians([0, -100, 88, -60, 98, 9]))
    assert carried.grasping(np.radians([0, -100, 88, -60, 98, 10]))  # a held cube: the angle barely moves
    assert not carried.grasping(np.radians([0, -100, 88, -60, 98, 19]))  # opened a little, short of 20: let go
    assert carried.grasping(np.radians([0, -100, 88, -60, 98, 9]))  # closed on it again
