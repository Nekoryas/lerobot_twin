"""Cube memory: hidden by the arm, hidden by a hand, missed by the detector, taken away, gripped and put down."""

import cv2
import numpy as np

from twin_depot.cube_memory import REMOVE_FRAMES, CubeMemory
from twin_depot.cuboid_pnp import HALF
from test_table_plane import K, camera_from_base, render

T_CB = camera_from_base(40)
HOME = [40.0, -30.0, HALF]


def q_for_gap(gap_mm):
    return (gap_mm - 15.8) / 74.0


class FakeArm:
    """Stands in for ArmModel: the gripper pose and the arm's pixels are set by the test."""

    def __init__(self):
        self.grip = np.eye(4)
        self.grip[:3, 3] = [300, 200, 250]   # far from the cube
        self.cover = None

    def set(self, q):
        self.q = q

    def gripper_pose(self):
        return self.grip.copy()

    def mask(self, camera_from_base, k, dist, shape):
        return np.zeros(shape[:2], np.uint8) if self.cover is None else self.cover


def observed(img_pose, index=0, color="blue"):
    cam = img_pose
    track = {"track_id": 1, "color": color, "camera_pose": cam.tolist(), "camera_xyz": cam[:3, 3].tolist(),
             "pixels": [[0, 0]] * 8, "source": "observed", "measurement_index": index,
             "missing_ms": 0, "depth_age_ms": 0}
    return [track], [{"color": color, "table_fit": True}]


def scene(centre=HOME, yaw=20):
    img, pose, px = render(T_CB, centre, yaw)
    return img, pose, px


def step(mem, img, tracks=(), ests=(), q=None, t=0.0):
    return mem.update(list(tracks), list(ests), img, K, None, T_CB, q, t)


def empty_table():
    return np.full((360, 640, 3), 200, np.uint8)


def test_hidden_by_the_arm_is_kept():
    arm = FakeArm()
    mem = CubeMemory(arm)
    img, pose, px = scene()
    step(mem, img, *observed(pose), q=np.zeros(6), t=0.0)
    cover = np.zeros((360, 640), np.uint8)
    cv2.fillConvexPoly(cover, np.int32(cv2.convexHull(np.float32(px)).reshape(-1, 2)) + [0, 0], 1)
    cover = cv2.dilate(cover, np.ones((9, 9), np.uint8))
    arm.cover = cover
    grey = empty_table()                                    # the arm hides it: whatever the pixels show
    for i in range(30):
        out = step(mem, grey, q=np.zeros(6), t=0.1 * (i + 1))
    assert len(out) == 1 and out[0]["source"] == "arm_occluded"
    assert np.allclose(out[0]["camera_xyz"], pose[:3, 3], atol=1e-6)


def test_taken_away_is_forgotten_only_after_the_table_shows():
    mem = CubeMemory(None)
    img, pose, _ = scene()
    step(mem, img, *observed(pose), t=0.0)
    table = empty_table()
    for i in range(REMOVE_FRAMES - 1):
        out = step(mem, table, t=0.1 * (i + 1))
        assert len(out) == 1 and out[0]["source"] == "vanishing"
    out = step(mem, table, t=1.0)
    assert out == []


def test_a_hand_over_it_keeps_it():
    mem = CubeMemory(None)
    img, pose, px = scene()
    step(mem, img, *observed(pose), t=0.0)
    hand = img.copy()
    x, y, w, h = cv2.boundingRect(np.float32(px))
    hand[y - 8:y + h + 8, x - 8:x + w + 8] = (120, 160, 210)  # skin, not table, not cube
    for i in range(40):
        out = step(mem, hand, t=0.1 * (i + 1))
    assert len(out) == 1 and out[0]["source"] == "occluded"


def test_a_missed_detection_is_refound_on_the_plane():
    mem = CubeMemory(None)
    img, pose, _ = scene()
    step(mem, img, *observed(pose), t=0.0)
    out = step(mem, img, t=0.1)                               # cube in view, detector silent
    assert len(out) == 1 and out[0]["source"] == "refound"
    assert np.linalg.norm(np.array(out[0]["camera_xyz"]) - pose[:3, 3]) < 2.0


def test_gripped_cube_rides_with_the_gripper_and_is_put_down():
    arm = FakeArm()
    mem = CubeMemory(arm)
    img, pose, px = scene()
    base_cube = np.linalg.inv(T_CB) @ pose
    step(mem, img, *observed(pose), q=np.r_[np.zeros(5), q_for_gap(50)], t=0.0)
    # Fingers around the cube (gripperframe at its centre), jaws close and stall at the cube's width.
    arm.grip = np.eye(4)
    arm.grip[:3, 3] = base_cube[:3, 3] + [3, 0, 2]
    cover = np.zeros((360, 640), np.uint8)
    cv2.fillConvexPoly(cover, np.int32(cv2.convexHull(np.float32(px)).reshape(-1, 2)), 1)
    arm.cover = cv2.dilate(cover, np.ones((9, 9), np.uint8))
    t = 0.1
    for gap in (46, 40, 34, 30, 29.5, 29.4, 29.4, 29.4):
        out = step(mem, empty_table(), q=np.r_[np.zeros(5), q_for_gap(gap)], t=t)
        t += 0.1
    assert out[0]["source"] == "grasped"
    # Lift and carry 120 mm along +y: the cube follows by kinematics.
    arm.grip[:3, 3] += [0, 120, 80]
    out = step(mem, empty_table(), q=np.r_[np.zeros(5), q_for_gap(29.4)], t=t)
    carried = np.linalg.inv(T_CB) @ np.array(out[0]["camera_pose"])
    assert np.allclose(carried[:3, 3], base_cube[:3, 3] + [0, 120, 80], atol=1e-6)
    # Lower and open the jaws: back on the table under the gripper.
    arm.grip[:3, 3] -= [0, 0, 80]
    step(mem, empty_table(), q=np.r_[np.zeros(5), q_for_gap(29.4)], t=t + 0.1)
    out = step(mem, empty_table(), q=np.r_[np.zeros(5), q_for_gap(48)], t=t + 0.2)
    put = np.linalg.inv(T_CB) @ np.array(out[0]["camera_pose"])
    assert out[0]["source"] == "remembered"
    assert np.allclose(put[:3, 3], [base_cube[0, 3], base_cube[1, 3] + 120, HALF], atol=1e-6)


def test_no_grip_without_the_jaws_being_stopped():
    arm = FakeArm()
    mem = CubeMemory(arm)
    img, pose, _ = scene()
    base_cube = np.linalg.inv(T_CB) @ pose
    step(mem, img, *observed(pose), q=np.r_[np.zeros(5), q_for_gap(50)], t=0.0)
    arm.grip = np.eye(4)
    arm.grip[:3, 3] = base_cube[:3, 3]
    t = 0.1
    for gap in (46, 38, 30, 22, 14, 6, 3):                     # closes right through: nothing in between
        out = step(mem, img, *observed(pose), q=np.r_[np.zeros(5), q_for_gap(gap)], t=t)
        t += 0.1
    assert out[0]["source"] == "observed"
    assert all(c.attached is None for c in mem.cubes)


def test_pushed_cube_ends_up_as_one_cube_at_its_new_place():
    mem = CubeMemory(None)
    img, pose, _ = scene()
    step(mem, img, *observed(pose), t=0.0)
    moved_img, moved, _ = scene(centre=[40.0, 40.0, HALF])    # 70 mm away
    for i in range(REMOVE_FRAMES + 2):
        out = step(mem, moved_img, *observed(moved), t=0.1 * (i + 1))
    assert len(out) == 1 and np.allclose(out[0]["camera_xyz"], moved[:3, 3])


def test_real_arm_model_projects_and_finds_the_gripper():
    from twin_depot.arm_silhouette import ArmModel, jaw_gap_mm

    arm = ArmModel()
    arm.set(np.zeros(6))
    grip = arm.gripper_pose()
    assert 300 < grip[0, 3] < 450 and abs(grip[1, 3]) < 5          # straight ahead of the base at zero pose
    mask = arm.mask(T_CB, K, None, (360, 640))
    assert mask.sum() > 500                                          # the arm is in the picture
    arm.set(np.r_[0.8, np.zeros(5)])                                 # pan: the gripper swings to the side
    assert np.linalg.norm(arm.gripper_pose()[:3, 3] - grip[:3, 3]) > 100
    assert abs(jaw_gap_mm(0.19) - 29.9) < 0.5


def test_a_missed_stall_is_caught_when_the_cube_leaves_with_the_closed_gripper():
    arm = FakeArm()
    mem = CubeMemory(arm)
    img, pose, px = scene()
    base_cube = np.linalg.inv(T_CB) @ pose
    step(mem, img, *observed(pose), q=np.r_[np.zeros(5), q_for_gap(50)], t=0.0)
    arm.grip = np.eye(4)
    arm.grip[:3, 3] = base_cube[:3, 3] + [10, 0, 20]                # over the cube, jaws jump straight to closed
    step(mem, img, *observed(pose), q=np.r_[np.zeros(5), q_for_gap(30)], t=0.1)
    arm.grip[:3, 3] += [0, 0, 60]                                    # lifted: the table shows where it was
    out = step(mem, empty_table(), q=np.r_[np.zeros(5), q_for_gap(30)], t=0.2)
    assert out[0]["source"] == "grasped" and mem.debug["gripped"] == "blue"
    carried = np.linalg.inv(T_CB) @ np.array(out[0]["camera_pose"])
    assert np.allclose(carried[:3, 3], arm.grip[:3, 3], atol=1e-6)


def test_duplicates_of_one_cube_are_merged():
    mem = CubeMemory(None)
    img, pose, _ = scene()
    step(mem, img, *observed(pose), t=0.0)
    from twin_depot.cube_memory import Remembered
    ghost = np.linalg.inv(T_CB) @ pose
    ghost[:3, 3] += [8, -5, 0]
    mem.cubes.append(Remembered(999999, "blue", ghost, "remembered", 0.0))
    out = step(mem, img, *observed(pose), t=0.1)
    assert len(out) == 1 and len(mem.cubes) == 1 and out[0]["source"] == "observed"
