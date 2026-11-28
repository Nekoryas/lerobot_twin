"""The joint beacon: a live shift's joint angles reach the workcell over loopback and nothing goes back, bad or
stale readings are ignored, and the 3-D scene poses the arm model with the angles."""

import socket
import time

import numpy as np
import pytest
from twin_depot import joint_beacon
from twin_depot.app import Session, parse_args
from twin_depot.robot_view import Scene
from twin_depot.sources import JointSource

ANGLES = [0.3, -0.2, 0.5, 0.1, 0.2, 0.5]


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def link():
    listener = joint_beacon.Listener(free_port())
    publisher = joint_beacon.Publisher()
    publisher.address = listener.socket.getsockname()
    yield listener, publisher
    listener.close()
    publisher.close()


def await_joints(listener, predicate=lambda q: q is not None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        q, _, _ = listener.joints()
        if predicate(q):
            return listener.joints()
        time.sleep(0.02)
    pytest.fail(f"no reading arrived; last was {listener.latest}")


def test_joint_angles_travel_over_loopback_with_their_source(link):
    listener, publisher = link
    assert listener.error is None
    assert listener.joints()[0] is None and listener.joints()[2] == ""  # nothing heard yet
    for _ in range(3):
        publisher.publish(ANGLES, "leader + follower")
    q, age, source = await_joints(listener)
    assert source == "leader + follower" and 0 <= age < 0.2
    assert q.shape == (6,) and np.allclose(q, ANGLES)


def test_stale_readings_stop_counting(link):
    listener, publisher = link
    publisher.publish(ANGLES, "arm")
    await_joints(listener)
    time.sleep(joint_beacon.STALE_S + 0.15)
    q, age, source = listener.joints()
    assert q is None and age > joint_beacon.STALE_S and source == "arm"  # the source is remembered, the pose is not


def test_malformed_datagrams_are_ignored(link):
    listener, publisher = link
    sock = publisher.socket
    for payload in (b"not json", b'{"q": [1, 2, 3]}', b'{"q": "0,1,2"}', b"", b"\xff\xfe\x00", b'{"q": [null, 0, 0, 0, 0, 0]}'):
        sock.sendto(payload, publisher.address)
    time.sleep(0.3)
    assert listener.joints()[0] is None
    publisher.publish(ANGLES, "arm")
    assert np.allclose(await_joints(listener)[0], ANGLES)  # still listening afterwards


def test_a_taken_port_is_reported_and_nothing_is_read(link):
    taken = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    taken.bind(("127.0.0.1", 0))
    try:
        listener = joint_beacon.Listener(taken.getsockname()[1])
        assert listener.error, "a taken port must be reported, not silently ignored"
        assert listener.joints()[0] is None
    finally:
        taken.close()


def test_publishing_without_a_listener_is_not_an_error():
    publisher = joint_beacon.Publisher()
    publisher.address = ("127.0.0.1", free_port())
    publisher.publish(ANGLES, "arm")
    publisher.publish(None, "arm")  # a bad reading is dropped, not raised
    publisher.publish([float("nan")] * 6, "arm")
    publisher.close()


def test_a_publisher_that_starts_before_its_listener_still_gets_through():
    # A shift is usually opened before the vision workcell starts listening. The datagrams sent to the closed
    # port are simply lost; measured here, they do not hold up the ones sent after the listener appears.
    port = free_port()
    publisher = joint_beacon.Publisher()
    publisher.address = ("127.0.0.1", port)
    for _ in range(6):
        publisher.publish(ANGLES, "early shift")
        time.sleep(0.05)
    listener = joint_beacon.Listener(port)
    try:
        for _ in range(30):
            publisher.publish(ANGLES, "early shift")
            time.sleep(0.05)
            if listener.joints()[0] is not None:
                break
        q, _, source = listener.joints()
        assert source == "early shift" and q is not None and np.allclose(q, ANGLES)
    finally:
        listener.close()
        publisher.close()


def test_the_scene_poses_the_arm_model_with_the_joint_angles():
    phone = np.eye(4)
    phone[:3, 3] = [-300.0, 0.0, 300.0]
    scene = Scene(True, "base")
    try:
        gripper = scene.m.site("gripperframe").id
        where = lambda: scene.d.site_xpos[gripper].copy()  # noqa: E731
        scene.draw(phone, [], joints=None)
        zero = where()
        assert np.allclose(scene.d.qpos[scene.qadr], 0.0)
        bent = [0.6, -0.9, 1.2, -0.4, 0.5, 0.3]
        scene.draw(phone, [], joints=bent)
        assert np.allclose(scene.d.qpos[scene.qadr], bent)
        assert np.linalg.norm(where() - zero) > 0.05  # the gripper moved: forward kinematics followed
        scene.draw(phone, [], joints=[9.0] * 6)
        assert np.allclose(scene.d.qpos[scene.qadr], scene.limits[:, 1])  # never beyond what the model allows
        scene.draw(phone, [], joints=None)
        assert np.allclose(where(), zero, atol=1e-9)  # without a reading the model goes back to its zero pose
        assert Scene(False, "camera").qadr == []  # no arm model in the hand-held view
    finally:
        scene.renderer.close()


def test_a_live_shift_publishes_the_joint_angles_it_drives_the_twin_with():
    port = free_port()
    listener = joint_beacon.Listener(port)
    args = parse_args(["--headless", "--source", "leader", "--duration", "5"])
    args.argv = []
    sess = Session(args)
    try:
        arm = JointSource()
        arm.name = "test arm"
        sess.source = arm  # stands in for the leader arm: no hardware is touched
        sess.joint_beacon.address = ("127.0.0.1", port)
        for _ in range(150):  # the shift leaves the lobby on the first reading and follows the arm from then on
            arm._publish(np.array(ANGLES))
            sess.frame()
        assert sess.game.phase != "lobby"
        q, _, source = await_joints(listener)
        assert source == "test arm" and np.allclose(q, ANGLES, atol=1e-4)
        assert np.allclose(sess.game.q_target, ANGLES, atol=1e-6)  # what the twin itself is driven with
    finally:
        sess.stop()
        listener.close()
