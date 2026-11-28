"""One-way local link for the measured joint angles of the real arm.

The shift that reads the hardware (``play.py`` with a live source) publishes the twin's joint angles; the vision
workcell listens and poses its arm model with them. UDP datagrams of JSON on 127.0.0.1 only. Nobody ever sends
anything back, so nothing here can reach the hardware.
"""

from __future__ import annotations

import json
import math
import os
import socket
import threading
import time

import numpy as np

PORT = int(os.environ.get("TWIN_JOINT_BEACON_PORT") or 5567)  # set the variable if that port is taken
STALE_S = 0.5  # without a fresh reading for this long the model stops claiming to follow the arm
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")  # model joint names


def usable(q) -> bool:
    """Six finite numbers: anything else is not a joint reading."""
    return (isinstance(q, list) and len(q) == len(JOINTS)
            and all(type(v) in (int, float) and math.isfinite(v) for v in q))


class Publisher:
    """Best effort: a missing listener, or a port somebody else holds, is not the game's problem."""

    def __init__(self, port: int = PORT):
        self.address = ("127.0.0.1", port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, q, source: str) -> None:
        try:
            values = [float(v) for v in q]
            if not usable(values):
                return
            message = json.dumps({"q": [round(v, 5) for v in values], "source": source, "t": time.time()})
            self.socket.sendto(message.encode(), self.address)
        except (OSError, TypeError, ValueError):
            pass

    def close(self) -> None:
        self.socket.close()


class Listener:
    def __init__(self, port: int = PORT):
        self.latest = (None, 0.0, "")  # joint angles (rad), when the last datagram arrived, the source's name
        self.error: str | None = None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(("127.0.0.1", port))
        except OSError as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.socket.close()
            self.socket = None  # type: ignore[assignment]
            return
        self.socket.settimeout(0.5)
        threading.Thread(target=self._read, daemon=True, name="joint-beacon").start()

    def _read(self) -> None:
        while self.socket is not None:
            try:
                data, _ = self.socket.recvfrom(4096)
            except OSError:
                continue  # timeouts, and the reset Windows reports when the first datagram found no listener
            try:
                message = json.loads(data.decode("utf-8"))
                q = message["q"]
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if usable(q):
                self.latest = (np.asarray(q, dtype=float), time.monotonic(), str(message.get("source", "")))

    def joints(self):
        """(joint angles in rad or None when stale, age of the last reading in s, source name)."""
        q, when, source = self.latest
        age = time.monotonic() - when
        return (q if q is not None and age < STALE_S else None), age, source

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None
