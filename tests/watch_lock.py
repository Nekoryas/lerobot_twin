"""Poll a running workcell: wait for base-marker mode with live frames, then log the marker lock and every cube's
position for a while (JSON lines), for checking the lock and the resulting jitter.

    python tests/watch_lock.py data/vision/lock-test.jsonl --seconds 60 --wait 900
"""
import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def state():
    port, token = json.loads((ROOT / "data/vision/active-workcell.json").read_text())
    with urlopen(Request(f"http://127.0.0.1:{port}/state", headers={"X-Pair": token}), timeout=2) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--wait", type=float, default=900)
    a = ap.parse_args()
    deadline = time.monotonic() + a.wait
    while True:
        try:
            s = state()
            if s.get("fresh") and s.get("frame_mode") == "base":
                break
        except OSError:
            pass
        if time.monotonic() > deadline:
            print("gave up waiting for base mode with live frames")
            return
        time.sleep(0.5)
    print("base mode live: recording", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    end, last_seq, locked_at = time.monotonic() + a.seconds, None, None
    with a.out.open("w", encoding="utf-8") as f:
        while time.monotonic() < end:
            try:
                s = state()
            except OSError:
                time.sleep(0.2)
                continue
            if s.get("seq") == last_seq:
                time.sleep(0.03)
                continue
            last_seq = s.get("seq")
            m = s.get("base_marker") or {}
            if m.get("locked") and locked_at is None:
                locked_at = time.monotonic()
                print("marker locked", flush=True)
            f.write(json.dumps({
                "t": time.monotonic(), "seq": s.get("seq"), "status": s.get("status"), "stage": s.get("stage"),
                "seen": m.get("seen"), "locked": m.get("locked"), "progress": m.get("lock_progress"),
                "error_px": m.get("error_px"), "camera_from_base": m.get("camera_from_base"),
                "cubes": [{"color": c["color"], "xyz": c["camera_xyz"], "fit": c.get("table_fit"),
                           "iou": c.get("table_iou")} for c in s.get("completions") or []],
                "tracks": [{"color": p["color"], "xyz": p["camera_xyz"], "source": p["source"]}
                           for p in s.get("pose_tracks") or []],
                "rows": s.get("rows"),
                "memory": s.get("memory"),
            }, ensure_ascii=False) + "\n")
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
