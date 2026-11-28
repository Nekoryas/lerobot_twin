"""Double-click entry point of the vision workcell (``start-vision-gpu.bat`` runs this).

Starts the workcell on the GPU, like the README command ``twin.bat workcell --device cuda``. If a workcell is
already running, nothing is started a second time: several of them would all bind the same ports on Windows, and
the console and the phone would then reach different stations (the page would not connect, pairing would be
refused). The page of the station that runs is opened instead.
"""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from twin_depot import workcell_link  # noqa: E402


def running():
    """The page of the workcell that is running, or None. Two attempts: a busy station may answer slowly."""
    for attempt in range(2):
        try:
            origin, token = workcell_link.endpoint()
            request = Request(origin + "/state", headers={"X-Pair": token, "X-Scene-Image": "skip"})
            with urlopen(request, timeout=3) as response:
                if response.status == 200:
                    from twin_depot.webui import console_url

                    console = console_url()
                    return f"{console}#vision" if console else f"{origin}/#{token}"
        except (OSError, ValueError):
            pass
        if not attempt:
            import time

            time.sleep(1)
    return None


def main():
    args = sys.argv[1:]
    # Another set of ports was asked for: that is a different station, not the one on record.
    page = None if {"--port", "--camera-port"} & set(args) else running()
    if page:
        print("视觉工位已经在运行，不再重复启动。")
        print("重复启动的几个工位会抢同一组端口，结果页面对不上、手机也配不了对。")
        if not os.environ.get("TWIN_NO_BROWSER"):
            webbrowser.open(page)
            print("已经打开它的页面。")
        print('要重新启动：先关掉标题是 "Vision (GPU)" 的那个窗口，再双击一次。')
        try:
            if sys.stdin is not None and sys.stdin.isatty():
                input("按回车关闭这个窗口……")
        except (EOFError, KeyboardInterrupt):  # stdin closed or Ctrl+C: the message has been read
            pass
        return 0
    print("正在启动视觉工位（显卡）。加载模型大约要 10 秒，请不要重复双击。", flush=True)
    try:
        # The batch file picks the interpreter that "twin setup" recorded; twin.py then picks the vision environment.
        return subprocess.call(["cmd", "/c", str(ROOT / "twin.bat"), "workcell", "--device", "cuda", *args])
    except KeyboardInterrupt:  # Ctrl+C reaches the station as well; this is how the window is meant to be closed
        return 0


if __name__ == "__main__":
    sys.exit(main())
