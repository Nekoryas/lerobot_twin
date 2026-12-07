"""Print-ready A4 template: the base ArUco marker at a known offset from one edge of the SO-101 base plate.

Cut along the alignment line, butt the cut edge against that edge of the base plate (the two ticks on the
plate's corners) and tape the sheet flat on the table: the marker then sits exactly at the printed offset,
so nothing has to be measured. The matching panel numbers are printed on the sheet and written to
base-marker-template.json.

    python make_base_marker_template.py              # marker behind the base (the panel's defaults)
    python make_base_marker_template.py --side left  # beside the base, on the arm's left (+Y): arm clamped at a table edge
    python make_base_marker_template.py --side right # beside the base, on the arm's right (-Y)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from twin_depot.base_marker import BASE_PLATE_MM, DEFAULTS, dictionary

DPI = 300
A4_MM = (210.0, 297.0)
MM = DPI / 25.4
GAP_MM = 15.0  # paper between the plate edge and the marker's black border


def px(mm):
    return int(round(mm * MM))


def font(size_mm):
    for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        try:
            return ImageFont.truetype(name, px(size_mm))
        except OSError:
            pass
    return ImageFont.load_default(size=px(size_mm))


def marker_params(side_name, side_mm=DEFAULTS["side_mm"]):
    x0, x1 = float(BASE_PLATE_MM[:, 0].min()), float(BASE_PLATE_MM[:, 0].max())
    half_w = float(BASE_PLATE_MM[:, 1].max())
    if side_name == "back":
        centre = list(DEFAULTS["center_mm"])                   # the panel default: 80 mm behind the origin
        edge = ((x0, -half_w), (x0, half_w))
    else:
        sign = 1 if side_name == "left" else -1
        centre = [round((x0 + x1) / 2, 1), sign * (half_w + GAP_MM + side_mm / 2), 0.0]
        edge = ((x0, sign * half_w), (x1, sign * half_w))
    params = dict(DEFAULTS, side_mm=side_mm, center_mm=centre, heading_deg=0.0)
    return params, edge


def build(side_name):
    params, ((ax, ay), (bx, by)) = marker_params(side_name)
    side, (cx, cy, _) = params["side_mm"], params["center_mm"]
    # Page: up = base +X (towards the arm's front), right = base -Y. Side templates shift the marker away from
    # the cut so that the kept part of the sheet carries all the text.
    mu0 = {"back": 105.0, "left": 75.0, "right": 135.0}[side_name]

    def to_page(x, y):
        return mu0 - (y - cy), 205.0 - (x - cx)

    page = Image.new("RGB", (px(A4_MM[0]), px(A4_MM[1])), "white")
    d = ImageDraw.Draw(page)
    m = cv2.aruco.generateImageMarker(dictionary(params["dictionary"]), params["id"], px(side))
    mu, mv = to_page(cx, cy)
    page.paste(Image.fromarray(m).convert("RGB"), (px(mu - side / 2), px(mv - side / 2)))

    pa, pb = np.array(to_page(ax, ay)), np.array(to_page(bx, by))
    direction = (pb - pa) / np.linalg.norm(pb - pa)
    normal = np.array([-direction[1], direction[0]])
    far = pa - direction * 400, pb + direction * 400                  # the cut line runs across the sheet
    d.line([(px(far[0][0]), px(far[0][1])), (px(far[1][0]), px(far[1][1]))], fill="black", width=px(0.35))
    for p in (pa, pb):                                                # ticks on the plate's corners
        q0, q1 = p - normal * 6, p + normal * 6
        d.line([(px(q0[0]), px(q0[1])), (px(q1[0]), px(q1[1]))], fill="black", width=px(0.5))
    corners = [np.array(to_page(x, y)) for x, y, _ in BASE_PLATE_MM]  # dashed plate outline (cut away)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        n = max(2, int(np.linalg.norm(b - a) // 4))
        for i in range(0, n, 2):
            p, q = a + (b - a) * i / n, a + (b - a) * min(1, (i + 1) / n)
            d.line([(px(p[0]), px(p[1])), (px(q[0]), px(q[1]))], fill=(150, 150, 150), width=px(0.3))

    f_big, f_small = font(5), font(3.2)
    plate_c = np.mean(corners, 0)
    d.text((px(plate_c[0]), px(plate_c[1])), "机械臂底板\n（剪掉）", fill=(120, 120, 120), font=f_big,
           anchor="mm", align="center")
    # centre of the kept part of the sheet, horizontally
    if side_name == "back":
        tu = 105.0
    else:
        line_u = float(pa[0])
        tu = line_u / 2 if side_name == "left" else (line_u + A4_MM[0]) / 2
    where = {"back": "底板后边缘", "left": "底板左侧边缘", "right": "底板右侧边缘"}[side_name]
    lines = [
        (12, "SO-101 底座码对齐模板 ↑ 机械臂正前方", f_big),
        (22, "沿粗线剪开，剪边顶住" + where, f_small),
        (28, "两个刻度对准底板两个角，纸平贴桌面", f_small),
        (mv + side / 2 + 8, f"ArUco {params['dictionary']} · ID {params['id']} · 黑框 {side:g} mm", f_small),
        (mv + side / 2 + 14, f"面板：X {cx:g}  Y {cy:g}  Z 0  朝向 0°", f_small),
    ]
    for v, text, f in lines:
        d.text((px(tu), px(v)), text, fill="black", font=f, anchor="mm")
    sv = 270.0
    d.line([(px(tu - 50), px(sv)), (px(tu + 50), px(sv))], fill="black", width=px(0.35))
    for i in range(11):
        u = tu - 50 + 10 * i
        d.line([(px(u), px(sv - (3 if i in (0, 5, 10) else 1.5))), (px(u), px(sv))], fill="black", width=px(0.3))
    d.text((px(tu), px(sv + 6)), "100 mm 比例尺（打印选「实际大小」）", fill="black", font=f_small, anchor="mm")
    return page, params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("back", "left", "right"), default="back")
    a = ap.parse_args()
    out = Path(__file__).resolve().parent
    stem = "base-marker-template" + ("" if a.side == "back" else f"-{a.side}")
    page, params = build(a.side)
    page.save(out / f"{stem}.png", dpi=(DPI, DPI))
    page.save(out / f"{stem}.pdf", resolution=DPI)
    (out / f"{stem}.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / f"{stem}.pdf", params)
