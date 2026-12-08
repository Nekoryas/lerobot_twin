"""Print sheet for the three small base markers of the SO-101 (top cap + both wings) and the matching settings.

    python make_base_marker_set.py   ->  base-markers-so101.pdf / .png / .json

Stick each 28 mm card on a piece of thin rigid card first (the wings are a lattice of holes), pattern top edge
towards the arm's front, centred where the sheet's diagram shows. Then send base-markers-so101.json to the
workcell (the base-marker panel, or POST /base-marker). Positions come from the SO-101 model (base frame:
origin under the base plate, +X towards the gripper, +Y to the arm's left, +Z up); +0.5 mm for the card.
"""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from twin_depot.assets import ensure_so101_assets
from twin_depot.base_marker import dictionary

DPI = 300
MM = DPI / 25.4
MARKER_MM, CARD_MM = 22.0, 28.0
SET = {
    "dictionary": "5X5_50",
    "markers": [
        {"id": 1, "side_mm": MARKER_MM, "center_mm": [1.5, 0.0, 70.5], "heading_deg": 0.0},
        {"id": 2, "side_mm": MARKER_MM, "center_mm": [34.5, 35.0, 15.5], "heading_deg": 0.0},
        {"id": 3, "side_mm": MARKER_MM, "center_mm": [34.5, -35.0, 15.5], "heading_deg": 0.0},
    ],
}
WHERE = {1: "顶面（后部凸起的平顶，居中）", 2: "左翼前中段（机械臂左手边）", 3: "右翼前中段（机械臂右手边）"}


def px(mm):
    return int(round(mm * MM))


def font(size_mm):
    for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        try:
            return ImageFont.truetype(name, px(size_mm))
        except OSError:
            pass
    return ImageFont.load_default(size=px(size_mm))


def placement_diagram(width_px=1400, height_px=1000):
    """Top view of the base from the model with the three cards drawn where they go."""
    src = ensure_so101_assets(verbose=False)
    xml = src.read_text(encoding="utf-8").replace('meshdir="assets"', f'meshdir="{(src.parent / "assets").as_posix()}"', 1)
    colours = {1: "1 0.85 0 1", 2: "0.1 0.8 0.3 1", 3: "0.2 0.5 1 1"}
    cards = "".join(
        f'<geom type="box" pos="{m["center_mm"][0] / 1000} {m["center_mm"][1] / 1000} {m["center_mm"][2] / 1000}" '
        f'size="{CARD_MM / 2000} {CARD_MM / 2000} 0.0004" rgba="{colours[m["id"]]}" contype="0" conaffinity="0" group="2"/>'
        for m in SET["markers"])
    xml = xml.replace('<site group="3" name="baseframe"', cards + '<site group="3" name="baseframe"', 1)
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.global_.offwidth, model.vis.global_.offheight = width_px, height_px
    data = mujoco.MjData(model)
    data.qpos[model.joint("shoulder_lift").qposadr[0]] = -1.6   # arm folded up and back, out of the view
    data.qpos[model.joint("elbow_flex").qposadr[0]] = 1.6
    mujoco.mj_forward(model, data)
    base = model.body("base").id
    for g in range(model.ngeom):
        model.geom_matid[g] = -1
        if model.geom_group[g] != 2:
            model.geom_rgba[g] = (0, 0, 0, 0)
        elif model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            model.geom_rgba[g] = (0.82, 0.82, 0.82, 1) if model.geom_bodyid[g] == base else (0.5, 0.5, 0.55, 0.0)
    renderer = mujoco.Renderer(model, height_px, width_px)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.02, 0.0, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.21, 0.0, -89.9
    renderer.update_scene(data, cam)
    img = renderer.render()
    # Straight down at azimuth 0 already shows the arm's front (+X) at the top and its left (+Y) on the left
    # (checked on the coloured cards: ID 1 bottom centre, ID 2 top left, ID 3 top right).
    return Image.fromarray(np.ascontiguousarray(img))


def build():
    page = Image.new("RGB", (px(210), px(297)), "white")
    d = ImageDraw.Draw(page)
    d.text((px(105), px(12)), "SO-101 底座三码（孪生仓）· 打印选「实际大小 / 100%」", fill="black", font=font(5), anchor="mm")
    f_small = font(3.2)
    for i, m in enumerate(SET["markers"]):
        cx, cy = px(40 + 65 * i), px(48)
        half_card, half_marker = px(CARD_MM / 2), px(MARKER_MM / 2)
        d.rectangle([cx - half_card, cy - half_card, cx + half_card, cy + half_card], outline=(170, 170, 170), width=2)
        pattern = cv2.aruco.generateImageMarker(dictionary(SET["dictionary"]), m["id"], 2 * half_marker)
        page.paste(Image.fromarray(pattern).convert("RGB"), (cx - half_marker, cy - half_marker))
        d.text((cx, cy - half_card - px(5)), "↑ 机械臂正前方", fill="black", font=f_small, anchor="mm")
        d.text((cx, cy + half_card + px(5)), f"ID {m['id']} · 黑框 {MARKER_MM:g} mm", fill="black", font=f_small, anchor="mm")
        d.text((cx, cy + half_card + px(10)), WHERE[m["id"]], fill="black", font=f_small, anchor="mm")
    d.text((px(105), px(86)), "沿灰框剪下 28 mm 方卡，先粘在硬卡片上（两翼是镂空格），再贴到底座；图案上边朝机械臂正前方。",
           fill="black", font=f_small, anchor="mm")
    d.text((px(105), px(92)), "两翼的卡片贴在前中段，后段留给固定用的金属卡。", fill="black", font=f_small, anchor="mm")
    diagram = placement_diagram()
    w = px(120)
    diagram = diagram.resize((w, int(w * diagram.height / diagram.width)))
    top = px(100)
    page.paste(diagram, ((page.width - w) // 2, top))
    d.text((px(105), top + diagram.height + px(6)),
           "俯视示意（SO-101 模型）：黄 = ID 1 顶面，绿 = ID 2 左翼，蓝 = ID 3 右翼；上方 = 机械臂正前方", fill="black", font=f_small, anchor="mm")
    sv = 280.0
    d.line([(px(55), px(sv)), (px(155), px(sv))], fill="black", width=px(0.35))
    for k in range(11):
        u = 55 + 10 * k
        d.line([(px(u), px(sv - (3 if k in (0, 5, 10) else 1.5))), (px(u), px(sv))], fill="black", width=px(0.3))
    d.text((px(105), px(sv + 6)), "100 mm 比例尺：打印后量一下，黑框应正好 22 mm", fill="black", font=f_small, anchor="mm")
    return page


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    page = build()
    page.save(out / "base-markers-so101.png", dpi=(DPI, DPI))
    page.save(out / "base-markers-so101.pdf", resolution=DPI)
    (out / "base-markers-so101.json").write_text(json.dumps(SET, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "base-markers-so101.pdf")
