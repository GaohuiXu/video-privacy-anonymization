"""把关键点画成 OpenPose 风格骨架——ControlNet、VACE 的姿态条件就是这种画法。

身体（E1 各方法）：COCO 17 点，顺序：鼻、左眼、右眼、左耳、右耳、左肩、右肩、左肘、右肘、左腕、右腕、
左髋、右髋、左膝、右膝、左踝、右踝。
OpenPose 18 点比 COCO 多一个"脖子"（两肩中点），左右顺序也不同，所以先换算再画。
颜色、连线、半透明叠加都照 controlnet_aux 的 draw_bodypose。
线宽：E1 用的是 controlnet_aux 的默认值 4 像素。xinsir 的 openpose 模型卡写明训练时按图的分辨率加粗
（长边 1000–2000 像素时乘 3），所以在 1024 的画布上 E1 的线比训练时细；gen_e1.py 的 --stick-scale 可按模型卡加粗。

全身（补充实验 (a)）：在身体之外加画脚和手（COCO-WholeBody 的关键点），不画脸。
  脚：每人 6 点——左大脚趾、左小脚趾、左脚跟、右大脚趾、右小脚趾、右脚跟。DWPose 不画脚，这里照 OpenPose
      BODY_25 的画法：踝→大脚趾→小脚趾、踝→脚跟，左脚蓝、右脚青，线型与身体相同。
  手：每只 21 点——0 手腕，1–4 拇指，5–8 食指，9–12 中指，13–16 无名指，17–20 小指（每根手指由根到尖）。
      照 controlnet_aux 里 DWPose 的 draw_handpose：20 条连线按色环依次取色、线宽 2，关节画蓝色实心圆、半径 4。

VACE 的口径（E2）：draw_dwpose_body，照 VACE 预处理（vace/annotators/pose.py 与 dwpose/util.py）：
  四肢按全色画（后画的盖住先画的）→ 整张图乘 0.6 → 再画关节圆点（半径 4，全色），线宽、半径都是 4 像素，
  画在"短边放大到 1024"的画布上（由调用方负责，见 gen_e2.py）。VACE 画完后把颜色通道倒了一次再输出，
  所以它的骨架图红蓝互换：第一根肢体（脖子→右肩）是蓝色，不是 OpenPose 惯例的红色（flip_rb=True 照此画）。
"""
import colorsys
import math

import cv2
import numpy as np

# OpenPose 第 j 个点 ← COCO 第几个点（1 号"脖子"没有对应点，单独算）
COCO_OF_OPENPOSE = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]

# OpenPose 的 17 条连线（按 18 点下标）
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]

# 18 种颜色（RGB）：第 i 条连线、第 i 个点用第 i 种
COLORS_RGB = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
              (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
              (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]

# 脚：3 条连线（每只脚的下标：0 踝，1 大脚趾，2 小脚趾，3 脚跟）
FOOT_LIMBS = [(0, 1), (1, 2), (0, 3)]
FOOT_COLORS_RGB = [(0, 0, 255), (0, 255, 255)]   # 左脚、右脚
COCO_ANKLES = [15, 16]                           # COCO 的左踝、右踝

# 手：20 条连线（按 21 点下标）
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def coco_to_openpose(kpts):
    """kpts：COCO 的 51 个数（x, y, v × 17）。返回 18×2 坐标和 18 个"可用"标记。

    v > 0 就算可用：v=1 是标了但被遮挡，v=2 是标了且可见，两种都画。
    """
    k = np.asarray(kpts, dtype=np.float32).reshape(17, 3)
    xy = np.zeros((18, 2), np.float32)
    ok = np.zeros(18, bool)
    for j, c in enumerate(COCO_OF_OPENPOSE):
        if c is not None and k[c, 2] > 0:
            xy[j], ok[j] = k[c, :2], True
    if k[5, 2] > 0 and k[6, 2] > 0:  # 脖子 = 两肩中点
        xy[1], ok[1] = (k[5, :2] + k[6, :2]) / 2, True
    return xy, ok


def stick_polygon(p0, p1, stickwidth):
    """两点之间的细长椭圆（多边形顶点），长轴 = 两点距离，短半轴 = stickwidth。"""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return cv2.ellipse2Poly((int((x0 + x1) / 2), int((y0 + y1) / 2)),
                            (int(length / 2), stickwidth), int(angle), 0, 360, 1)


def draw_stick(canvas_bgr, p0, p1, color_rgb, stickwidth):
    """两点之间画一根细长椭圆，按 0.6 : 0.4 和底图混合（身体和脚都用这种线型）。"""
    poly = stick_polygon(p0, p1, stickwidth)
    overlay = canvas_bgr.copy()
    cv2.fillConvexPoly(overlay, poly, color_rgb[::-1])
    cv2.addWeighted(canvas_bgr, 0.4, overlay, 0.6, 0, dst=canvas_bgr)


def draw_openpose(canvas_bgr, people_kpts, stickwidth=4):
    """在 canvas（BGR 图，原地修改）上画一组人的身体骨架。people_kpts：每人一个 COCO 51 数列表。

    连线画成细长椭圆，关节画实心圆，圆的半径等于线宽。
    """
    for kpts in people_kpts:
        xy, ok = coco_to_openpose(kpts)
        for i, (a, b) in enumerate(LIMBS):
            if ok[a] and ok[b]:
                draw_stick(canvas_bgr, xy[a], xy[b], COLORS_RGB[i], stickwidth)
        for j in range(18):
            if ok[j]:
                cv2.circle(canvas_bgr, (int(xy[j, 0]), int(xy[j, 1])), stickwidth, COLORS_RGB[j][::-1], -1)
    return canvas_bgr


def draw_dwpose_body(canvas_bgr, people_kpts, flip_rb=False, stickwidth=4):
    """VACE 预处理的身体骨架画法（见文件开头）。canvas 必须是黑底：中间"整张图乘 0.6"会把底图一起压暗。

    flip_rb=True：照 VACE 输出前倒一次颜色通道的做法画，结果红蓝互换。原地修改并返回 canvas。
    """
    def bgr(color_rgb):   # 最后按 RGB 看时要呈现的颜色：正常 = color_rgb；互换 = color_rgb 倒序
        return tuple(color_rgb) if flip_rb else tuple(color_rgb[::-1])

    people = [coco_to_openpose(k) for k in people_kpts]
    for i, (a, b) in enumerate(LIMBS):
        for xy, ok in people:
            if ok[a] and ok[b]:
                cv2.fillConvexPoly(canvas_bgr, stick_polygon(xy[a], xy[b], stickwidth), bgr(COLORS_RGB[i]))
    canvas_bgr[:] = (canvas_bgr * 0.6).astype(np.uint8)
    for j in range(18):
        for xy, ok in people:
            if ok[j]:
                cv2.circle(canvas_bgr, (int(xy[j, 0]), int(xy[j, 1])), stickwidth, bgr(COLORS_RGB[j]), -1)
    return canvas_bgr


def draw_feet(canvas_bgr, people_kpts, people_feet, stickwidth=4):
    """画脚（原地修改）。people_feet 与 people_kpts 一一对应：每人 6×3 的脚点（x, y, v），没标脚的人给 None。

    要在画身体之前调用：脚的连线从踝出发，先画脚，身体的踝关节圆点就不会被盖住。
    """
    for kpts, feet in zip(people_kpts, people_feet):
        if feet is None:
            continue
        k = np.asarray(kpts, dtype=np.float32).reshape(17, 3)
        for side in range(2):                    # 0 左脚，1 右脚
            pts = np.vstack([k[COCO_ANKLES[side]], feet[3 * side: 3 * side + 3]]).astype(np.float32)
            color = FOOT_COLORS_RGB[side]
            for a, b in FOOT_LIMBS:
                if pts[a, 2] > 0 and pts[b, 2] > 0:
                    draw_stick(canvas_bgr, pts[a, :2], pts[b, :2], color, stickwidth)
            for x, y, v in pts[1:]:
                if v > 0:
                    cv2.circle(canvas_bgr, (int(x), int(y)), stickwidth, color[::-1], -1)
    return canvas_bgr


def draw_hands(canvas_bgr, hands, thickness=2, radius=4):
    """画手（原地修改）。hands：若干只手，每只 21×3（x, y, v），v > 0 的点才画。"""
    for hand in hands:
        for i, (a, b) in enumerate(HAND_EDGES):
            if hand[a, 2] > 0 and hand[b, 2] > 0:
                rgb = colorsys.hsv_to_rgb(i / len(HAND_EDGES), 1.0, 1.0)
                cv2.line(canvas_bgr, (int(hand[a, 0]), int(hand[a, 1])), (int(hand[b, 0]), int(hand[b, 1])),
                         tuple(255 * c for c in rgb[::-1]), thickness)
        for x, y, v in hand:
            if v > 0:
                cv2.circle(canvas_bgr, (int(x), int(y)), radius, (255, 0, 0), -1)   # BGR 的纯蓝
    return canvas_bgr
