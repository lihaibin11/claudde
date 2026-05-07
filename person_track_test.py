#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 人体追踪测试版 V2 — 加强移动跟踪
#####################################################
import sensor, image, time, lcd
from maix import KPU
import gc

lcd.init()
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1000)
clock = time.clock()

od_img = image.Image(size=(320, 256))
anchor = (1.3221, 1.73145, 3.19275, 4.00944, 5.05587, 8.09892, 9.47112, 4.84053, 11.2364, 10.0071)

kpu = KPU()
print("ready load model")
kpu.load_kmodel(0x300000, 1536936)
kpu.init_yolo2(anchor, anchor_num=5, img_w=320, img_h=240,
               net_w=320, net_h=256, layer_w=10, layer_h=8,
               threshold=0.4, nms_value=0.2, classes=20)  # 阈值降到 0.4 减少漏检

PERSON_CLASS = 14
CENTER_X = 160
CENTER_Y = 120

# ============ 跟踪状态 ============
track = {
    'cx': 0, 'cy': 0,        # 当前平滑后的人体中心
    'w': 0, 'h': 0,          # 当前平滑后的宽高
    'vx': 0, 'vy': 0,        # 速度 (像素/帧)
    'alive': False,          # 是否正在跟踪
    'lost': 0,               # 连续丢失帧数
}

SMOOTH = 0.7                 # EMA 平滑系数 (越大越跟手，越小越平滑)
MAX_LOST = 15                # 连续丢失多少帧后彻底放弃
PREDICT_WEIGHT = 0.5         # 丢失时预测位置的权重
MAX_SPEED = 30               # 速度上限，防止异常跳变

def clamp(v, lo, hi):
    if v < lo: return lo
    if v > hi: return hi
    return v

while True:
    clock.tick()
    img = sensor.snapshot()

    od_img.draw_image(img, 0, 0)
    od_img.pix_to_ai()
    kpu.run_with_output(od_img)
    dect = kpu.regionlayer_yolo2()
    fps = clock.fps()

    # 筛选出所有人
    persons = []
    for d in dect:
        if d[4] == PERSON_CLASS:
            persons.append(d)

    # ============ 匹配跟踪目标 ============
    best = None
    best_score = 0

    if persons and track['alive']:
        # 预测当前帧人在哪里
        pred_cx = track['cx'] + track['vx']
        pred_cy = track['cy'] + track['vy']

        for d in persons:
            x, y, w, h = d[0], d[1], d[2], d[3]
            dcx = x + w // 2
            dcy = y + h // 2
            # 距离预测位置越近 + 面积越大 = 分数越高
            dist = ((dcx - pred_cx) ** 2 + (dcy - pred_cy) ** 2) ** 0.5
            area = w * h
            score = area / (1 + dist)  # 面积大且距离近的优先
            if score > best_score:
                best_score = score
                best = d

    elif persons:
        # 还没开始跟踪，选面积最大的
        persons.sort(key=lambda d: d[2] * d[3], reverse=True)
        best = persons[0]

    # ============ 更新跟踪状态 ============
    if best is not None:
        x, y, w, h = best[0], best[1], best[2], best[3]
        raw_cx = x + w // 2
        raw_cy = y + h // 2

        if track['alive']:
            # 平滑滤波
            track['cx'] = int(SMOOTH * raw_cx + (1 - SMOOTH) * track['cx'])
            track['cy'] = int(SMOOTH * raw_cy + (1 - SMOOTH) * track['cy'])
            track['w']  = int(SMOOTH * w + (1 - SMOOTH) * track['w'])
            track['h']  = int(SMOOTH * h + (1 - SMOOTH) * track['h'])
            # 更新速度
            track['vx'] = clamp(raw_cx - track['cx'], -MAX_SPEED, MAX_SPEED)
            track['vy'] = clamp(raw_cy - track['cy'], -MAX_SPEED, MAX_SPEED)
        else:
            # 首次捕获
            track['cx'] = raw_cx
            track['cy'] = raw_cy
            track['w'] = w
            track['h'] = h
            track['vx'] = 0
            track['vy'] = 0

        track['alive'] = True
        track['lost'] = 0
    else:
        # 这一帧没检测到人
        if track['alive'] and track['lost'] < MAX_LOST:
            # 用速度预测位置，撑住
            track['cx'] += track['vx']
            track['cy'] += track['vy']
            track['lost'] += 1
            # 速度逐渐衰减
            track['vx'] = int(track['vx'] * 0.9)
            track['vy'] = int(track['vy'] * 0.9)
        else:
            track['alive'] = False

    # ============ 画图 ============
    if track['alive']:
        cx, cy, w, h = track['cx'], track['cy'], track['w'], track['h']
        x, y = cx - w // 2, cy - h // 2

        # 框的颜色：正常=绿，预测撑住中=黄
        if track['lost'] > 0:
            color = (255, 255, 0)   # 黄色 = 预测状态
            status = "PREDICT"
        else:
            color = (0, 255, 0)     # 绿色 = 正常跟踪
            status = "LOCKED"

        img.draw_rectangle(x, y, w, h, color=color, thickness=2)
        img.draw_cross(cx, cy, color=(255, 0, 0), size=12, thickness=2)

        dx = cx - CENTER_X
        dy = cy - CENTER_Y

        # 信息叠加
        img.draw_string(0, 0,  "%2.1ffps %s" % (fps, status),
                        color=(0, 60, 128), scale=1.0)
        img.draw_string(0, 20, "pos:({},{})".format(cx, cy),
                        color=(255, 255, 0), scale=1.2)
        img.draw_string(0, 40, "offset X:{:+d} Y:{:+d}".format(dx, dy),
                        color=(0, 255, 255), scale=1.2)

        # 速度方向
        vx, vy = track['vx'], track['vy']
        if abs(vx) > 2 or abs(vy) > 2:
            dir_str = ""
            if vx > 2:    dir_str += "→"
            elif vx < -2: dir_str += "←"
            if vy > 2:    dir_str += "↓"
            elif vy < -2: dir_str += "↑"
            img.draw_string(0, 60, "move: {} spd:{}".format(dir_str,
                            int((vx**2 + vy**2)**0.5)),
                            color=(255, 160, 0), scale=1.2)

        # 中心参考线
        img.draw_line(CENTER_X, 0, CENTER_X, 240, color=(100, 100, 100), thickness=1)
        img.draw_line(0, CENTER_Y, 320, CENTER_Y, color=(100, 100, 100), thickness=1)

    else:
        img.draw_string(0, 0,  "%2.1ffps" % fps, color=(0, 60, 128), scale=1.0)
        img.draw_string(0, 20, "NO PERSON", color=(255, 0, 0), scale=1.5)

    lcd.display(img)
    gc.collect()

kpu.deinit()
