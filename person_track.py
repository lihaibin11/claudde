#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 自动投篮机 - 人体追踪程序 V2
# K210 检测人体位置，通过串口发送给 STM32 控制步进电机
# 加强移动跟踪，防跟丢
#####################################################
import sensor, image, time, lcd
from maix import KPU
from machine import UART
import gc

# ============ 硬件初始化 ============
lcd.init()
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1000)
clock = time.clock()

# 串口初始化
try:
    uart = UART(1, baudrate=115200, tx=13, rx=14, timeout=10)
    uart_ok = True
except:
    uart_ok = False
    print("WARN: UART init failed, continue without serial")

# ============ 模型加载 ============
od_img = image.Image(size=(320, 256))
anchor = (1.3221, 1.73145, 3.19275, 4.00944, 5.05587, 8.09892, 9.47112, 4.84053, 11.2364, 10.0071)

kpu = KPU()
print("ready load model")
kpu.load_kmodel(0x300000, 1536936)
kpu.init_yolo2(anchor, anchor_num=5, img_w=320, img_h=240,
               net_w=320, net_h=256, layer_w=10, layer_h=8,
               threshold=0.4, nms_value=0.2, classes=20)  # 阈值降到 0.4

PERSON_CLASS = 14
CENTER_X = 160
CENTER_Y = 120
DEAD_ZONE = 25              # 死区范围
SEND_INTERVAL = 80          # 最小发送间隔 (ms)

# ============ 跟踪状态 ============
track = {
    'cx': 0, 'cy': 0,
    'w': 0, 'h': 0,
    'vx': 0, 'vy': 0,
    'alive': False,
    'lost': 0,
}

SMOOTH = 0.7
MAX_LOST = 12
MAX_SPEED = 30

last_send = 0

def clamp(v, lo, hi):
    if v < lo: return lo
    if v > hi: return hi
    return v

def send_msg(msg):
    """安全发送，UART 未初始化时跳过"""
    if uart_ok:
        try:
            uart.write(msg)
        except:
            pass
    print(msg)

# ============ 主循环 ============
while True:
    clock.tick()
    img = sensor.snapshot()

    od_img.draw_image(img, 0, 0)
    od_img.pix_to_ai()
    kpu.run_with_output(od_img)
    dect = kpu.regionlayer_yolo2()
    fps = clock.fps()

    # 筛选出人
    persons = []
    for d in dect:
        if d[4] == PERSON_CLASS:
            persons.append(d)

    # ============ 匹配跟踪目标 ============
    best = None
    best_score = 0

    if persons and track['alive']:
        pred_cx = track['cx'] + track['vx']
        pred_cy = track['cy'] + track['vy']
        for d in persons:
            x, y, w, h = d[0], d[1], d[2], d[3]
            dcx = x + w // 2
            dcy = y + h // 2
            dist = ((dcx - pred_cx) ** 2 + (dcy - pred_cy) ** 2) ** 0.5
            score = (w * h) / (1 + dist)
            if score > best_score:
                best_score = score
                best = d
    elif persons:
        persons.sort(key=lambda d: d[2] * d[3], reverse=True)
        best = persons[0]

    # ============ 更新跟踪状态 ============
    if best is not None:
        x, y, w, h = best[0], best[1], best[2], best[3]
        raw_cx = x + w // 2
        raw_cy = y + h // 2

        if track['alive']:
            old_cx, old_cy = track['cx'], track['cy']
            track['cx'] = int(SMOOTH * raw_cx + (1 - SMOOTH) * track['cx'])
            track['cy'] = int(SMOOTH * raw_cy + (1 - SMOOTH) * track['cy'])
            track['w']  = int(SMOOTH * w + (1 - SMOOTH) * track['w'])
            track['h']  = int(SMOOTH * h + (1 - SMOOTH) * track['h'])
            track['vx'] = clamp(track['cx'] - old_cx, -MAX_SPEED, MAX_SPEED)
            track['vy'] = clamp(track['cy'] - old_cy, -MAX_SPEED, MAX_SPEED)
        else:
            track['cx'] = raw_cx
            track['cy'] = raw_cy
            track['w'] = w
            track['h'] = h
            track['vx'] = 0
            track['vy'] = 0

        track['alive'] = True
        track['lost'] = 0
    else:
        if track['alive'] and track['lost'] < MAX_LOST:
            track['cx'] += track['vx']
            track['cy'] += track['vy']
            track['lost'] += 1
            track['vx'] = int(track['vx'] * 0.9)
            track['vy'] = int(track['vy'] * 0.9)
        else:
            track['alive'] = False

    # ============ 画图 + 串口发送 ============
    if track['alive']:
        cx, cy, w, h = track['cx'], track['cy'], track['w'], track['h']
        x, y = cx - w // 2, cy - h // 2

        if track['lost'] > 0:
            color = (255, 255, 0)   # 黄色 = 预测状态
        else:
            color = (0, 255, 0)     # 绿色 = 正常锁定

        img.draw_rectangle(x, y, w, h, color=color, thickness=2)
        img.draw_cross(cx, cy, color=(255, 0, 0), size=10, thickness=2)

        offset_x = cx - CENTER_X
        offset_y = cy - CENTER_Y

        # 串口发送
        now = time.ticks_ms()
        if time.ticks_diff(now, last_send) > SEND_INTERVAL:
            # 预测状态时缩小死区，让电机紧跟
            dz = DEAD_ZONE // 2 if track['lost'] > 0 else DEAD_ZONE
            if abs(offset_x) > dz or abs(offset_y) > dz:
                msg = "$X:{:+04d},Y:{:+04d}#".format(offset_x, offset_y)
            else:
                msg = "$HOLD#"  # 在死区内，保持不动
            send_msg(msg)
            last_send = now

        img.draw_string(0, 0,  "%2.1ffps" % fps, color=(0, 60, 128), scale=1.0)
        status = "PREDICT" if track['lost'] > 0 else "LOCKED"
        img.draw_string(0, 20, "{} X:{:+d} Y:{:+d}".format(status, offset_x, offset_y),
                        color=(255, 255, 0), scale=1.2)

    else:
        now = time.ticks_ms()
        if time.ticks_diff(now, last_send) > SEND_INTERVAL:
            send_msg("$STOP#")
            last_send = now

        img.draw_string(0, 0, "%2.1ffps" % fps, color=(0, 60, 128), scale=1.0)
        img.draw_string(0, 20, "NO PERSON", color=(255, 0, 0), scale=1.5)

    # 中心参考线
    img.draw_line(CENTER_X, 0, CENTER_X, 240, color=(100, 100, 100), thickness=1)
    img.draw_line(0, CENTER_Y, 320, CENTER_Y, color=(100, 100, 100), thickness=1)

    lcd.display(img)
    gc.collect()

kpu.deinit()
