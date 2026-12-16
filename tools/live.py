#!/usr/bin/env python3
# XEM CAMERA TRỰC TIẾP để xê dịch bàn cờ cho camera thấy hết bàn và robot với tới được.
#   python3 tools/live.py               # đưa tay về view đầu tiên (config/robot.yaml) rồi xem liên tục
#   python3 tools/live.py --here        # không di chuyển tay, xem ngay tại chỗ
# Trên ảnh:  vùng tô ĐỎ nhạt = robot KHÔNG với tới (theo limits + hiệu chỉnh hiện tại);
#            lưới xanh = bàn cờ dò được; chấm xanh lá = giao điểm với tới được, chấm đỏ = không với tới.
# Phím (cửa sổ ảnh): q / Esc = thoát, s = lưu ảnh captures/live_<giờ>.jpg,
#                    r = đổi phía Đỏ (red_near_world / dưới / trái / trên / phải) khi lưới bị xoay sai 90°.
# Không có màn hình: ảnh được ghi liên tục vào captures/live.jpg (mở bằng trình xem ảnh / scp về laptop).
# LƯU Ý: dời BÀN CỜ thì hiệu chỉnh vẫn đúng (hiệu chỉnh gắn với tư thế camera, không gắn với bàn).
#        Đổi tư thế tay / vị trí trượt của view thì phải hiệu chỉnh lại.
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from board.geometry import BoardGeometry                          # noqa: E402
from robot import config                                          # noqa: E402
from vision import board_detect, world                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--view', default=None, help='tên view (mặc định view đầu tiên)')
ap.add_argument('--here', action='store_true', help='không di chuyển tay máy')
ap.add_argument('--no-home', action='store_true')
ap.add_argument('--no-reach', action='store_true', help='không tô vùng với tới')
a = ap.parse_args()

import rospy                                                      # noqa: E402
from robot.camera import RosCamera                                # noqa: E402
from robot.motion import Robot                                    # noqa: E402

rospy.init_node('xq_live', anonymous=True)
cfg = config.robot_cfg()
cal_data = config.calib(cfg)
cam = RosCamera(cfg)
rb = Robot(cfg, cal_data, backend='ros')
geom = BoardGeometry.load()
out = config.path('captures')
os.makedirs(out, exist_ok=True)

views = [v for v in cfg['views'] if a.view in (None, v['name'])]
if not views:
    sys.exit('Không có view %s trong config' % a.view)
view = views[0]

if not a.here:
    if rb.use_slider and view.get('slider', 0) and not a.no_home:
        input('Đưa thanh trượt về HOME (tay máy sẽ nâng lên trước để không vướng). Enter...')
        rb.home_slider()
    print('-> view %s: tay %s, trượt %d' % (view['name'], view['arm'], view.get('slider', 0)))
    rb.observe(view)

# quy đổi ảnh -> thế giới (nếu view này đã hiệu chỉnh) để biết chỗ nào robot với tới
vm = None
cw = world.Calib(cal_data)
pose = cw.pose_for(view['arm']) if view.get('arm') else None
if pose is not None:
    vm = world.ViewMap(pose, int(view.get('slider', 0)), cw.slider_vec if any(cw.slider_vec) else rb.vec)
else:
    print('View này chưa hiệu chỉnh: chỉ hiện lưới bàn cờ, không tô vùng với tới.')

reach_mask = None

# phía Đỏ của bàn: giống main.py (board.red_near_world, mặc định đế robot) -> điểm ảnh. Phím r: xoay vòng 4 cạnh ảnh.
hint_world = None
if vm is not None:
    try:
        rw = np.array(cfg['board'].get('red_near_world', [0.0, 0.0]), np.float64) - vm.off
        hint_world = tuple(world.apply_h(np.linalg.inv(vm.Ht), rw[0], rw[1]))
    except Exception:
        hint_world = None
HINT_NAMES = ['theo red_near_world', 'canh duoi', 'canh trai', 'canh tren', 'canh phai']
hint_i = 0 if hint_world is not None else 1


def red_hint(w, h):
    if hint_i == 0:
        return hint_world
    return [(w / 2.0, float(h)), (0.0, h / 2.0), (w / 2.0, 0.0), (float(w), h / 2.0)][hint_i - 1]


def build_reach_mask(shape, stepx=16):
    """Mặt nạ (uint8) các điểm ảnh mà robot KHÔNG với tới. Tính thưa rồi phóng to cho nhanh."""
    h, w = shape[:2]
    gw, gh = w // stepx + 1, h // stepx + 1
    small = np.zeros((gh, gw), np.uint8)
    for j in range(gh):
        for i in range(gw):
            wx, wy = vm.top(i * stepx, j * stepx)
            if not rb.reachable(wx, wy):
                small[j, i] = 255
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


try:
    cv2.namedWindow('live', cv2.WINDOW_NORMAL)
    show = True
except Exception:
    show = False
print('Đang xem camera. %s' % ('Phím q/Esc: thoát, s: lưu ảnh.' if show else
                                'Không mở được cửa sổ: ảnh ghi liên tục vào captures/live.jpg. Ctrl+C để dừng.'))

last_msg, t_write = '', 0.0
try:
    while not rospy.is_shutdown():
        img = cam.grab(view['name'], fresh=1)
        h, w = img.shape[:2]
        vis = img.copy()
        if vm is not None and not a.no_reach:
            if reach_mask is None or reach_mask.shape[:2] != (h, w):
                reach_mask = build_reach_mask(img.shape)
            red = vis.copy()
            red[reach_mask > 0] = (0, 0, 200)
            vis = cv2.addWeighted(red, 0.30, vis, 0.70, 0)
        try:
            fix = board_detect.locate(img, geom, red_hint=red_hint(w, h))
        except Exception:
            fix = None
        if fix is None:
            msg = 'KHONG thay ban co'
        else:
            vis = board_detect.draw(vis, fix, geom)
            inside = reach = 0
            for (x, y) in fix.pts_px.values():
                ok_in = 0 <= x < w and 0 <= y < h
                inside += ok_in
                ok_r = None
                if vm is not None and ok_in:
                    wx, wy = vm.top(x, y)
                    ok_r = rb.reachable(wx, wy)
                    reach += ok_r
                if ok_in:
                    col = (0, 200, 0) if ok_r in (None, True) else (0, 0, 255)
                    cv2.circle(vis, (int(x), int(y)), 5, col, -1)
            msg = 'trong anh %d/90' % inside + ('   voi toi %d/90' % reach if vm is not None else '')
        msg += '   [Do: %s]' % HINT_NAMES[hint_i]
        cv2.rectangle(vis, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(vis, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        if msg != last_msg:
            print('  ' + msg.replace('KHONG thay ban co', 'KHÔNG thấy bàn cờ')
                  .replace('trong anh', 'giao điểm trong ảnh').replace('voi toi', 'robot với tới'))
            last_msg = msg
        if show:
            cv2.imshow('live', vis)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord('q'), 27):
                break
            if k == ord('r'):
                hint_i = (hint_i + 1) % len(HINT_NAMES)
                if hint_i == 0 and hint_world is None:
                    hint_i = 1
                print('  Phía Đỏ: %s' % HINT_NAMES[hint_i])
            if k == ord('s'):
                p = os.path.join(out, 'live_%s.jpg' % time.strftime('%H%M%S'))
                cv2.imwrite(p, vis)
                print('  Đã lưu ' + p)
        elif time.time() - t_write > 1.0:
            cv2.imwrite(os.path.join(out, 'live.jpg'), vis)
            t_write = time.time()
except KeyboardInterrupt:
    pass
finally:
    if show:
        cv2.destroyAllWindows()
    print('Kết thúc. Tay máy giữ nguyên tư thế quan sát (chạy tools/teleop.py hoặc h để về home nếu cần).')
