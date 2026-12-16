#!/usr/bin/env python3
# THỬ GẮP THẬT: chụp ở view, tìm quân, gắp từng quân lên rồi ĐẶT LẠI đúng chỗ cũ. Bạn báo gắp được hay hụt.
#   python3 tools/pick_test.py                    # dùng pick_offset hiện tại trong config
#   python3 tools/pick_test.py --dx 0 --dy -3     # thử bù thêm (mm, hệ robot) cho lần chạy này
#   python3 tools/pick_test.py --dz -1            # hạ sâu thêm 1 mm khi hút (nếu hút không dính)
#   python3 tools/pick_test.py --save             # cuối buổi: ghi pick_offset đề xuất vào config/robot.local.yaml
# Mỗi quân: Enter = gắp, s = bỏ qua, q = dừng. Sau khi nhấc lên:
#   y = quân dính lên, đúng tâm   n = hụt / dính lệch -> robot hạ xuống, bạn lái đầu hút vào ĐÚNG TÂM quân rồi Enter
#   (độ lệch bạn chỉnh được ghi lại; cuối buổi in độ lệch TRUNG BÌNH = pick_offset nên dùng).
# Đặt lại quân: thả ở đúng điểm đã gắp, nên quân về gần chỗ cũ.
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from board.geometry import BoardGeometry                          # noqa: E402
from robot import config                                          # noqa: E402
from vision import pieces as pc, world                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--view', default=None)
ap.add_argument('--dx', type=float, default=0.0, help='bù thêm x (mm) cho lần chạy này')
ap.add_argument('--dy', type=float, default=0.0, help='bù thêm y (mm) cho lần chạy này')
ap.add_argument('--dz', type=float, default=0.0, help='cộng vào z_pick (âm = hạ sâu hơn)')
ap.add_argument('--save', action='store_true', help='ghi pick_offset đề xuất vào config/robot.local.yaml')
ap.add_argument('--no-home', action='store_true')
a = ap.parse_args()

import rospy                                                      # noqa: E402
from robot.camera import RosCamera                                # noqa: E402
from robot.jog import Jogger                                      # noqa: E402
from robot.motion import Robot                                    # noqa: E402

rospy.init_node('xq_pick_test', anonymous=True)
cfg = config.robot_cfg()
base_off = [float(v) for v in (cfg.get('pick_offset') or [0.0, 0.0])]
cfg['pick_offset'] = [base_off[0] + a.dx, base_off[1] + a.dy]
cal_data = config.calib(cfg)
if not cal_data:
    sys.exit('Chưa có config/calib.yaml: chạy tools/calibrate.py trước.')
cam = RosCamera(cfg)
rb = Robot(cfg, cal_data, backend='ros')
rb.z_pick += a.dz
rb.z_place += a.dz
geom = BoardGeometry.load()
out = config.path('captures')
os.makedirs(out, exist_ok=True)

views = [v for v in cfg['views'] if a.view in (None, v['name'])]
view = views[0]
cw = world.Calib(cal_data)
pose = cw.pose_for(view['arm'])
if pose is None:
    sys.exit('View %s chưa hiệu chỉnh.' % view['name'])
print('pick_offset dùng lần này: (%+.1f, %+.1f) mm   z_pick = %.1f mm' % (
    cfg['pick_offset'][0], cfg['pick_offset'][1], rb.z_pick))

if rb.use_slider and not a.no_home:
    x, y, z = rb.status()
    if z < rb.s_min_z:
        rb.goto((x, y, max(rb.z_safe, rb.s_min_z)), rb.slow)
    input('Đưa thanh trượt về HOME (tay máy đã nâng cao). Enter...')
    rb.home_slider()

rb.observe(view)
img = cam.grab(view['name'])
vm = world.ViewMap(pose, int(view.get('slider', 0)), cw.slider_vec if any(cw.slider_vec) else rb.vec)
r = world.piece_radius_px(vm, img.shape, geom.piece_d * 1.04)
discs = pc.find_discs(img, r)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
items = []
for (x, y, rr, c, cf) in discs:
    x, y, rr = pc.refine_center(gray, x, y, rr)
    wx, wy = vm.top(x, y)
    items.append((x, y, rr, c, float(wx), float(wy), rb.reachable(wx, wy)))
items.sort(key=lambda t: (round(t[5] / 30.0), t[4]))           # theo hàng (y thế giới) rồi theo x
vis = img.copy()
for i, (x, y, rr, c, wx, wy, ok) in enumerate(items):
    cv2.circle(vis, (int(x), int(y)), int(rr), (0, 200, 0) if ok else (0, 0, 255), 2)
    cv2.putText(vis, str(i + 1), (int(x) - 8, int(y) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
cv2.imwrite(os.path.join(out, 'pick_test.jpg'), vis)
from robot import slider_check                                    # noqa: E402
slider_check.attach(rb, cam, cfg, cw, view, img)           # kiểm tra trượt bằng camera sau mỗi lần trượt
n_ok = sum(1 for t in items if t[6])
print('Ảnh: captures/pick_test.jpg  (%d quân, %d trong tầm với; vòng xanh = với tới, đỏ = không)' % (len(items), n_ok))

results, deltas = [], []
try:
    for i, (x, y, rr, c, wx, wy, ok) in enumerate(items):
        if not ok:
            continue
        k = input('\nQuân %d (%s) tại (%.1f, %.1f): Enter = gắp, s = bỏ qua, q = dừng: ' % (i + 1, c, wx, wy)).strip().lower()
        if k == 'q':
            break
        if k == 's':
            continue
        try:
            rb.pick(wx, wy)
        except Exception as e:
            print('  Lỗi khi gắp: %s' % e)
            rb.b.sucker(False)
            rb.lift()
            results.append((i + 1, 'lỗi'))
            continue
        rx, ry, _ = rb.status()
        ans = input('  Quân có DÍNH lên và đầu hút ĐÚNG TÂM không? y = được, n = hụt/lệch: ').strip().lower()
        if ans == 'y':
            rb.place(wx, wy)
            results.append((i + 1, 'được'))
            continue
        # hụt / lệch: thả quân (nếu đang dính), hạ xuống trên quân để bạn chỉnh vào đúng tâm
        rb.goto((rx, ry, rb.z_place), rb.slow)
        rb.b.sucker(False)
        rb.b.sleep(rb.release_wait)
        rb.goto((rx, ry, rb.z_pick + 5.0), rb.slow)
        print('  Lái đầu hút vào ĐÚNG TÂM quân (t: chọn bước 1 mm, w/a/s/d, f/r), CHẠM NHẸ rồi Enter. q = bỏ.')
        if Jogger(rb, lock_slider=rb.s).loop('Đúng tâm -> Enter. q = bỏ') == 'enter':
            st = rb.status()
            d = (st[0] - rx, st[1] - ry)
            deltas.append(d)
            print('  Cần bù thêm: x %+.1f, y %+.1f mm' % d)
            results.append((i + 1, 'hụt, bù (%+.1f, %+.1f)' % d))
        else:
            results.append((i + 1, 'hụt'))
        rb.lift()
finally:
    rb.b.sucker(False)
    try:
        rb.lift()
    except Exception:
        pass

print('\nKẾT QUẢ:')
for k, s in results:
    print('  quân %d: %s' % (k, s))
n_good = sum(1 for _, s in results if s == 'được')
print('  gắp được %d/%d' % (n_good, len(results)))
if deltas:
    d = np.array(deltas)
    m, sd = d.mean(axis=0), d.std(axis=0)
    new = [round(cfg['pick_offset'][0] + m[0], 1), round(cfg['pick_offset'][1] + m[1], 1)]
    print('  Độ lệch các quân hụt: trung bình (%+.1f, %+.1f), độ phân tán (%.1f, %.1f) mm' % (m[0], m[1], sd[0], sd[1]))
    print('  pick_offset đề xuất: [%.1f, %.1f]' % tuple(new))
    if max(sd) > 3.0:
        print('  Lệch KHÔNG đều giữa các quân (phân tán > 3 mm): bù một số chung sẽ không hết; gửi log này để xem.')
    if a.save:
        cur = config.load(config.LOCAL) if os.path.exists(config.path(config.LOCAL)) else {}
        cur = cur or {}
        cur['pick_offset'] = new
        config.save(config.LOCAL, cur, header='Số đo trên robot (ghi đè config/robot.yaml).')
        print('  Đã ghi pick_offset %s vào %s' % (new, config.LOCAL))
elif a.save and (a.dx or a.dy):
    cur = config.load(config.LOCAL) if os.path.exists(config.path(config.LOCAL)) else {}
    cur = cur or {}
    cur['pick_offset'] = [round(v, 1) for v in cfg['pick_offset']]
    config.save(config.LOCAL, cur, header='Số đo trên robot (ghi đè config/robot.yaml).')
    print('  Đã ghi pick_offset %s vào %s' % (cur['pick_offset'], config.LOCAL))
