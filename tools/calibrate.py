#!/usr/bin/env python3
# HIỆU CHỈNH CAMERA (làm 1 lần cho mỗi tư thế tay quan sát, ~10 phút). Xem RUNBOOK.md mục 4.
#
# Chuẩn bị: bàn cờ nằm trong ảnh ở tư thế quan sát; đặt 6-9 quân ĐÚNG GIỮA các giao điểm, rải đều khắp ảnh
# (4 góc + giữa). Quân để ngửa, không chạm nhau.
#
#   python3 tools/calibrate.py                 # hiệu chỉnh tư thế của view đầu tiên trong config
#   python3 tools/calibrate.py --view v1
#   python3 tools/calibrate.py --slider        # đo vector thanh trượt (mm/bước), sau khi đã hiệu chỉnh camera
#   python3 tools/calibrate.py --verify        # tay bay tới trên từng quân nhìn thấy để kiểm tra bằng mắt
#
# Quy trình: chụp ảnh -> tìm quân -> lần lượt từng quân: lái đầu hút CHẠM NHẸ đúng tâm mặt quân -> Enter.
# Từ quân thứ 4 trở đi, tay tự bay tới gần quân tiếp theo, bạn chỉ chỉnh vài mm.
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from board.geometry import BoardGeometry                          # noqa: E402
from robot import config                                          # noqa: E402
from vision import board_detect, calib_math, pieces as pc, world  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--view', default=None, help='tên view (mặc định view đầu tiên)')
ap.add_argument('--slider', action='store_true', help='đo vector thanh trượt')
ap.add_argument('--slide-steps', type=int, default=600)
ap.add_argument('--verify', action='store_true', help='bay tới trên các quân thấy được để kiểm tra')
ap.add_argument('--refine', action='store_true', help='bay tới từng quân, bạn chỉnh cho đúng tâm -> tính lại hiệu chỉnh')
ap.add_argument('--r-px', type=float, default=None, help='bán kính quân trong ảnh (px) nếu không tự đoán được')
ap.add_argument('--no-home', action='store_true')
ap.add_argument('--no-show', action='store_true', help='không mở cửa sổ ảnh (chỉ ghi captures/calib_target.jpg)')
ap.add_argument('--near', choices=['top', 'bottom'], default='top',
                help='phía robot nằm ở cạnh nào của ảnh camera (để chọn 4 quân đầu trong vùng với tới)')
a = ap.parse_args()

import rospy                                                      # noqa: E402
from robot.camera import RosCamera                                # noqa: E402
from robot.jog import Jogger                                      # noqa: E402
from robot.motion import Robot                                    # noqa: E402

rospy.init_node('xq_calibrate', anonymous=True)
cfg = config.robot_cfg()
geom = BoardGeometry.load()
calib_path = cfg.get('calib_file', 'config/calib.yaml')
cal = config.calib(cfg) or {}
cam = RosCamera(cfg)
rb = Robot(cfg, cal, backend='ros')
views = cfg['views']
view = next((v for v in views if v['name'] == a.view), None) if a.view else views[0]
if view is None:
    sys.exit('Không có view tên %s trong config/robot.yaml / robot.local.yaml' % a.view)
out = config.path('captures')
os.makedirs(out, exist_ok=True)


def save_calib():
    p = config.save(calib_path, cal, header='Sinh tự động bởi tools/calibrate.py. Không sửa tay trừ khi biết rõ.')
    print('Đã lưu ' + p)


def guess_r(img):
    if a.r_px:
        return a.r_px
    h, w = img.shape[:2]
    fix = board_detect.locate(img, geom, red_hint=(w / 2.0, float(h)))
    if fix is not None:
        return 1.04 * geom.piece_d / 2.0 * board_detect._px_per_mm(fix)     # mặt quân cao hơn bàn 10 mm
    print('Không thấy bàn cờ để đoán cỡ quân, dùng mặc định (truyền --r-px nếu tìm quân sai)')
    return min(h, w) / 22.0


def snapshot(tag):
    rb.observe(view)
    img = cam.grab(view['name'])
    r = guess_r(img)
    discs = pc.find_discs(img, r)
    vis = img.copy()
    for i, (x, y, rr, c, cf) in enumerate(discs):
        cv2.circle(vis, (int(x), int(y)), int(rr), (0, 255, 0), 2)
        cv2.putText(vis, str(i + 1), (int(x) - 8, int(y) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out, 'calib_%s.jpg' % tag), img)
    cv2.imwrite(os.path.join(out, 'calib_%s_discs.jpg' % tag), vis)
    print('Ảnh: captures/calib_%s_discs.jpg  (%d quân, bán kính ~%.0f px)' % (tag, len(discs), r))
    return img, discs


def order_snake(discs):
    """Sắp thứ tự đi: theo hàng (y) rồi zig-zag theo x để tay đi ngắn."""
    if not discs:
        return []
    rows = sorted(discs, key=lambda d: d[1])
    band = 2.5 * np.median([d[2] for d in discs])
    out_, cur, y0 = [], [], rows[0][1]
    for d in rows:
        if d[1] - y0 > band:
            out_.append(cur)
            cur, y0 = [], d[1]
        cur.append(d)
    out_.append(cur)
    res = []
    for i, row in enumerate(out_):
        res += sorted(row, key=lambda d: d[0], reverse=bool(i % 2))
    return res



def target_img(vis, x, y, r, k):
    """Ảnh tối đi, chỉ quân cần chạm sáng + vòng trắng/đen dày (rõ cả khi cửa sổ mất màu)."""
    h_img = vis.shape[0]
    t = (vis * 0.3).astype(np.uint8)
    m = np.zeros(vis.shape[:2], np.uint8)
    cv2.circle(m, (int(x), int(y)), int(r) + 4, 255, -1)
    t[m > 0] = vis[m > 0]
    c0 = (int(x), int(y))
    cv2.circle(t, c0, int(r) + 10, (0, 0, 0), 9)
    cv2.circle(t, c0, int(r) + 10, (255, 255, 255), 5)
    cv2.circle(t, c0, int(r) + 22, (255, 255, 255), 2)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.line(t, (int(x + dx * (r + 28)), int(y + dy * (r + 28))),
                 (int(x + dx * (r + 60)), int(y + dy * (r + 60))), (255, 255, 255), 4)
    cv2.putText(t, 'CHAM QUAN %d' % k, (10, h_img - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    return t


try:
    if rb.use_slider and not a.no_home:
        input('Đưa thanh trượt về HOME (tay máy sẽ nâng lên trước để không vướng). Enter...')
        rb.lift(max(rb.z_safe, rb.s_min_z))      # lần trước dừng giữa chừng khi tay đang thấp: nâng lên rồi mới về HOME
        rb.home_slider()

    # ------------------------------------------------------------------------------ đo thanh trượt
    if a.slider:
        pose = world.Calib(cal).pose_for(view['arm'])
        if pose is None:
            sys.exit('Tư thế này chưa hiệu chỉnh camera. Chạy tools/calibrate.py trước (không có --slider).')
        Ht = np.array(pose['H_top'])
        img0, d0 = snapshot('slide0')
        s0 = rb.s
        target = min(rb.s_max, s0 + a.slide_steps)
        print('Trượt %d -> %d bước rồi chụp lại (quân phải vẫn nằm trong ảnh)...' % (s0, target))
        v2 = dict(view)
        v2['slider'] = target
        rb.observe(v2)
        img1 = cam.grab(view['name'])
        d1 = pc.find_discs(img1, guess_r(img1))
        p0 = [world.apply_h(Ht, d[0], d[1]) for d in d0]
        p1 = [world.apply_h(Ht, d[0], d[1]) for d in d1]
        try:
            vec, n = calib_math.slider_vector(p0, p1, target - s0, tol=8.0)
        except ValueError as e:
            sys.exit('%s. Thử: python3 tools/calibrate.py --slider --slide-steps 400' % e)
        if math.hypot(*vec) < 0.01:
            sys.exit('Vector thanh trượt gần 0 (%.4f mm/bước): hiệu chỉnh camera chưa đúng. Chạy lại '
                     'tools/calibrate.py trước, KHÔNG lưu.' % math.hypot(*vec))
        print('Vector thanh trượt: (%.4f, %.4f) mm/bước, độ dài %.4f mm/bước (%d quân khớp)' % (
            vec[0], vec[1], math.hypot(*vec), n))
        cal['slider_vec'] = [round(vec[0], 6), round(vec[1], 6)]
        save_calib()
        sys.exit(0)

    # ------------------------------------------------------------------------------ kiểm tra
    if a.verify:
        cw = world.Calib(cal)
        pose = cw.pose_for(view['arm'])
        if pose is None:
            sys.exit('Tư thế này chưa hiệu chỉnh.')
        img, discs = snapshot('verify')
        vm = world.ViewMap(pose, rb.s, cw.slider_vec or rb.vec)
        for i, (x, y, r, c, cf) in enumerate(order_snake(discs)):
            wx, wy = vm.top(x, y)
            input('Quân %d/%d (%s) tại thế giới (%.1f, %.1f): Enter để bay tới trên, Ctrl+C để dừng...' % (
                i + 1, len(discs), c, wx, wy))
            try:
                rb.hover_check(wx, wy, dz=8.0)
                print('  (trượt = %d)' % rb.s)
            except Exception as e:
                print('  Bỏ qua: %s' % e)
                rb.lift()
        sys.exit(0)

    # ------------------------------------------------------------------------------ tinh chỉnh
    if a.refine:
        cw = world.Calib(cal)
        pose = cw.pose_for(view['arm'])
        if pose is None:
            sys.exit('Tư thế này chưa hiệu chỉnh. Chạy tools/calibrate.py trước.')
        vec = list(cw.slider_vec or rb.vec)
        img, discs = snapshot('refine')
        s_view = rb.s
        vm = world.ViewMap(pose, s_view, vec)
        vis = img.copy()
        for i, (x, y, r, c, cf) in enumerate(discs):
            cv2.circle(vis, (int(x), int(y)), int(r), (0, 255, 0), 2)
        print('TINH CHỈNH: robot bay tới TRÊN từng quân theo hiệu chỉnh hiện tại. Bạn hạ xuống (f), căn ĐÚNG TÂM '
              '(w/a/s/d, bước 1 mm), Enter. q = bỏ quân này.')
        print('Không trượt bằng tay (thanh trượt khoá). Ghi 8-12 quân trải đều là đủ; muốn dừng: bấm q các quân còn lại.')
        new = []
        try:
            cv2.namedWindow('calib', cv2.WINDOW_NORMAL)
            show_ok = True
        except Exception:
            show_ok = False
        for i, (x, y, r, c, cf) in enumerate(order_snake(discs)):
            wx, wy = vm.top(x, y)
            rx0, ry0 = rb.to_robot(wx, wy, s_view)
            if rb.in_limits((rx0, ry0, rb.z_safe), 5.0) and rb.in_limits((rx0, ry0, rb.z_pick), 5.0):
                sc = s_view                                # ưu tiên vị trí trượt lúc chụp: không phụ thuộc vec
            else:
                sc = rb.choose_slider(wx, wy)
            if sc is None:
                print('\n--- Quân %d/%d: ngoài tầm với, bỏ qua' % (i + 1, len(discs)))
                continue
            print('\n=== Quân %d/%d - đã ghi %d ===' % (i + 1, len(discs), len(new)))
            t = target_img(vis, x, y, r, i + 1)
            cv2.imwrite(os.path.join(out, 'calib_target.jpg'), t)
            if show_ok:
                try:
                    cv2.imshow('calib', t)
                    cv2.waitKey(300)
                except Exception:
                    show_ok = False
            try:
                rb.slide_to(sc)
                rx, ry = rb.to_robot(wx, wy)
                rb.lift()
                rb.goto((rx, ry, rb.z_safe))
                rb.goto((rx, ry, rb.z_pick + 8.0), rb.slow)
            except Exception as e:
                print('  Không bay tới được (%s), bỏ qua' % e)
                rb.lift()
                continue
            print('  Đã tới TRÊN quân sáng (dự đoán, trượt = %d). Hạ xuống chạm tâm rồi Enter.' % rb.s)
            if Jogger(rb, lock_slider=rb.s).loop('Chạm NHẸ TÂM quân -> Enter. q = bỏ quân này') == 'enter':
                st = rb.status()
                dx, dy = st[0] - rx, st[1] - ry
                print('  Lệch so với dự đoán: %.1f mm (x %+.1f, y %+.1f)' % (math.hypot(dx, dy), dx, dy))
                new.append([float(x), float(y), float(st[0]), float(st[1]), float(st[2]), int(rb.s)])
            rb.lift()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        if len(new) < 6:
            sys.exit('Chỉ ghi được %d quân (cần >= 6): KHÔNG lưu.' % len(new))
        H, vec2, rms, per, kind = calib_math.fit_view(new, s_view, vec)
        print('\nKẾT QUẢ TINH CHỈNH (%s, %d quân):' % (kind, len(new)))
        print('  rms_mm: %.2f' % rms)
        print('  per_point_mm: %s' % per)
        if rms > 3.0:
            sys.exit('Sai số %.1f mm còn lớn: KHÔNG lưu. Quân sai nhiều nhất có thể bị chạm lệch tâm, chạy lại.' % rms)
        pose['H_top'] = H.tolist()
        pose['H_table'] = H.tolist()
        pose['pairs'] = new
        pose['s_view'] = int(s_view)
        cal['slider_vec'] = [round(v, 6) for v in vec2]
        cal['z_pick'] = round(float(np.median([p[4] for p in new])) - 0.5, 2)
        save_calib()
        print('z_pick = %.2f mm. Kiểm tra lại: python3 tools/calibrate.py --verify' % cal['z_pick'])
        sys.exit(0)

    # ------------------------------------------------------------------------------ hiệu chỉnh camera
    img, discs = snapshot('pose')
    if len(discs) < 4:
        sys.exit('Chỉ thấy %d quân. Đặt 6-9 quân rải đều trong ảnh rồi chạy lại.' % len(discs))
    discs = order_snake(discs)
    # Vùng với tới ước lượng ở tư thế quan sát: giữa ảnh theo chiều ngang, nửa trên (gần robot). Đưa 4 quân ở
    # 4 GÓC vùng này lên đầu để các điểm đầu tiên rải rộng (điểm dồn một chỗ -> phép quy đổi sai khi ngoại suy).
    hh, ww = img.shape[:2]
    near_top = a.near == 'top'                 # camera mỗi robot gắn khác nhau: phía robot có thể là cạnh DƯỚI ảnh
    zone = [d for d in discs if abs(d[0] - ww / 2.0) < 0.30 * ww and (d[1] < 0.55 * hh if near_top else d[1] > 0.45 * hh)]
    seeds = []
    for key in (lambda d: d[0] + d[1], lambda d: -d[0] + d[1], lambda d: d[0] - d[1], lambda d: -(d[0] + d[1])):
        rest = [d for d in zone if d not in seeds]
        if rest:
            seeds.append(min(rest, key=key))
    discs = seeds + [d for d in zone if d not in seeds] + [d for d in discs if d not in zone]
    print('Thứ tự chạm: xem số trên ảnh captures/calib_pose_discs.jpg (đã sắp lại theo đường đi).')
    vis = img.copy()
    for i, (x, y, r, c, cf) in enumerate(discs):
        cv2.circle(vis, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv2.putText(vis, str(i + 1), (int(x) - 8, int(y) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out, 'calib_pose_discs.jpg'), vis)
    # Mọi điểm chạm phải ở CÙNG vị trí trượt lúc chụp: đổi vị trí trượt thì toạ độ tay lệch theo, và bộ đếm bước
    # của thanh trượt có thể lệch so với thực tế -> kết quả sai. Vector thanh trượt đo riêng bằng camera (--slider).
    s_view = rb.s
    h_img, w_img = img.shape[:2]

    def where(x, y):
        col = 'TRÁI' if x < w_img / 3.0 else ('PHẢI' if x > 2 * w_img / 3.0 else 'GIỮA')
        row = 'TRÊN' if y < h_img / 3.0 else ('DƯỚI' if y > 2 * h_img / 3.0 else 'GIỮA')
        return 'hàng %s, cột %s của ẢNH' % (row, col)

    show = {'on': not a.no_show}

    def show_target(k, x, y, r):
        """Ảnh có quân CẦN CHẠM khoanh đỏ đậm: cửa sổ 'calib' + file captures/calib_target.jpg."""
        # Làm TỐI cả ảnh, chỉ để SÁNG quân cần chạm + vòng trắng/đen dày: vẫn rõ khi cửa sổ hiện trắng đen
        # (OpenCV/Qt qua NoMachine đôi khi mất màu).
        t = (vis * 0.3).astype(np.uint8)
        m = np.zeros(vis.shape[:2], np.uint8)
        cv2.circle(m, (int(x), int(y)), int(r) + 4, 255, -1)
        t[m > 0] = vis[m > 0]
        c0 = (int(x), int(y))
        cv2.circle(t, c0, int(r) + 10, (0, 0, 0), 9)
        cv2.circle(t, c0, int(r) + 10, (255, 255, 255), 5)
        cv2.circle(t, c0, int(r) + 22, (255, 255, 255), 2)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):          # 4 vạch chỉ vào quân
            a0 = (int(x + dx * (r + 28)), int(y + dy * (r + 28)))
            a1 = (int(x + dx * (r + 60)), int(y + dy * (r + 60)))
            cv2.line(t, a0, a1, (255, 255, 255), 4)
        cv2.putText(t, 'CHAM QUAN %d' % k, (10, h_img - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.imwrite(os.path.join(out, 'calib_target.jpg'), t)
        if show['on']:
            try:
                cv2.imshow('calib', t)
                cv2.waitKey(300)
            except Exception:
                show['on'] = False

    if show['on']:
        try:
            cv2.namedWindow('calib', cv2.WINDOW_NORMAL)
            cv2.imshow('calib', vis)
            cv2.waitKey(500)
            input('Cửa sổ "calib" hiện quân cần chạm (quân SÁNG, vòng trắng). Bấm chuột vào lại cửa sổ TERMINAL này rồi Enter...')
        except Exception:
            show['on'] = False
            print('(Không mở được cửa sổ ảnh: xem file captures/calib_target.jpg, cập nhật mỗi quân)')
    print('Thanh trượt GIỮ ở %d suốt lúc chạm. Chỉ chạm quân với tới được KHÔNG cần trượt; quân khác: q.' % s_view)
    print('LUÔN nhìn cửa sổ "calib": quân cần chạm là quân SÁNG duy nhất, có vòng trắng (ảnh còn lại tối đi).')
    print('Cần ít nhất 5 quân trải rộng (nên 6-8). Khi đã đủ rộng, quân ngoài tầm với tự bỏ qua.')
    def spread_ok(ps):
        xs = [p[0][0] for p in ps]
        ys = [p[0][1] for p in ps]
        return (max(xs) - min(xs)) >= 0.30 * w_img and (max(ys) - min(ys)) >= 0.20 * h_img

    print('4 quân ĐẦU TIÊN được chọn ở 4 góc vùng với tới: cố chạm đủ cả 4 (chúng quyết định độ chính xác).')
    jog = Jogger(rb, lock_slider=s_view if rb.use_slider else None)
    pairs = []
    for i, (x, y, r, c, cf) in enumerate(discs):
        M = None
        if len(pairs) >= 4 and spread_ok(pairs):              # đoán vị trí khi các điểm đã rải đủ rộng
            M, _ = cv2.estimateAffine2D(np.array([p[0] for p in pairs]), np.array([p[1][:2] for p in pairs]))
        if M is not None:
            gx, gy = M.dot([x, y, 1.0])
            zt = float(np.median([p[1][2] for p in pairs])) + 12.0
            if not (rb.in_limits((gx, gy, rb.z_safe)) and rb.in_limits((gx, gy, zt))):
                print('\n--- Quân %d/%d: ngoài tầm với (dự đoán robot %.0f, %.0f), tự bỏ qua' % (
                    i + 1, len(discs), gx, gy))
                continue
        while True:
            print('\n=== Quân %d/%d (%s) - đã ghi %d ===' % (i + 1, len(discs), where(x, y), len(pairs)))
            show_target(i + 1, x, y, r)
            rb.lift()
            if rb.use_slider and rb.s != s_view:
                rb.slide_to(s_view)
            if M is not None:
                try:
                    rb.goto((gx, gy, rb.z_safe))
                    rb.goto((gx, gy, zt), rb.slow)
                    print('  Đã bay tới gần quân cần chạm: hạ dần bằng f, căn tâm bằng w/a/s/d (bước 1 mm).')
                except Exception as e:
                    print('  Không tự bay tới được (%s), lái tay.' % e)
            r_ = jog.loop('Chạm NHẸ đầu hút vào TÂM quân SÁNG trong cửa sổ calib -> Enter. q = bỏ quân này')
            if r_ != 'enter':
                break
            st = rb.status()
            print('  Ghi: ảnh (%.0f, %.0f) <-> robot (%.1f, %.1f, %.1f)' % ((x, y) + tuple(st)))
            # kiểm tra chạm nhầm quân: chỉ khi đã có >= 5 điểm (3-4 điểm đầu đoán chưa chuẩn, lệch 10-20 mm là
            # bình thường, nhất là quân nằm ngoài vùng các điểm đã chạm). Nhầm quân thường lệch >= 30 mm.
            if M is not None and len(pairs) >= 5:
                err = math.hypot(st[0] - gx, st[1] - gy)
                if err > 20.0:
                    rb.lift()
                    ans = input('  CẢNH BÁO: điểm chạm cách vị trí dự đoán %.0f mm -> có thể chạm NHẦM quân.\n'
                                '  Enter = chạm lại quân này, g = vẫn giữ điểm, q = bỏ quân này: ' % err).strip().lower()
                    if ans == 'q':
                        break
                    if ans != 'g':
                        continue
            pairs.append(((x, y), st))
            break
        rb.lift()
    if show['on']:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    if len(pairs) < 4:
        sys.exit('Chỉ ghi được %d quân (cần ít nhất 4, nên 6+). Đặt thêm quân đúng giao điểm trong vùng với tới '
                 'rồi chạy lại.' % len(pairs))
    if not spread_ok(pairs) or len(pairs) < 5:
        sys.exit('Các điểm chạm dồn một chỗ hoặc quá ít (%d quân): KHÔNG lưu. Cần >= 5 quân trải cả BÊN TRÁI lẫn '
                 'BÊN PHẢI giữa ảnh, cả hàng trên lẫn hàng giữa. Chạy lại.' % len(pairs))
    pose, rep, z_pick = calib_math.solve_pose(img, pairs, geom)
    print('\nKẾT QUẢ:')
    for k, v in rep.items():
        print('  %s: %s' % (k, v))
    if rep['rms_top_mm'] > 5.0:
        sys.exit('SAI SỐ %.1f mm QUÁ LỚN (có điểm chạm nhầm quân): KHÔNG lưu. Xem per_point_mm, chạy lại.'
                 % rep['rms_top_mm'])
    if rep['rms_top_mm'] > 2.0:
        print('  CẢNH BÁO: sai số > 2 mm. Có thể chạm lệch tâm hoặc quân bị xê dịch khi chạm: nên làm lại.')
    pose['arm'] = [float(v) for v in view['arm']]
    poses = [p for p in cal.get('poses', []) if max(abs(u - w) for u, w in zip(p['arm'], pose['arm'])) > 3.0]
    cal['poses'] = poses + [pose]
    cal['z_pick'] = round(z_pick, 2)
    cal.setdefault('slider_vec', [0.0, 0.0])
    save_calib()
    print('z_pick = %.2f mm (đã trừ %.1f mm để ép nhẹ đầu hút)' % (z_pick, 0.5))
    if rb.use_slider and cal['slider_vec'] == [0.0, 0.0]:
        print('Tiếp theo: python3 tools/calibrate.py --slider')
finally:
    rb.b.sucker(False)
    rb.park()
