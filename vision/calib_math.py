#!/usr/bin/env python3
# Phần tính toán của bước hiệu chỉnh camera (tách riêng để test được trên laptop).
import math

import numpy as np

from board.geometry import BoardGeometry  # noqa: F401  (gợi ý kiểu)
from vision import board_detect
from vision.world import apply_h, fit_h, fit_similarity


def solve_pose(img, pairs, geom, red_hint=None, z_press=0.5):
    """pairs: [((x_px, y_px) tâm quân trong ảnh, (x, y, z) robot khi đầu hút chạm mặt quân)].
    Quân phải đặt ĐÚNG giữa các giao điểm của bàn cờ, bàn cờ nằm trong ảnh.
    Trả về (pose_dict, report_dict)."""
    if len(pairs) < 4:
        raise ValueError('Cần ít nhất 4 quân đã chạm, mới có %d' % len(pairs))
    img_pts = np.array([p[0] for p in pairs], np.float64)
    rob = np.array([p[1] for p in pairs], np.float64)
    H_top, rms_top, _ = fit_h(img_pts, rob[:, :2], ransac=0)          # bình phương tối thiểu trên MỌI điểm
    if len(pairs) < 8:
        # Ít điểm, lại dồn ở vùng với tới: thành phần phối cảnh của homography (8 bậc tự do) bị khớp theo sai số
        # chạm, ra ngoài vùng đó lệch 10-20 mm. Camera nhìn gần như thẳng xuống -> dùng affine (6 bậc), ổn định hơn.
        A = np.hstack([img_pts, np.ones((len(img_pts), 1))])
        sol, _, _, _ = np.linalg.lstsq(A, rob[:, :2], rcond=None)
        H_top = np.vstack([sol.T, [0.0, 0.0, 1.0]])
        rms_top = float(np.sqrt(np.mean(np.sum((A.dot(sol) - rob[:, :2]) ** 2, axis=1))))
    res = [float(np.hypot(*(np.array(apply_h(H_top, *q)) - rob[i, :2]))) for i, q in enumerate(img_pts)]
    rep = {'n': len(pairs), 'rms_top_mm': rms_top, 'per_point_mm': [round(v, 1) for v in res]}
    zs = rob[:, 2]
    rep['z_touch_median'], rep['z_touch_spread'] = float(np.median(zs)), float(np.ptp(zs))
    z_pick = float(np.median(zs)) - z_press
    pose = {'H_top': H_top.tolist(),
            'pairs': [[float(p[0][0]), float(p[0][1]), float(p[1][0]), float(p[1][1]), float(p[1][2])] for p in pairs]}
    h, w = img.shape[:2]
    fix = board_detect.locate(img, geom, red_hint=red_hint or (w / 2.0, float(h)))
    if fix is None:
        rep['board'] = 'KHÔNG thấy bàn cờ -> dùng H_top cho cả mặt bàn (lệch thêm vài mm ở mép ảnh)'
        pose['H_table'] = H_top.tolist()
        return pose, rep, z_pick
    # mỗi quân -> giao điểm gần nhất (trong ảnh)
    sq_mm, used = [], []
    for (x, y), (rx, ry, rz) in pairs:
        k = min(fix.pts_px, key=lambda kk: math.hypot(fix.pts_px[kk][0] - x, fix.pts_px[kk][1] - y))
        sq_mm.append(geom.square_mm(*k))
        used.append(k)
    if len(set(used)) < len(used):
        raise ValueError('Hai quân hiệu chỉnh rơi vào cùng một giao điểm: đặt quân đúng giữa giao điểm, cách xa nhau')
    M, rms_b, scale = fit_similarity(sq_mm, rob[:, :2])
    rep['board_fit_rms_mm'] = rms_b
    rep['board_scale'] = scale                       # ~1.0 nếu bàn cờ đúng kích thước config
    if not (0.85 <= scale <= 1.15) or rms_b > 6.0:
        # Nhận bàn cờ trên ảnh sai (hoặc quân không đúng giao điểm): KHÔNG dùng, lấy H_top cho cả mặt bàn.
        # Chênh lệch giữa mặt quân và mặt bàn chỉ vài mm, tốt hơn nhiều so với một H_table sai.
        rep['board'] = ('nhận bàn cờ không khớp (scale %.2f, rms %.1f mm) -> dùng H_top cho cả mặt bàn'
                        % (scale, rms_b))
        pose['H_table'] = H_top.tolist()
        return pose, rep, z_pick
    H_table = M.dot(fix.Hinv)
    pose['H_table'] = H_table.tolist()
    # chênh lệch hai mặt phẳng ở tâm và góc ảnh (mm) - để báo cáo, kỳ vọng 0..5 mm
    diffs = []
    for x, y in ((w / 2, h / 2), (0, 0), (w, 0), (0, h), (w, h)):
        a = np.array(apply_h(H_top, x, y))
        b = np.array(apply_h(H_table, x, y))
        diffs.append(float(np.hypot(*(a - b))))
    rep['top_vs_table_mm'] = [round(d, 1) for d in diffs]
    if max(diffs) > 8.0:
        rep['CANH_BAO'] = 'mặt quân và mặt bàn lệch > 8 mm ở góc ảnh: kiểm tra lại quân có nằm đúng giao điểm không'
    return pose, rep, z_pick


def slider_vector(p0, p1, ds, tol=4.0):
    """p0, p1: toạ độ robot (x, y) của cùng các quân trước/sau khi trượt ds bước. Tìm tịnh tiến chung t (ghép
    không cần biết thứ tự), trả về (vec mm/bước, số quân khớp). Quan hệ: robot1 - robot0 = -vec * ds."""
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    best = (0, None)
    for a in p0:
        for b in p1:
            t = b - a
            moved = p0 + t
            d = np.hypot(*(moved[:, None, :] - p1[None, :, :]).transpose(2, 0, 1))
            n = int((d.min(axis=1) < tol).sum())
            if n > best[0]:
                best = (n, t)
    n, t = best
    if t is None or n < 3:
        raise ValueError('Không ghép được quân giữa 2 lần chụp (cần >= 3 quân thấy ở cả hai)')
    moved = p0 + t
    d = np.hypot(*(moved[:, None, :] - p1[None, :, :]).transpose(2, 0, 1))
    i_ok = np.nonzero(d.min(axis=1) < tol)[0]
    t = np.mean([p1[int(np.argmin(d[i]))] - p0[i] for i in i_ok], axis=0)
    return (-t / float(ds)).tolist(), int(len(i_ok))


def fit_view(pairs, s_view, vec0, min_ds=300.0, fit_slider=False):
    """Hiệu chỉnh từ các điểm chạm ở NHIỀU vị trí trượt. pairs: [(px, py, rx, ry, rz, s)].
    Mô hình: robot(khi trượt s) = H(ảnh chụp ở s_view) + vec * (s_view - s).
    Ước lượng xen kẽ H (affine nếu < 8 điểm, homography nếu >= 8) và vec (nếu các điểm trải đủ các vị trí trượt).
    Trả về (H, vec, rms, sai số từng điểm, kiểu mô hình)."""
    P = np.array([[p[0], p[1]] for p in pairs], np.float64)
    R = np.array([[p[2], p[3]] for p in pairs], np.float64)
    ds = np.array([s_view - p[5] for p in pairs], np.float64)
    vec = np.array(vec0, np.float64)
    use_h = len(pairs) >= 8
    # Mặc định GIỮ vec: vị trí trượt thường đi kèm vị trí quân (quân xa -> trượt nhiều) nên vec và tỉ lệ của H
    # lẫn vào nhau, ước lượng chung không tin được. vec đo riêng bằng chạm 1 quân ở 2 vị trí trượt.
    fit_vec = fit_slider and float(np.sqrt(np.mean((ds - ds.mean()) ** 2))) >= min_ds
    A1 = np.hstack([P, np.ones((len(P), 1))])
    for _ in range(20):
        adj = R - np.outer(ds, vec)
        if use_h:
            H, _, _ = fit_h(P, adj, ransac=0)
            pred = np.array([apply_h(H, *q) for q in P])
        else:
            sol = np.linalg.lstsq(A1, adj, rcond=None)[0]
            H = np.vstack([sol.T, [0.0, 0.0, 1.0]])
            pred = A1.dot(sol)
        if not fit_vec:
            break
        res = R - pred
        dd = ds - ds.mean()
        vec = np.array([np.sum((res[:, k] - res[:, k].mean()) * dd) / np.sum(dd ** 2) for k in (0, 1)]) + vec * 0
        vec = vec if np.all(np.isfinite(vec)) else np.array(vec0, np.float64)
    adj = R - np.outer(ds, vec)
    pred = np.array([apply_h(H, *q) for q in P])
    err = np.hypot(*(pred - adj).T)
    return H, vec.tolist(), float(np.sqrt(np.mean(err ** 2))), [round(float(e), 1) for e in err], \
        ('homography' if use_h else 'affine') + (' + vec' if fit_vec else '')
