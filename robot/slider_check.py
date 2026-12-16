#!/usr/bin/env python3
# KIỂM TRA TRƯỢT bằng camera. Thanh trượt chạy vòng hở (không có encoder): đôi khi lệnh trượt bị mất (hay gặp khi đi
# lùi) -> bộ đếm rb.s sai, gắp lệch cả chục mm. Cách đo: sau khi trượt, đưa tay về TƯ THẾ CHỤP (cùng tay, chỉ khác
# thanh trượt), nắn ảnh về mặt phẳng bàn (mm, theo H_top của view) rồi so với ảnh gốc chụp ở vị trí trượt của view:
# hai ảnh nắn lệch nhau đúng -vec * (s_thật - s_view) mm -> suy ra s_thật.
# So CẢ ẢNH (chữ trên quân, chữ trên bàn, mép bàn...) chứ không chỉ tâm quân: lưới bàn cờ lặp lại mỗi ô (~35 mm),
# mà trượt hụt thường ~30 mm, so tâm quân dễ khớp nhầm sang ô bên cạnh. Kết quả không chắc chắn -> coi như lệch:
# về HOME (công tắc = mốc tuyệt đối) rồi trượt lại, an toàn hơn đoán.
import cv2
import numpy as np


class SliderCheck(object):
    def __init__(self, cam, view, pose, vec, log=print, tol_steps=60, search_mm=80.0, res_mm=1.0, img_shape=(480, 640)):
        self.cam, self.view, self.log = cam, view, log
        self.Ht = np.array(pose['H_top'], np.float64)
        self.vec = np.array(vec, np.float64)
        self.s_ref = int(view.get('slider', 0))
        self.tol_steps = int(tol_steps)
        self.search = float(search_mm)
        self.res = float(res_mm)
        self.ref = None
        self.busy = False
        self.retries = 3
        self._setup(img_shape)

    # ------------------------------------------------------------------ nắn ảnh về mm
    def _setup(self, shape):
        h, w = shape[:2]
        c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
        q = cv2.perspectiveTransform(c.reshape(-1, 1, 2), self.Ht).reshape(-1, 2)
        self.x0, self.y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        self.size = (int(np.ceil((x1 - self.x0) / self.res)), int(np.ceil((y1 - self.y0) / self.res)))
        S = np.array([[1 / self.res, 0, -self.x0 / self.res], [0, 1 / self.res, -self.y0 / self.res], [0, 0, 1]])
        self.M = S.dot(self.Ht)
        self.shape = shape[:2]
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), self.M, self.size, flags=cv2.INTER_NEAREST)
        self.mask = cv2.erode(mask, np.ones((9, 9), np.uint8))           # vùng camera thấy (bỏ mép)

    def _rect(self, img):
        if img.shape[:2] != self.shape:
            self._setup(img.shape)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        g = cv2.GaussianBlur(g, (3, 3), 0)
        r = cv2.warpPerspective(g, self.M, self.size, flags=cv2.INTER_LINEAR).astype(np.float32)
        r[self.mask == 0] = float(r[self.mask > 0].mean())                # ngoài khung camera: xám trung bình
        return r

    def set_ref(self, img):
        self.ref = self._rect(img)

    # ------------------------------------------------------------------ đo
    def shift_mm(self, img, t_exp):
        """Dịch chuyển t (mm, hệ robot) của nội dung ảnh img so với ảnh gốc: điểm ở q trong gốc nằm ở q + t.
        Trả về (t, độ khớp 0..1, chắc_chắn)."""
        cur = self._rect(img)
        H, W = cur.shape
        ys, xs = np.nonzero(self.mask)
        fx0, fx1, fy0, fy1 = xs.min(), xs.max(), ys.min(), ys.max()
        tw, th = int(0.45 * (fx1 - fx0)), int(0.55 * (fy1 - fy0))          # mẫu = một khối giữa ảnh hiện tại
        e = np.array(t_exp, np.float64) / self.res
        cx, cy = (fx0 + fx1) / 2.0 + e[0], (fy0 + fy1) / 2.0 + e[1]        # đặt mẫu để vùng tương ứng ở ảnh gốc
        cx = int(np.clip(cx, fx0 + tw / 2 + 1, fx1 - tw / 2 - 1))          # nằm giữa khung (đủ chỗ dò)
        cy = int(np.clip(cy, fy0 + th / 2 + 1, fy1 - th / 2 - 1))
        tx0, ty0 = cx - tw // 2, cy - th // 2
        tmpl = cur[ty0:ty0 + th, tx0:tx0 + tw]
        s = int(self.search / self.res)
        sx0, sy0 = int(round(tx0 - e[0])) - s, int(round(ty0 - e[1])) - s   # vùng dò trong ảnh gốc
        pad = s + max(tw, th)
        refp = cv2.copyMakeBorder(self.ref, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                  value=float(self.ref.mean()))
        area = refp[sy0 + pad:sy0 + pad + th + 2 * s, sx0 + pad:sx0 + pad + tw + 2 * s]
        res = cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        # đỉnh thứ hai (cách đỉnh chính > 12 mm): gần bằng đỉnh chính -> lưới lặp, không chắc
        r2 = res.copy()
        k = int(12 / self.res)
        cv2.rectangle(r2, (loc[0] - k, loc[1] - k), (loc[0] + k, loc[1] + k), -1.0, -1)
        second = float(r2.max()) if r2.size else -1.0
        qx, qy = sx0 + loc[0], sy0 + loc[1]                              # vị trí mẫu trong ảnh gốc
        t = np.array([tx0 - qx, ty0 - qy], np.float64) * self.res
        # ảnh thật: tay về tư thế chụp không lặp lại tuyệt đối, ánh sáng đổi -> độ khớp chỉ ~0.4-0.5 dù đúng.
        # Tin được khi đỉnh chính nổi rõ hơn đỉnh thứ hai.
        sure = best >= 0.25 and (second < 0.8 * best or best - second > 0.1)
        return t, float(best), bool(sure), float(second)

    def measure(self, rb, s_cmd):
        """Đưa tay tới tư thế chụp (KHÔNG trượt), chụp, trả về (s đo được, độ khớp, chắc_chắn)."""
        rb.lift(max(rb.z_safe, rb.s_min_z))
        rb.goto(tuple(self.view['arm']))
        rb.b.sleep(0.4)
        img = self.cam.grab(self.view.get('name'))
        t, score, sure, second = self.shift_mm(img, -self.vec * (s_cmd - self.s_ref))
        s_meas = self.s_ref - float(t.dot(self.vec)) / float(self.vec.dot(self.vec))   # t = -vec * (s - s_ref)
        return int(round(s_meas)), score, sure, second

    def __call__(self, rb):
        """Đo sau khi trượt; lệch thì TRƯỢT LẠI rồi đo lại, tối đa self.retries lần:
        hụt (chưa tới) -> trượt tiến thêm đúng phần thiếu; vượt / không chắc -> về HOME rồi trượt tiến tới đích."""
        if self.busy or self.ref is None:
            return
        self.busy = True
        try:
            target = rb.s
            for attempt in range(self.retries + 1):
                s_meas, score, sure, second = self.measure(rb, target)
                err = s_meas - target
                self.log('  Kiểm tra trượt: lệnh %d, đo được %d (lệch %+d bước = %.1f mm, độ khớp %.2f / %.2f%s)' % (
                    target, s_meas, err, err * float(np.hypot(*self.vec)), score, second,
                    '' if sure else ', KHÔNG CHẮC'))
                if sure and abs(err) <= self.tol_steps:
                    if attempt:
                        self.log('  -> đã đúng vị trí sau %d lần trượt lại' % attempt)
                    return
                if attempt == self.retries:
                    break
                rb.lift(max(rb.z_safe, rb.s_min_z))
                if sure and err < 0 and attempt == 0:
                    self.log('  Trượt HỤT %d bước -> trượt tiến thêm %d bước (lần %d)' % (-err, -err, attempt + 1))
                    if not rb.s_enabled:
                        rb.b.slider_enable()
                        rb.s_enabled = True
                    rb.b.slider_step(-err)
                    rb.b.sleep(-err / rb.s_speed + 1.0)
                else:
                    self.log('  %s -> về HOME rồi trượt lại tới %d (lần %d)' % (
                        'Trượt VƯỢT / vẫn lệch' if sure else 'Không chắc vị trí', target, attempt + 1))
                    rb.home_slider()
                    rb.b.sleep(1.0)
                    rb.slide_to(target, check=False)
                    rb.b.sleep(0.5)
            if not sure:
                self.log('  Vẫn không chắc sau %d lần (ảnh ít chi tiết?): tiếp tục với vị trí đã trượt lại.' % self.retries)
                return
            from robot.motion import MoveError
            raise MoveError('Thanh trượt vẫn lệch %+d bước sau %d lần trượt lại: kiểm tra dây curoa / nguồn '
                            'thanh trượt' % (err, self.retries))
        finally:
            self.busy = False


def attach(rb, cam, cfg, cal, view, img, log=print):
    """Bật kiểm tra trượt cho rb, ảnh gốc img chụp ở view (đúng vị trí trượt của view). Trả về SliderCheck/None."""
    sl = cfg.get('slider', {})
    if not rb.use_slider or not sl.get('check', True):
        return None
    pose = cal.pose_for(view['arm'])
    if pose is None:
        return None
    vec = cal.slider_vec if any(cal.slider_vec) else rb.vec
    if abs(vec[0]) + abs(vec[1]) < 1e-6:
        return None
    ck = SliderCheck(cam, view, pose, vec, log=log, tol_steps=int(sl.get('check_tol_steps', 60)),
                     img_shape=img.shape)
    ck.retries = int(sl.get('check_retries', 3))
    ck.set_ref(img)
    rb.after_slide = ck
    log('Kiểm tra trượt: BẬT (sau mỗi lần trượt lên tư thế chụp để đo, ngưỡng %d bước)' % ck.tol_steps)
    return ck
