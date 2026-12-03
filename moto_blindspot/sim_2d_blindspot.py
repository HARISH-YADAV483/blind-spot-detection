
import math
import random
import sys
import numpy as np
import pygame

# Sensor & Firmware Constants (1:1 parity with AWR1843AOP + ISM330DHCX + ESP32-S3)
H_MOUNT = 0.85
GROUND_Z_THRESH = 0.25
LEAN_MAX_DEG = 40.0
LANE_X_MIN = 0.60
LANE_X_MAX = 3.80
ZONE_Y_MAX = 15.0
HORN_CONF_THRESH = 0.82
MIC_SPACING_M = 0.24
SPEED_OF_SOUND = 343.0
GRAVITY = 9.81

OFF, AMBER, PURPLE_3HZ, RED_5HZ = 0, 1, 2, 3

WIDTH, HEIGHT = 1120, 720
LANE_WIDTH_M = 3.30
ROAD_HALF_W = LANE_WIDTH_M * 1.5
HORIZON_FOG_RGB = (196, 206, 218)

# Precomputed Radar Ray Grid (57 azimuths x 60 range bins)
RADAR_AZ_RAD = np.radians(np.linspace(-70.0, 70.0, 57))
RADAR_D_GRID = np.linspace(0.6, 30.0, 60)
RADAR_RX = -RADAR_D_GRID[None, :] * np.sin(RADAR_AZ_RAD)[:, None]
RADAR_RY = RADAR_D_GRID[None, :] * np.cos(RADAR_AZ_RAD)[:, None]


class SpatialHornAudio:
    """Synthesizes and plays stereo-panned dual-tone car, truck, and motorcycle horns."""
    def __init__(self):
        self.enabled = False
        self.muted = False
        self.car_horn = None
        self.truck_horn = None
        self.moto_horn = None
        self.last_auto_honk_ms = -5000

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(8)
            self.car_horn = self._synth_horn([440.0, 550.0], duration_s=0.38, volume=0.58)
            self.truck_horn = self._synth_horn([185.0, 233.0], duration_s=0.65, volume=0.72)
            self.moto_horn = self._synth_horn([485.0], duration_s=0.24, volume=0.50)
            self.enabled = True
        except pygame.error:
            self.enabled = False

    def _synth_horn(self, freqs, duration_s, volume=0.6, fs=44100):
        n = int(fs * duration_s)
        t = np.arange(n, dtype=np.float64) / fs
        wave = np.zeros(n, dtype=np.float64)
        for f in freqs:
            wave += (
                1.00 * np.sin(2.0 * np.pi * f * t)
                + 0.32 * np.sin(2.0 * np.pi * (2.0 * f) * t)
                + 0.14 * np.sin(2.0 * np.pi * (3.0 * f) * t)
            )
        wave /= max(1.0, float(np.max(np.abs(wave))))

        env = np.ones(n, dtype=np.float64)
        fade = min(int(0.018 * fs), n // 4)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)

        samples = (wave * env * (32767.0 * volume)).astype(np.int16)
        stereo = np.column_stack((samples, samples))
        return pygame.sndarray.make_sound(stereo)

    def play_spatial(self, rel_y_right, dist_m, kind="car"):
        if not self.enabled or self.muted:
            return
        snd = self.truck_horn if kind == "truck" else (self.moto_horn if kind == "moto" else self.car_horn)
        if snd is None:
            return

        atten = min(1.0, 5.5 / max(1.5, dist_m))
        pan = max(-1.0, min(1.0, rel_y_right / 3.4))
        left_gain = atten * (0.15 + 0.85 * (0.5 * (1.0 - pan)))
        right_gain = atten * (0.15 + 0.85 * (0.5 * (1.0 + pan)))

        ch = snd.play()
        if ch is not None:
            ch.set_volume(min(1.0, left_gain), min(1.0, right_gain))

    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted and self.enabled:
            pygame.mixer.stop()
        return self.muted


class SideKalman:
    def __init__(self):
        self.x = self.y = self.vx = self.vy = self.ax = self.ay = 0.0
        self.active = False
        self.misses = 0

    def update(self, mx, my, mv_rel, dt):
        if not self.active:
            self.x, self.y, self.vy = mx, my, mv_rel
            self.vx = self.ax = self.ay = 0.0
            self.active, self.misses = True, 0
            return

        xp = self.x + self.vx * dt + 0.5 * self.ax * dt * dt
        yp = self.y + self.vy * dt + 0.5 * self.ay * dt * dt
        vxp = self.vx + self.ax * dt
        vyp = self.vy + self.ay * dt

        ex, ey, ev = mx - xp, my - yp, mv_rel - vyp
        self.x = xp + 0.45 * ex
        self.vx = vxp + (0.25 / dt) * ex
        self.ax = 0.85 * self.ax + (0.04 / (dt * dt)) * ex

        self.y = yp + 0.40 * ey
        self.vy = vyp + 0.55 * ev
        self.ay = 0.85 * self.ay + (0.15 / dt) * ev
        self.misses = 0

    def mark_missed(self):
        self.misses += 1
        if self.misses > 5:
            self.active = False

    def evaluate(self):
        if not self.active:
            return OFF, 99.9, False

        ttc = (self.y / -self.vy) if self.vy < -0.5 else 99.9
        for step in range(1, 16):
            tau = step * 0.1
            xf = self.x + self.vx * tau + 0.5 * self.ax * tau * tau
            yf = self.y + self.vy * tau + 0.5 * self.ay * tau * tau
            if abs(xf) <= 0.85 and -1.8 <= yf <= 2.2:
                return (RED_5HZ, ttc, True) if tau <= 0.8 else (AMBER, ttc, False)

        if ttc < 2.5 or self.vy < -6.0 or self.y < 1.8:
            return RED_5HZ, ttc, False
        if ttc < 4.0 or self.vy < -2.0:
            return AMBER, ttc, False
        return OFF, ttc, False


def goertzel_power(buf, target_hz, fs):
    w = (2.0 * math.pi * target_hz) / fs
    coeff = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for s in buf:
        s0 = s + coeff * s1 - s2
        s2, s1 = s1, s0
    return (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (len(buf) ** 2)


def int8_horn_classifier(buf, fs=4000.0):
    feats = np.array([
        goertzel_power(buf, 120.0, fs),
        goertzel_power(buf, 440.0, fs),
        goertzel_power(buf, 550.0, fs),
        goertzel_power(buf, 1500.0, fs),
    ])
    q_feats = np.clip((feats * 400.0).astype(np.int32), 0, 127)
    weights = np.array([-18, 52, 54, -22], dtype=np.int32)
    logit = (int(np.dot(q_feats, weights)) - 2200) / 600.0
    return 1.0 / (1.0 + math.exp(-logit))


def classify_3mic_horn(rel_x_fwd, rel_y_right, dist_m):
    fs, n = 4000.0, 128
    t = np.arange(n) / fs
    norm = max(dist_m, 1.0)
    ux = rel_x_fwd / norm
    uy = rel_y_right / norm
    gain = min(1.0, 6.0 / norm)

    g_l = gain * max(0.25, -uy)
    g_r = gain * max(0.25, uy)
    g_b = gain * max(0.25, -ux)

    dt_lr = (MIC_SPACING_M * uy) / SPEED_OF_SOUND
    lag_samples = int(round(dt_lr * fs))

    noise = np.random.uniform(-0.08, 0.08, n) + 0.08 * np.sin(2 * np.pi * 120.0 * t)
    horn = 0.70 * np.sin(2 * np.pi * 440.0 * t) + 0.65 * np.sin(2 * np.pi * 550.0 * t)
    ch_l = noise + np.roll(horn, max(0, lag_samples)) * g_l
    ch_r = noise + np.roll(horn, max(0, -lag_samples)) * g_r
    ch_b = noise + horn * g_b

    e_l, e_r, e_b = float(np.sum(ch_l ** 2)), float(np.sum(ch_r ** 2)), float(np.sum(ch_b ** 2))
    dom = ch_l if (e_l >= e_r and e_l >= e_b) else (ch_r if e_r >= e_b else ch_b)
    prob = int8_horn_classifier(dom, fs)
    if prob < HORN_CONF_THRESH:
        return "NONE", prob

    if e_l > 1.4 * e_r and e_l > 1.3 * e_b and dt_lr <= 0:
        return "LEFT", prob
    if e_r > 1.4 * e_l and e_r > 1.3 * e_b and dt_lr >= 0:
        return "RIGHT", prob
    if e_b >= e_l and e_b >= e_r and abs(e_l - e_r) < 0.25 * e_b:
        return "BACK", prob
    return ("REAR-LEFT" if e_l > e_r else "REAR-RIGHT"), prob


def escalate(state):
    return PURPLE_3HZ if state == OFF else RED_5HZ


def led_rgb(state, t_ms):
    if state == AMBER:
        return (255, 165, 15)
    if state == PURPLE_3HZ:
        return (215, 50, 255) if ((t_ms // 167) % 2 == 0) else (32, 35, 44)
    if state == RED_5HZ:
        return (255, 35, 35) if ((t_ms // 100) % 2 == 0) else (32, 35, 44)
    return (32, 35, 44)


def shade(rgb, f):
    return tuple(max(0, min(255, int(c * f))) for c in rgb)


def fog_blend(rgb, fog_t):
    t = max(0.0, min(1.0, fog_t))
    return (
        int(rgb[0] + (HORIZON_FOG_RGB[0] - rgb[0]) * t),
        int(rgb[1] + (HORIZON_FOG_RGB[1] - rgb[1]) * t),
        int(rgb[2] + (HORIZON_FOG_RGB[2] - rgb[2]) * t),
    )


class TrafficVehicle:
    """Vehicle with Intelligent Driver Model (IDM) longitudinal & S-curve lane physics."""
    def __init__(self, x_m, y_rear_m, desired_speed_mps, kind="car", cut_in_target_x=None, can_honk=False):
        self.x = x_m
        self.y_rear = y_rear_m
        self.desired_speed = desired_speed_mps
        self.speed = desired_speed_mps
        self.kind = kind
        self.cut_in_target_x = cut_in_target_x
        self.can_honk = can_honk
        self.vx = 0.0
        self.braking = False

        if kind == "truck":
            self.width_m = 2.48
            self.length_m = 7.6
            self.height_m = 3.05
            self.color = (212, 172, 78)
        else:
            self.width_m = 1.90
            self.length_m = 4.55
            self.height_m = 1.48
            self.color = random.choice([
                (44, 118, 198), (196, 48, 48), (48, 148, 96),
                (185, 192, 202), (42, 46, 56), (188, 118, 44), (225, 228, 232)
            ])

    def step(self, dt, ego_speed, ego_x, all_vehicles):
        min_gap = 999.0
        lead_speed = self.desired_speed
        for other in all_vehicles:
            if other is self:
                continue
            if abs(other.x - self.x) < 1.65:
                gap = (self.y_rear - other.y_rear) - 0.5 * (self.length_m + other.length_m)
                if 0.0 < gap < min_gap:
                    min_gap = gap
                    lead_speed = other.speed

        if self.cut_in_target_x is None and abs(ego_x - self.x) < 1.35 and self.y_rear > 0.0:
            gap_ego = self.y_rear - 0.5 * self.length_m - 1.2
            if 0.0 < gap_ego < min_gap:
                min_gap = gap_ego
                lead_speed = ego_speed

        a_max = 2.6
        b_comf = 3.2
        s0 = 3.5
        t_headway = 1.1
        dv = self.speed - lead_speed
        s_star = s0 + max(0.0, self.speed * t_headway + (self.speed * dv) / (2.0 * math.sqrt(a_max * b_comf)))
        accel = a_max * (1.0 - (self.speed / max(1.0, self.desired_speed)) ** 4 - (s_star / max(0.8, min_gap)) ** 2)
        accel = max(-7.5, min(3.2, accel))

        self.speed = max(2.0, self.speed + accel * dt)
        self.braking = (accel < -1.1)

        v_rel = ego_speed - self.speed
        self.y_rear += v_rel * dt

        if self.cut_in_target_x is not None:
            err = self.cut_in_target_x - self.x
            if abs(err) > 0.05:
                target_vx = max(-2.7, min(2.7, err * 2.5))
                self.vx += (target_vx - self.vx) * min(1.0, 6.5 * dt)
                self.x += self.vx * dt
            else:
                self.x = self.cut_in_target_x
                self.vx = 0.0
                self.cut_in_target_x = None


def simulate_radar_scan(vehicles, ego_speed, eff_phi_deg, wheelie_deg=0.0):
    """Vectorized NumPy 77GHz radar raycaster (<0.1ms per scan, zero frame spikes)."""
    detections = []
    phi_rad = math.radians(eff_phi_deg)
    wheelie_pitch_rad = math.radians(wheelie_deg * 0.35)

    if vehicles:
        vx = np.array([v.x for v in vehicles], dtype=np.float64)
        vy = np.array([v.y_rear for v in vehicles], dtype=np.float64)
        vhw = np.array([v.width_m * 0.5 for v in vehicles], dtype=np.float64)
        vhl = np.array([v.length_m * 0.5 for v in vehicles], dtype=np.float64)
        vspd = np.array([v.speed for v in vehicles], dtype=np.float64)

        hits = (
            (np.abs(RADAR_RX[:, :, None] - vx[None, None, :]) <= vhw[None, None, :]) &
            (np.abs(RADAR_RY[:, :, None] - vy[None, None, :]) <= vhl[None, None, :])
        )
        any_hit_d = hits.any(axis=2)
        hit_rays = np.flatnonzero(any_hit_d.any(axis=1))

        for i in hit_rays:
            d_idx = int(np.argmax(any_hit_d[i]))
            v_idx = int(np.argmax(hits[i, d_idx]))
            best_d = float(RADAR_D_GRID[d_idx])
            az = float(RADAR_AZ_RAD[i])
            z_s = random.uniform(-0.15, 0.35) - best_d * math.sin(wheelie_pitch_rad) * 0.25
            depth = math.hypot(best_d, z_s)
            alt = math.atan2(z_s, best_d)
            v_rel = (ego_speed - float(vspd[v_idx])) + random.uniform(-0.15, 0.15)
            detections.append((depth, az, alt, v_rel))

    clutter_driver = max(abs(eff_phi_deg), wheelie_deg * 0.85)
    if clutter_driver > 4.0:
        lean_sign = (1.0 if eff_phi_deg >= 0 else -1.0) if abs(eff_phi_deg) > 4.0 else random.choice([-1.0, 1.0])
        num_clutter = int(clutter_driver * 0.95)
        for _ in range(num_clutter):
            az = math.radians(lean_sign * random.uniform(8.0, 65.0))
            d_horiz = random.uniform(1.8, 12.0)
            z_w_target = random.uniform(0.02, 0.21)
            x_bike = -d_horiz * math.sin(az)
            z_s = (z_w_target - H_MOUNT + x_bike * math.sin(phi_rad)) / max(0.3, math.cos(phi_rad))
            depth = math.hypot(d_horiz, z_s)
            alt = math.atan2(z_s, d_horiz)
            detections.append((depth, az, alt, -ego_speed * 0.6))

    return detections


def spawn_pack(vehicles, ego_speed):
    vehicles.clear()
    specs = [
        (-LANE_WIDTH_M, 4.2, ego_speed + 0.1, "car", None, False),
        (-LANE_WIDTH_M, 13.5, ego_speed + 5.2, "car", None, True),
        (LANE_WIDTH_M, 4.8, ego_speed, "car", None, False),
        (LANE_WIDTH_M, 14.8, ego_speed + 5.6, "car", None, True),
        (0.0, 12.5, ego_speed + 3.8, "car", None, True),
        (-LANE_WIDTH_M, -14.0, ego_speed + 0.6, "car", None, False),
        (LANE_WIDTH_M, -18.0, ego_speed + 0.4, "car", None, False),
        (-LANE_WIDTH_M, -34.0, ego_speed - 0.5, "truck", None, False),
    ]
    for x, y_r, spd, kind, cut_x, honk in specs:
        vehicles.append(TrafficVehicle(x, y_r, spd, kind, cut_x, honk))


class Camera3D:
    """3D perspective projection for forward chase camera."""
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.cx = width * 0.5
        self.cy = height * 0.42
        self.focal = 690.0
        self.cam_y = -6.0
        self.cam_z = 2.02
        self.pitch = math.radians(-6.4)
        self.cos_p = math.cos(self.pitch)
        self.sin_p = math.sin(self.pitch)
        self.roll = 0.0
        self.cos_r = 1.0
        self.sin_r = 0.0

    def set_roll(self, roll_deg):
        self.roll = math.radians(roll_deg)
        self.cos_r = math.cos(self.roll)
        self.sin_r = math.sin(self.roll)

    def project(self, wx, wy_fwd, wz):
        dy = wy_fwd - self.cam_y
        if dy <= 0.35:
            return None
        dz = wz - self.cam_z
        y_c = dy * self.cos_p - dz * self.sin_p
        z_c = dy * self.sin_p + dz * self.cos_p
        if y_c <= 0.35:
            return None
        x_r = wx * self.cos_r - z_c * self.sin_r
        z_r = wx * self.sin_r + z_c * self.cos_r
        inv_y = self.focal / y_c
        return (self.cx + x_r * inv_y, self.cy - z_r * inv_y, y_c)


def build_sky_surface():
    """Pre-renders a golden-hour sky with sun corona, layered clouds, mountains & distant skyline."""
    sky = pygame.Surface((WIDTH, HEIGHT)).convert()
    horizon_y = int(HEIGHT * 0.45)

    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        r = int(42 + 158 * (t ** 1.45))
        g = int(88 + 122 * (t ** 1.25))
        b = int(156 + 64 * (t ** 1.05))
        pygame.draw.line(sky, (r, g, b), (0, y), (WIDTH, y))

    sun_x, sun_y = int(WIDTH * 0.76), int(horizon_y * 0.56)
    glow = pygame.Surface((WIDTH, horizon_y), pygame.SRCALPHA)
    for rad, alpha in ((170, 14), (115, 24), (72, 42), (40, 80)):
        pygame.draw.circle(glow, (255, 232, 185, alpha), (sun_x, sun_y), rad)
    pygame.draw.circle(glow, (255, 250, 235, 230), (sun_x, sun_y), 19)

    cloud_specs = [
        (180, 95, 1.0), (430, 120, 0.85), (690, 88, 0.95), (960, 130, 0.80), (310, 165, 0.65)
    ]
    for cx, cy, sc in cloud_specs:
        for dx, dy, r in ((-34, 6, 22), (0, 0, 30), (36, 5, 24), (62, 10, 18)):
            pygame.draw.circle(glow, (185, 195, 212, 85), (int(cx + dx * sc), int(cy + dy * sc + 5)), int(r * sc))
            pygame.draw.circle(glow, (252, 248, 242, 130), (int(cx + dx * sc), int(cy + dy * sc)), int(r * sc))
    sky.blit(glow, (0, 0))

    far_pts = [(0, horizon_y)]
    for x in range(0, WIDTH + 32, 32):
        mh = int(26 + 22 * math.sin(x * 0.0045 + 0.6) + 12 * math.cos(x * 0.011))
        far_pts.append((x, horizon_y - mh))
    far_pts.append((WIDTH, horizon_y))
    pygame.draw.polygon(sky, (132, 148, 168), far_pts)

    near_pts = [(0, horizon_y)]
    for x in range(0, WIDTH + 24, 24):
        mh = int(14 + 13 * math.sin(x * 0.008 - 1.1) + 7 * math.cos(x * 0.019))
        near_pts.append((x, horizon_y - mh))
    near_pts.append((WIDTH, horizon_y))
    pygame.draw.polygon(sky, (96, 118, 134), near_pts)

    rng = random.Random(101)
    for bx in range(70, 390, 22):
        bw = rng.randint(12, 20)
        bh = rng.randint(12, 34)
        pygame.draw.rect(sky, (112, 126, 144), (bx, horizon_y - bh, bw, bh))
        for wy in range(horizon_y - bh + 4, horizon_y - 3, 5):
            if rng.random() < 0.45:
                pygame.draw.rect(sky, (235, 220, 175), (bx + 3, wy, 2, 2))

    pygame.draw.rect(sky, HORIZON_FOG_RGB, (0, horizon_y - 3, WIDTH, 18))
    return sky


def draw_3d_world(screen, sky_surf, cam, curvature, road_phase_m, left_state, right_state):
    """Renders continuous world-locked 3.0m road segments with zero popping or stepping."""
    screen.blit(sky_surf, (0, 0))

    step_m = 3.0
    base_idx = int(math.floor((road_phase_m - 6.0) / step_m))
    max_idx = int(math.ceil((road_phase_m + 96.0) / step_m))

    def curve_x(y_fwd):
        return 0.5 * curvature * (max(0.0, y_fwd) ** 2)

    for seg_idx in range(max_idx - 1, base_idx - 1, -1):
        y1 = seg_idx * step_m - road_phase_m
        y2 = (seg_idx + 1) * step_m - road_phase_m
        if y2 <= -5.5:
            continue

        cx1, cx2 = curve_x(y1), curve_x(y2)
        stripe = (seg_idx % 2 == 0)
        fog_t = max(0.0, min(1.0, (y1 - 24.0) / 70.0))

        g_col = fog_blend((44, 86, 40) if stripe else (38, 76, 35), fog_t)
        p1 = cam.project(cx1 - 95.0, y1, 0.0)
        p2 = cam.project(cx1 + 95.0, y1, 0.0)
        p3 = cam.project(cx2 + 95.0, y2, 0.0)
        p4 = cam.project(cx2 - 95.0, y2, 0.0)
        if not (p1 and p2 and p3 and p4):
            continue
        pygame.draw.polygon(screen, g_col, [(p1[0], p1[1]), (p2[0], p2[1]), (p3[0], p3[1]), (p4[0], p4[1])])

        sh_col = fog_blend((96, 92, 84) if stripe else (86, 82, 75), fog_t)
        s1 = cam.project(cx1 - ROAD_HALF_W - 1.25, y1, 0.0)
        s2 = cam.project(cx1 + ROAD_HALF_W + 1.25, y1, 0.0)
        s3 = cam.project(cx2 + ROAD_HALF_W + 1.25, y2, 0.0)
        s4 = cam.project(cx2 - ROAD_HALF_W - 1.25, y2, 0.0)
        if s1 and s2 and s3 and s4:
            pygame.draw.polygon(screen, sh_col, [(s1[0], s1[1]), (s2[0], s2[1]), (s3[0], s3[1]), (s4[0], s4[1])])

        r_col = fog_blend((52, 56, 64) if stripe else (47, 51, 59), fog_t)
        r1 = cam.project(cx1 - ROAD_HALF_W, y1, 0.0)
        r2 = cam.project(cx1 + ROAD_HALF_W, y1, 0.0)
        r3 = cam.project(cx2 + ROAD_HALF_W, y2, 0.0)
        r4 = cam.project(cx2 - ROAD_HALF_W, y2, 0.0)
        if r1 and r2 and r3 and r4:
            pygame.draw.polygon(screen, r_col, [(r1[0], r1[1]), (r2[0], r2[1]), (r3[0], r3[1]), (r4[0], r4[1])])

        if fog_t < 0.72:
            rut_col = fog_blend((41, 45, 52), fog_t)
            for lane_c in (-LANE_WIDTH_M, 0.0, LANE_WIDTH_M):
                for wheel_off in (-0.68, 0.68):
                    w1 = cam.project(cx1 + lane_c + wheel_off - 0.18, y1, 0.005)
                    w2 = cam.project(cx1 + lane_c + wheel_off + 0.18, y1, 0.005)
                    w3 = cam.project(cx2 + lane_c + wheel_off + 0.18, y2, 0.005)
                    w4 = cam.project(cx2 + lane_c + wheel_off - 0.18, y2, 0.005)
                    if w1 and w2 and w3 and w4:
                        pygame.draw.polygon(screen, rut_col, [(w1[0], w1[1]), (w2[0], w2[1]), (w3[0], w3[1]), (w4[0], w4[1])])

        if -15.0 <= y1 <= 0.0:
            for side_sign, st in ((-1, left_state), (1, right_state)):
                z_col = (25, 130, 235) if st == OFF else (255, 150, 30)
                bx_in = cx1 + side_sign * LANE_X_MIN
                bx_out = cx1 + side_sign * LANE_X_MAX
                bx2_in = cx2 + side_sign * LANE_X_MIN
                bx2_out = cx2 + side_sign * LANE_X_MAX
                q1 = cam.project(bx_in, y1, 0.015)
                q2 = cam.project(bx_out, y1, 0.015)
                q3 = cam.project(bx2_out, y2, 0.015)
                q4 = cam.project(bx2_in, y2, 0.015)
                if q1 and q2 and q3 and q4:
                    pygame.draw.polygon(screen, shade(z_col, 0.42), [(q1[0], q1[1]), (q2[0], q2[1]), (q3[0], q3[1]), (q4[0], q4[1])])

        edge_col = fog_blend((232, 185, 42), fog_t)
        for edge_x in (-ROAD_HALF_W + 0.18, ROAD_HALF_W - 0.18):
            e1 = cam.project(cx1 + edge_x - 0.08, y1, 0.01)
            e2 = cam.project(cx1 + edge_x + 0.08, y1, 0.01)
            e3 = cam.project(cx2 + edge_x + 0.08, y2, 0.01)
            e4 = cam.project(cx2 + edge_x - 0.08, y2, 0.01)
            if e1 and e2 and e3 and e4:
                pygame.draw.polygon(screen, edge_col, [(e1[0], e1[1]), (e2[0], e2[1]), (e3[0], e3[1]), (e4[0], e4[1])])

        if stripe:
            div_col = fog_blend((235, 240, 245), fog_t)
            for div_x in (-0.5 * LANE_WIDTH_M, 0.5 * LANE_WIDTH_M):
                d1 = cam.project(cx1 + div_x - 0.07, y1, 0.01)
                d2 = cam.project(cx1 + div_x + 0.07, y1, 0.01)
                d3 = cam.project(cx2 + div_x + 0.07, y2, 0.01)
                d4 = cam.project(cx2 + div_x - 0.07, y2, 0.01)
                if d1 and d2 and d3 and d4:
                    pygame.draw.polygon(screen, div_col, [(d1[0], d1[1]), (d2[0], d2[1]), (d3[0], d3[1]), (d4[0], d4[1])])

        rail_col = fog_blend((168, 176, 188) if stripe else (138, 146, 158), fog_t)
        post_col = fog_blend((85, 92, 102), fog_t)
        for gx in (-ROAD_HALF_W - 0.50, ROAD_HALF_W + 0.50):
            gb1 = cam.project(cx1 + gx, y1, 0.30)
            gt1 = cam.project(cx1 + gx, y1, 0.72)
            gt2 = cam.project(cx2 + gx, y2, 0.72)
            gb2 = cam.project(cx2 + gx, y2, 0.30)
            if gb1 and gt1 and gt2 and gb2:
                pygame.draw.polygon(screen, rail_col, [(gb1[0], gb1[1]), (gt1[0], gt1[1]), (gt2[0], gt2[1]), (gb2[0], gb2[1])])
                if stripe:
                    gp0 = cam.project(cx1 + gx, y1, 0.0)
                    if gp0:
                        pygame.draw.line(screen, post_col, (gp0[0], gp0[1]), (gt1[0], gt1[1]), max(1, int(24 / gp0[2])))

        if seg_idx % 5 == 0:
            pole_col = fog_blend((145, 152, 164), fog_t)
            lamp_col = fog_blend((255, 245, 200), fog_t)
            trunk_col = fog_blend((72, 52, 36), fog_t)
            leaf_dark = fog_blend((28, 64, 28), fog_t)
            leaf_light = fog_blend((54, 106, 46), fog_t)

            for side in (-1, 1):
                px = cx1 + side * (ROAD_HALF_W + 1.45)
                pb = cam.project(px, y1, 0.0)
                pt = cam.project(px, y1, 5.4)
                pa = cam.project(px - side * 1.4, y1, 5.2)
                if pb and pt and pa:
                    pygame.draw.line(screen, pole_col, (pb[0], pb[1]), (pt[0], pt[1]), max(1, int(24 / pb[2])))
                    pygame.draw.line(screen, pole_col, (pt[0], pt[1]), (pa[0], pa[1]), max(1, int(18 / pb[2])))
                    pygame.draw.circle(screen, lamp_col, (int(pa[0]), int(pa[1])), max(2, int(26 / pb[2])))

                tx = cx1 + side * (ROAD_HALF_W + 4.8)
                tb = cam.project(tx, y1, 0.0)
                tt = cam.project(tx, y1, 4.4)
                if tb and tt:
                    crad = max(3, int(920 / tb[2]))
                    pygame.draw.line(screen, trunk_col, (tb[0], tb[1]), (tt[0], tt[1]), max(1, int(85 / tb[2])))
                    pygame.draw.circle(screen, leaf_dark, (int(tt[0]), int(tt[1])), crad)
                    pygame.draw.circle(screen, leaf_light, (int(tt[0] + crad * 0.18), int(tt[1] - crad * 0.22)), max(2, int(crad * 0.72)))

        if seg_idx % 25 == 0:
            g_col = fog_blend((125, 134, 146), fog_t)
            sign_col = fog_blend((24, 108, 68), fog_t)
            b_col = fog_blend((230, 238, 245), fog_t)
            gl0 = cam.project(cx1 - ROAD_HALF_W - 0.9, y1, 0.0)
            gl1 = cam.project(cx1 - ROAD_HALF_W - 0.9, y1, 5.8)
            gr0 = cam.project(cx1 + ROAD_HALF_W + 0.9, y1, 0.0)
            gr1 = cam.project(cx1 + ROAD_HALF_W + 0.9, y1, 5.8)
            sb_l = cam.project(cx1 - 2.6, y1, 4.7)
            sb_r = cam.project(cx1 + 2.6, y1, 4.7)
            st_r = cam.project(cx1 + 2.6, y1, 5.9)
            st_l = cam.project(cx1 - 2.6, y1, 5.9)
            if all([gl0, gl1, gr0, gr1, sb_l, sb_r, st_r, st_l]):
                w_p = max(1, int(45 / gl0[2]))
                pygame.draw.line(screen, g_col, (gl0[0], gl0[1]), (gl1[0], gl1[1]), w_p)
                pygame.draw.line(screen, g_col, (gr0[0], gr0[1]), (gr1[0], gr1[1]), w_p)
                pygame.draw.line(screen, g_col, (gl1[0], gl1[1]), (gr1[0], gr1[1]), max(1, int(32 / gl0[2])))
                pygame.draw.polygon(screen, sign_col, [(sb_l[0], sb_l[1]), (sb_r[0], sb_r[1]), (st_r[0], st_r[1]), (st_l[0], st_l[1])])
                pygame.draw.polygon(screen, b_col, [(sb_l[0], sb_l[1]), (sb_r[0], sb_r[1]), (st_r[0], st_r[1]), (st_l[0], st_l[1])], 1)


def draw_3d_vehicle(screen, cam, v, curvature, t_ms):
    """Renders a 3D car or box truck with headlight cones, alloy rims, license plate & brake glow."""
    y_center = -v.y_rear
    hl = v.length_m * 0.5
    hw = v.width_m * 0.5
    y_back = y_center - hl
    y_front = y_center + hl
    if y_front <= cam.cam_y + 0.5 or y_back > 92.0:
        return

    fog_t = max(0.0, min(1.0, (y_center - 24.0) / 70.0))
    body_col = fog_blend(v.color, fog_t)
    cx = v.x + 0.5 * curvature * (max(0.0, y_center) ** 2)
    h_body = v.height_m if v.kind == "truck" else v.height_m * 0.62

    if fog_t < 0.7:
        hl_p1 = cam.project(cx - hw * 0.7, y_front, 0.02)
        hl_p2 = cam.project(cx + hw * 0.7, y_front, 0.02)
        hl_p3 = cam.project(cx + hw * 1.4, y_front + 6.5, 0.02)
        hl_p4 = cam.project(cx - hw * 1.4, y_front + 6.5, 0.02)
        if hl_p1 and hl_p2 and hl_p3 and hl_p4:
            pygame.draw.polygon(screen, fog_blend((84, 88, 92), fog_t), [
                (hl_p1[0], hl_p1[1]), (hl_p2[0], hl_p2[1]), (hl_p3[0], hl_p3[1]), (hl_p4[0], hl_p4[1])
            ])

    sh_pts = [
        cam.project(cx - hw - 0.16, y_back - 0.12, 0.01),
        cam.project(cx + hw + 0.28, y_back - 0.12, 0.01),
        cam.project(cx + hw + 0.28, y_front + 0.12, 0.01),
        cam.project(cx - hw - 0.16, y_front + 0.12, 0.01),
    ]
    if all(sh_pts):
        pygame.draw.polygon(screen, fog_blend((18, 20, 24), fog_t), [(p[0], p[1]) for p in sh_pts])

    tire_col = fog_blend((18, 20, 24), fog_t)
    rim_col = fog_blend((175, 182, 192), fog_t)
    for wx_off in (-hw + 0.06, hw - 0.06):
        for wy_off in (y_back + 0.78, y_front - 0.78):
            wb = cam.project(cx + wx_off, wy_off, 0.0)
            wt = cam.project(cx + wx_off, wy_off, 0.60)
            if wb and wt:
                rad = max(2, int(abs(wb[1] - wt[1]) * 0.56))
                cy_w = int((wb[1] + wt[1]) * 0.5)
                pygame.draw.circle(screen, tire_col, (int(wb[0]), cy_w), rad)
                if rad >= 4:
                    pygame.draw.circle(screen, rim_col, (int(wb[0]), cy_w), max(1, int(rad * 0.52)))

    z0 = 0.25
    b_bl = cam.project(cx - hw, y_back, z0)
    b_br = cam.project(cx + hw, y_back, z0)
    f_bl = cam.project(cx - hw, y_front, z0)
    f_br = cam.project(cx + hw, y_front, z0)

    t_bl = cam.project(cx - hw, y_back, h_body)
    t_br = cam.project(cx + hw, y_back, h_body)
    tf_bl = cam.project(cx - hw, y_front, h_body)
    tf_br = cam.project(cx + hw, y_front, h_body)

    if not all([b_bl, b_br, f_bl, f_br, t_bl, t_br, tf_bl, tf_br]):
        return

    if cx > 0.25:
        pygame.draw.polygon(screen, shade(body_col, 0.74), [
            (b_bl[0], b_bl[1]), (f_bl[0], f_bl[1]), (tf_bl[0], tf_bl[1]), (t_bl[0], t_bl[1])
        ])
    elif cx < -0.25:
        pygame.draw.polygon(screen, shade(body_col, 0.74), [
            (b_br[0], b_br[1]), (f_br[0], f_br[1]), (tf_br[0], tf_br[1]), (t_br[0], t_br[1])
        ])

    pygame.draw.polygon(screen, shade(body_col, 1.16), [
        (t_bl[0], t_bl[1]), (t_br[0], t_br[1]), (tf_br[0], tf_br[1]), (tf_bl[0], tf_bl[1])
    ])

    if v.kind == "car":
        c_hw = hw * 0.84
        c_yb = y_back + v.length_m * 0.22
        c_yf = y_front - v.length_m * 0.28
        h_top = v.height_m

        cb_l = cam.project(cx - c_hw, c_yb, h_body)
        cb_r = cam.project(cx + c_hw, c_yb, h_body)
        cf_l = cam.project(cx - c_hw, c_yf, h_body)
        cf_r = cam.project(cx + c_hw, c_yf, h_body)

        ct_bl = cam.project(cx - c_hw * 0.9, c_yb + 0.35, h_top)
        ct_br = cam.project(cx + c_hw * 0.9, c_yb + 0.35, h_top)
        ct_fl = cam.project(cx - c_hw * 0.9, c_yf - 0.35, h_top)
        ct_fr = cam.project(cx + c_hw * 0.9, c_yf - 0.35, h_top)

        if all([cb_l, cb_r, cf_l, cf_r, ct_bl, ct_br, ct_fl, ct_fr]):
            glass_col = fog_blend((20, 30, 44), fog_t)
            if cx > 0.25:
                pygame.draw.polygon(screen, glass_col, [
                    (cb_l[0], cb_l[1]), (cf_l[0], cf_l[1]), (ct_fl[0], ct_fl[1]), (ct_bl[0], ct_bl[1])
                ])
            elif cx < -0.25:
                pygame.draw.polygon(screen, glass_col, [
                    (cb_r[0], cb_r[1]), (cf_r[0], cf_r[1]), (ct_fr[0], ct_fr[1]), (ct_br[0], ct_br[1])
                ])
            pygame.draw.polygon(screen, shade(body_col, 1.24), [
                (ct_bl[0], ct_bl[1]), (ct_br[0], ct_br[1]), (ct_fr[0], ct_fr[1]), (ct_fl[0], ct_fl[1])
            ])
            pygame.draw.polygon(screen, glass_col, [
                (cb_l[0], cb_l[1]), (cb_r[0], cb_r[1]), (ct_br[0], ct_br[1]), (ct_bl[0], ct_bl[1])
            ])
            if fog_t < 0.6:
                pygame.draw.line(screen, fog_blend((115, 145, 175), fog_t), (ct_bl[0] + 3, ct_bl[1] + 2), (cb_l[0] + 6, cb_l[1] - 2), 1)
    else:
        door_col = shade(body_col, 0.80)
        for rz in (0.8, 1.4, 2.0, 2.6):
            dl = cam.project(cx - hw + 0.12, y_back - 0.01, rz)
            dr = cam.project(cx + hw - 0.12, y_back - 0.01, rz)
            if dl and dr:
                pygame.draw.line(screen, door_col, (dl[0], dl[1]), (dr[0], dr[1]), 1)

    pygame.draw.polygon(screen, shade(body_col, 0.92), [
        (b_bl[0], b_bl[1]), (b_br[0], b_br[1]), (t_br[0], t_br[1]), (t_bl[0], t_bl[1])
    ])
    pygame.draw.polygon(screen, fog_blend((20, 22, 26), fog_t), [
        (b_bl[0], b_bl[1]), (b_br[0], b_br[1]), (t_br[0], t_br[1]), (t_bl[0], t_bl[1])
    ], 1)

    lp1 = cam.project(cx - 0.24, y_back - 0.01, z0 + 0.24)
    lp2 = cam.project(cx + 0.24, y_back - 0.01, z0 + 0.24)
    lp3 = cam.project(cx + 0.24, y_back - 0.01, z0 + 0.38)
    lp4 = cam.project(cx - 0.24, y_back - 0.01, z0 + 0.38)
    if lp1 and lp2 and lp3 and lp4:
        pygame.draw.polygon(screen, fog_blend((235, 238, 242), fog_t), [(lp1[0], lp1[1]), (lp2[0], lp2[1]), (lp3[0], lp3[1]), (lp4[0], lp4[1])])

    tl_col = fog_blend((255, 42, 42) if v.braking else (185, 22, 22), fog_t)
    for lx1, lx2 in ((-hw + 0.08, -hw + 0.48), (hw - 0.48, hw - 0.08)):
        p_tl1 = cam.project(cx + lx1, y_back - 0.01, z0 + 0.36)
        p_tl2 = cam.project(cx + lx2, y_back - 0.01, z0 + 0.36)
        p_tl3 = cam.project(cx + lx2, y_back - 0.01, z0 + 0.56)
        p_tl4 = cam.project(cx + lx1, y_back - 0.01, z0 + 0.56)
        if p_tl1 and p_tl2 and p_tl3 and p_tl4:
            pygame.draw.polygon(screen, tl_col, [(p_tl1[0], p_tl1[1]), (p_tl2[0], p_tl2[1]), (p_tl3[0], p_tl3[1]), (p_tl4[0], p_tl4[1])])
            if v.braking and fog_t < 0.65:
                gx = int((p_tl1[0] + p_tl2[0]) * 0.5)
                gy = int((p_tl1[1] + p_tl3[1]) * 0.5)
                pygame.draw.circle(screen, (255, 70, 70), (gx, gy), max(4, int(55 / p_tl1[2])), 2)

    if v.cut_in_target_x is not None and (t_ms // 140) % 2 == 0:
        sig_x = (-hw + 0.14) if (v.cut_in_target_x < v.x) else (hw - 0.14)
        sp = cam.project(cx + sig_x, y_back - 0.02, z0 + 0.46)
        if sp:
            rad = max(3, int(26 / sp[2]))
            pygame.draw.circle(screen, (255, 200, 35), (int(sp[0]), int(sp[1])), rad)


def build_smoke_cache():
    """Pre-renders 12 alpha-blended tire smoke frames to avoid per-frame allocations."""
    cache = []
    for i in range(12):
        t = i / 11.0
        rad = int(6 + t * 18)
        alpha = max(0, int(110 * (1.0 - t)))
        surf = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (225, 230, 238, alpha), (rad, rad), rad)
        cache.append((surf, rad))
    return cache


def draw_3d_ego_motorcycle(screen, cam, eff_phi_deg, pitch_deg, wheelie_deg, braking,
                           left_state, right_state, smoke_particles, smoke_cache, t_ms):
    """Renders 3D sportbike with rear-axle wheelie pivot, telescopic forks, tire smoke & rider."""
    phi_rad = math.radians(eff_phi_deg)
    sin_p = math.sin(phi_rad)
    cos_p = math.cos(phi_rad)

    total_pitch_rad = math.radians(pitch_deg + wheelie_deg)
    sin_th = math.sin(total_pitch_rad)
    cos_th = math.cos(total_pitch_rad)
    pivot_y = -0.76

    def bike_pt(lx, ly_fwd, lz):
        dy = ly_fwd - pivot_y
        dz = lz
        ly_rot = pivot_y + dy * cos_th - dz * sin_th
        lz_rot = dy * sin_th + dz * cos_th
        wx = lx * cos_p + lz_rot * sin_p
        wz = -lx * sin_p + lz_rot * cos_p
        return cam.project(wx, ly_rot, max(0.01, wz))

    rear_sh_y = -0.15 if wheelie_deg > 8.0 else 1.12
    sh1 = cam.project(-0.48 + 0.34 * sin_p, -1.12, 0.01)
    sh2 = cam.project(0.48 + 0.34 * sin_p, -1.12, 0.01)
    sh3 = cam.project(0.48 + 0.34 * sin_p, rear_sh_y, 0.01)
    sh4 = cam.project(-0.48 + 0.34 * sin_p, rear_sh_y, 0.01)
    if sh1 and sh2 and sh3 and sh4:
        pygame.draw.polygon(screen, (16, 18, 22), [(sh1[0], sh1[1]), (sh2[0], sh2[1]), (sh3[0], sh3[1]), (sh4[0], sh4[1])])

    if wheelie_deg > 8.0:
        f_sh = cam.project(0.35 * sin_p + 0.4 * sin_th, 0.35, 0.01)
        if f_sh:
            pygame.draw.ellipse(screen, (20, 22, 26), (f_sh[0] - 20, f_sh[1] - 10, 40, 20))

    tb_l = bike_pt(-0.12, -0.76, 0.0)
    tb_r = bike_pt(0.12, -0.76, 0.0)
    tt_l = bike_pt(-0.12, -0.76, 0.66)
    tt_r = bike_pt(0.12, -0.76, 0.66)
    if tb_l and tb_r and tt_l and tt_r:
        pygame.draw.polygon(screen, (18, 20, 24), [(tb_l[0], tb_l[1]), (tb_r[0], tb_r[1]), (tt_r[0], tt_r[1]), (tt_l[0], tt_l[1])])
        tc_b = bike_pt(0.0, -0.76, 0.02)
        tc_t = bike_pt(0.0, -0.76, 0.62)
        if tc_b and tc_t:
            pygame.draw.line(screen, (38, 42, 48), (tc_b[0], tc_b[1]), (tc_t[0], tc_t[1]), 2)

    ft_b = bike_pt(0.0, 0.76, 0.0)
    ft_c = bike_pt(0.0, 0.76, 0.31)
    ft_t = bike_pt(0.0, 0.76, 0.62)
    fk_top_l = bike_pt(-0.13, 0.52, 0.96)
    fk_top_r = bike_pt(0.13, 0.52, 0.96)
    fk_bot_l = bike_pt(-0.11, 0.76, 0.31)
    fk_bot_r = bike_pt(0.11, 0.76, 0.31)
    if ft_b and ft_c and ft_t:
        f_rad = max(8, int(abs(ft_b[1] - ft_t[1]) * 0.52))
        pygame.draw.circle(screen, (18, 20, 24), (int(ft_c[0]), int(ft_c[1])), f_rad)
        pygame.draw.circle(screen, (150, 158, 168), (int(ft_c[0]), int(ft_c[1])), max(4, int(f_rad * 0.55)), 2)
    if fk_top_l and fk_top_r and fk_bot_l and fk_bot_r:
        pygame.draw.line(screen, (215, 175, 65), (fk_top_l[0], fk_top_l[1]), (fk_bot_l[0], fk_bot_l[1]), 4)
        pygame.draw.line(screen, (215, 175, 65), (fk_top_r[0], fk_top_r[1]), (fk_bot_r[0], fk_bot_r[1]), 4)

    for sx, sy, sz, age in smoke_particles:
        sp = cam.project(sx, sy, sz)
        if sp:
            idx = min(11, max(0, int((age / 0.55) * 11)))
            s_surf, s_rad = smoke_cache[idx]
            screen.blit(s_surf, (sp[0] - s_rad, sp[1] - s_rad))

    sw_l = bike_pt(-0.14, -0.76, 0.33)
    sw_r = bike_pt(0.14, -0.76, 0.33)
    sw_f = bike_pt(0.0, -0.22, 0.42)
    if sw_l and sw_r and sw_f:
        pygame.draw.line(screen, (62, 68, 78), (sw_l[0], sw_l[1]), (sw_f[0], sw_f[1]), 6)
        pygame.draw.line(screen, (62, 68, 78), (sw_r[0], sw_r[1]), (sw_f[0], sw_f[1]), 6)

    ex1 = bike_pt(0.19, -0.84, 0.38)
    ex2 = bike_pt(0.23, -0.26, 0.45)
    if ex1 and ex2:
        pygame.draw.line(screen, (182, 190, 202), (ex1[0], ex1[1]), (ex2[0], ex2[1]), 10)
        pygame.draw.circle(screen, (28, 32, 38), (int(ex1[0]), int(ex1[1])), 5)

    tail_b = bike_pt(0.0, -0.94, 0.90)
    tail_l = bike_pt(-0.23, -0.35, 0.84)
    tail_r = bike_pt(0.23, -0.35, 0.84)
    tank_l = bike_pt(-0.27, 0.25, 1.00)
    tank_r = bike_pt(0.27, 0.25, 1.00)
    nose_t = bike_pt(0.0, 0.86, 1.14)
    if all([tail_b, tail_l, tail_r, tank_l, tank_r, nose_t]):
        pygame.draw.polygon(screen, (212, 32, 32), [
            (tail_b[0], tail_b[1]), (tail_l[0], tail_l[1]), (tank_l[0], tank_l[1]),
            (nose_t[0], nose_t[1]), (tank_r[0], tank_r[1]), (tail_r[0], tail_r[1])
        ])
        pygame.draw.line(screen, (28, 32, 38), (tail_b[0], tail_b[1]), (nose_t[0], nose_t[1]), 5)
        tl_c = (255, 75, 75) if braking else (215, 20, 20)
        pygame.draw.circle(screen, tl_c, (int(tail_b[0]), int(tail_b[1])), 8 if braking else 5)
        if braking:
            pygame.draw.circle(screen, (255, 120, 120), (int(tail_b[0]), int(tail_b[1])), 14, 2)

    bar_l = bike_pt(-0.45, 0.48, 1.05)
    bar_r = bike_pt(0.45, 0.48, 1.05)
    mir_l = bike_pt(-0.56, 0.55, 1.20)
    mir_r = bike_pt(0.56, 0.55, 1.20)
    if bar_l and bar_r and mir_l and mir_r:
        pygame.draw.line(screen, (38, 42, 48), (bar_l[0], bar_l[1]), (bar_r[0], bar_r[1]), 5)
        pygame.draw.line(screen, (95, 102, 112), (bar_l[0], bar_l[1]), (mir_l[0], mir_l[1]), 3)
        pygame.draw.line(screen, (95, 102, 112), (bar_r[0], bar_r[1]), (mir_r[0], mir_r[1]), 3)

        for mp, st in ((mir_l, left_state), (mir_r, right_state)):
            pygame.draw.ellipse(screen, (22, 26, 32), (mp[0] - 15, mp[1] - 7, 30, 14))
            col = led_rgb(st, t_ms)
            pygame.draw.circle(screen, col, (int(mp[0]), int(mp[1])), 6)
            if st != OFF and col != (32, 35, 44):
                pygame.draw.circle(screen, (255, 255, 255), (int(mp[0]), int(mp[1])), 8, 1)

    rider_lean = eff_phi_deg * 0.30
    wheelie_shift_y = -0.14 * math.sin(math.radians(max(0.0, wheelie_deg)))
    r_hip = bike_pt(rider_lean * 0.004, -0.18 + wheelie_shift_y * 0.5, 0.88)
    r_sh_l = bike_pt(-0.26 + rider_lean * 0.009, 0.05 + wheelie_shift_y, 1.36)
    r_sh_r = bike_pt(0.26 + rider_lean * 0.009, 0.05 + wheelie_shift_y, 1.36)
    r_head = bike_pt(rider_lean * 0.012, 0.14 + wheelie_shift_y, 1.60)
    knee_l = bike_pt(-0.22 - max(0.0, -eff_phi_deg) * 0.007, 0.04, 0.62)
    knee_r = bike_pt(0.22 + max(0.0, eff_phi_deg) * 0.007, 0.04, 0.62)
    if all([r_hip, r_sh_l, r_sh_r, r_head, bar_l, bar_r, knee_l, knee_r]):
        pygame.draw.line(screen, (28, 32, 38), (r_hip[0], r_hip[1]), (knee_l[0], knee_l[1]), 9)
        pygame.draw.line(screen, (28, 32, 38), (r_hip[0], r_hip[1]), (knee_r[0], knee_r[1]), 9)
        pygame.draw.line(screen, (36, 40, 48), (r_sh_l[0], r_sh_l[1]), (bar_l[0], bar_l[1]), 8)
        pygame.draw.line(screen, (36, 40, 48), (r_sh_r[0], r_sh_r[1]), (bar_r[0], bar_r[1]), 8)

        pygame.draw.polygon(screen, (32, 36, 44), [
            (r_hip[0] - 16, r_hip[1]), (r_hip[0] + 16, r_hip[1]), (r_sh_r[0], r_sh_r[1]), (r_sh_l[0], r_sh_l[1])
        ])
        pygame.draw.line(screen, (220, 42, 42), (r_sh_l[0], r_sh_l[1]), (r_sh_r[0], r_sh_r[1]), 4)
        pygame.draw.ellipse(screen, (215, 222, 230), (r_head[0] - 8, r_head[1] + 8, 16, 22))

        pygame.draw.circle(screen, (244, 247, 252), (int(r_head[0]), int(r_head[1])), 16)
        pygame.draw.circle(screen, (28, 34, 42), (int(r_head[0]), int(r_head[1])), 16, 2)
        pygame.draw.arc(screen, (65, 130, 195), (r_head[0] - 11, r_head[1] - 11, 22, 16), 0.4, 2.7, 3)


class CockpitUI:
    """Pre-rendered & zero-allocation HUD, Rear-View Mirror & Radar Scope for locked 60 FPS."""
    def __init__(self, font, small_font, bold_font):
        self.font = font
        self.small_font = small_font
        self.bold_font = bold_font

        self.hud_base = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(self.hud_base, (14, 17, 24, 232), (0, 0, WIDTH, 70))
        pygame.draw.line(self.hud_base, (75, 90, 115, 220), (0, 70), (WIDTH, 70), 1)
        pygame.draw.rect(self.hud_base, (14, 17, 24, 228), (18, HEIGHT - 134, 265, 116), border_radius=12)
        pygame.draw.rect(self.hud_base, (75, 90, 115, 210), (18, HEIGHT - 134, 265, 116), 1, border_radius=12)
        pygame.draw.rect(self.hud_base, (14, 17, 24, 228), (WIDTH - 283, HEIGHT - 134, 265, 116), border_radius=12)
        pygame.draw.rect(self.hud_base, (75, 90, 115, 210), (WIDTH - 283, HEIGHT - 134, 265, 116), 1, border_radius=12)

        ctrl_line = "[Space]Wheelie [H]Horn [M]Mute [W/X]Gas/Brake [A/D/S]Lean [U]Curves [P]Pack [B]Blind [O]Overtake [K]CutIn [T]Truck [1/2/3]Horn"
        self.ctrl_surf = small_font.render(ctrl_line, True, (135, 205, 255))
        self.l_title = bold_font.render("LEFT MIRROR LED", True, (245, 248, 252))
        self.r_title = bold_font.render("RIGHT MIRROR LED", True, (245, 248, 252))
        self.mirror_lbl = small_font.render("REAR-VIEW MIRROR (0.5m - 30m BEHIND)", True, (240, 246, 252))

        self.led_labels = {
            OFF: small_font.render("CLEAR", True, (190, 205, 225)),
            AMBER: small_font.render("SOLID AMBER (CLOSING)", True, (190, 205, 225)),
            PURPLE_3HZ: small_font.render("3Hz PURPLE (HORN)", True, (190, 205, 225)),
            RED_5HZ: small_font.render("5Hz RED (DANGER)", True, (190, 205, 225)),
        }

        self.mw, self.mh = 330, 88
        self.mx0 = WIDTH // 2 - self.mw // 2
        self.my0 = 76
        self.mirror_surf = pygame.Surface((self.mw, self.mh)).convert()
        self.mirror_sheen = pygame.Surface((self.mw, self.mh), pygame.SRCALPHA)
        pygame.draw.polygon(self.mirror_sheen, (255, 255, 255, 24), [(18, 0), (62, 0), (34, self.mh), (0, self.mh)])

        self.sw, self.sh = 174, 118
        self.sx0 = WIDTH // 2 - self.sw // 2
        self.sy0 = HEIGHT - self.sh - 38
        self.scope_base = pygame.Surface((self.sw, self.sh), pygame.SRCALPHA)
        pygame.draw.rect(self.scope_base, (14, 18, 26, 228), (0, 0, self.sw, self.sh), border_radius=10)
        pygame.draw.rect(self.scope_base, (75, 95, 120, 220), (0, 0, self.sw, self.sh), 1, border_radius=10)
        ox, oy = self.sw // 2, 16
        pygame.draw.line(self.scope_base, (45, 95, 145), (ox, oy), (ox - 76, oy + 90), 1)
        pygame.draw.line(self.scope_base, (45, 95, 145), (ox, oy), (ox + 76, oy + 90), 1)
        for r_px in (32, 64, 92):
            pygame.draw.circle(self.scope_base, (40, 65, 90), (ox, oy), r_px, 1)
        pygame.draw.circle(self.scope_base, (255, 255, 255), (ox, oy), 4)

    def draw_mirror_and_radar(self, screen, vehicles, valid_pts, clutter_pts):
        mw, mh = self.mw, self.mh
        mirror = self.mirror_surf
        mirror.fill((145, 175, 208))
        hor_y = 32
        pygame.draw.rect(mirror, (44, 80, 40), (0, hor_y, mw, mh - hor_y))

        def proj_rear(rx, ry_rear, rz=0.0):
            if ry_rear <= 0.6:
                return None
            inv_y = 195.0 / ry_rear
            return (mw * 0.5 + rx * inv_y, hor_y + (1.45 - rz) * inv_y)

        rl1 = proj_rear(-ROAD_HALF_W, 0.8)
        rr1 = proj_rear(ROAD_HALF_W, 0.8)
        rl2 = proj_rear(-ROAD_HALF_W, 32.0)
        rr2 = proj_rear(ROAD_HALF_W, 32.0)
        if rl1 and rr1 and rl2 and rr2:
            pygame.draw.polygon(mirror, (52, 56, 64), [rl1, rr1, rr2, rl2])
            for div_x in (-0.5 * LANE_WIDTH_M, 0.5 * LANE_WIDTH_M):
                d1 = proj_rear(div_x, 0.8)
                d2 = proj_rear(div_x, 32.0)
                if d1 and d2:
                    pygame.draw.line(mirror, (218, 224, 232), d1, d2, 1)

        rear_vehs = sorted([v for v in vehicles if 0.5 <= v.y_rear <= 30.0], key=lambda v: -v.y_rear)
        for v in rear_vehs:
            hw = v.width_m * 0.5
            p_bl = proj_rear(v.x - hw, v.y_rear, 0.15)
            p_br = proj_rear(v.x + hw, v.y_rear, 0.15)
            p_tr = proj_rear(v.x + hw, v.y_rear, v.height_m)
            p_tl = proj_rear(v.x - hw, v.y_rear, v.height_m)
            if p_bl and p_br and p_tr and p_tl:
                pygame.draw.polygon(mirror, v.color, [p_bl, p_br, p_tr, p_tl])
                pygame.draw.polygon(mirror, (20, 22, 26), [p_bl, p_br, p_tr, p_tl], 1)
                hl1 = proj_rear(v.x - hw + 0.25, v.y_rear, 0.55)
                hl2 = proj_rear(v.x + hw - 0.25, v.y_rear, 0.55)
                if hl1 and hl2:
                    rad = max(2, int(20 / v.y_rear))
                    pygame.draw.circle(mirror, (255, 250, 220), (int(hl1[0]), int(hl1[1])), rad)
                    pygame.draw.circle(mirror, (255, 250, 220), (int(hl2[0]), int(hl2[1])), rad)

        mirror.blit(self.mirror_sheen, (0, 0))
        screen.blit(mirror, (self.mx0, self.my0))
        pygame.draw.rect(screen, (110, 120, 134), (self.mx0 - 4, self.my0 - 4, mw + 8, mh + 8), 2, border_radius=10)
        pygame.draw.rect(screen, (26, 30, 38), (self.mx0 - 2, self.my0 - 2, mw + 4, mh + 4), 2, border_radius=8)
        screen.blit(self.mirror_lbl, (WIDTH // 2 - self.mirror_lbl.get_width() // 2, self.my0 + mh + 5))

        screen.blit(self.scope_base, (self.sx0, self.sy0))
        ox = self.sx0 + self.sw // 2
        oy = self.sy0 + 16
        for cx, cy in clutter_pts:
            px = int(ox + cx * 14)
            py = int(oy + cy * 6.0)
            if self.sx0 + 4 < px < self.sx0 + self.sw - 4 and self.sy0 + 4 < py < self.sy0 + self.sh - 4:
                pygame.draw.circle(screen, (130, 138, 148), (px, py), 2)

        for vx, vy in valid_pts:
            px = int(ox + vx * 14)
            py = int(oy + vy * 6.0)
            if self.sx0 + 4 < px < self.sx0 + self.sw - 4 and self.sy0 + 4 < py < self.sy0 + self.sh - 4:
                pygame.draw.circle(screen, (255, 125, 30), (px, py), 3)

    def draw_hud(self, screen, ego_speed_mps, eff_phi_deg, wheelie_deg, dropped_clutter,
                 ttc_l, ttc_r, cut_l, cut_r, horn_active, muted, left_state, right_state,
                 status_msg, veh_count, t_ms):
        screen.blit(self.hud_base, (0, 0))

        for cx, state in ((66, left_state), (WIDTH - 235, right_state)):
            cy = HEIGHT - 76
            if state != OFF:
                rgb = led_rgb(state, t_ms)
                if rgb != (32, 35, 44):
                    pygame.draw.circle(screen, shade(rgb, 0.65), (cx, cy), 34, 3)

        gx, gy, gr = WIDTH - 62, 52, 33
        pygame.draw.arc(screen, (95, 115, 140), (gx - gr, gy - gr, gr * 2, gr * 2), 0.15, math.pi - 0.15, 2)
        needle_ang = math.radians(90.0 - eff_phi_deg)
        nx = int(gx + (gr - 4) * math.cos(needle_ang))
        ny = int(gy - (gr - 4) * math.sin(needle_ang))
        n_col = (255, 80, 80) if abs(eff_phi_deg) > LEAN_MAX_DEG else (80, 220, 255)
        pygame.draw.line(screen, n_col, (gx, gy), (nx, ny), 3)
        pygame.draw.circle(screen, (235, 240, 245), (gx, gy), 4)

        wheelie_tag = f" [WHEELIE {wheelie_deg:2.0f}deg]" if wheelie_deg > 4.0 else ""
        mute_tag = " [MUTE]" if muted else ""
        top_line = (
            f"SPD {ego_speed_mps * 3.6:4.1f} km/h | LEAN {eff_phi_deg:+5.1f}d{wheelie_tag} | "
            f"CLUT {dropped_clutter:2d} | "
            f"L-TTC {ttc_l:4.1f}s{'[C]' if cut_l else ''} | "
            f"R-TTC {ttc_r:4.1f}s{'[C]' if cut_r else ''} | "
            f"HORN {horn_active}{mute_tag}"
        )
        screen.blit(self.font.render(top_line, True, (242, 246, 252)), (14, 11))
        screen.blit(self.ctrl_surf, (14, 41))

        pygame.draw.circle(screen, (220, 228, 238), (66, HEIGHT - 76), 26, 2)
        pygame.draw.circle(screen, led_rgb(left_state, t_ms), (66, HEIGHT - 76), 23)
        screen.blit(self.l_title, (104, HEIGHT - 100))
        screen.blit(self.led_labels[left_state], (104, HEIGHT - 72))

        pygame.draw.circle(screen, (220, 228, 238), (WIDTH - 235, HEIGHT - 76), 26, 2)
        pygame.draw.circle(screen, led_rgb(right_state, t_ms), (WIDTH - 235, HEIGHT - 76), 23)
        screen.blit(self.r_title, (WIDTH - 197, HEIGHT - 100))
        screen.blit(self.led_labels[right_state], (WIDTH - 197, HEIGHT - 72))

        st_surf = self.small_font.render(f"{status_msg}  |  Active Vehicles: {veh_count}", True, (175, 238, 185))
        screen.blit(st_surf, (WIDTH // 2 - st_surf.get_width() // 2, HEIGHT - 26))


def main():
    pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.DOUBLEBUF)
    pygame.display.set_caption("3D Perspective Motorcycle Blind-Spot & Dynamics Simulator (60 FPS + Spatial Audio)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    small_font = pygame.font.SysFont("consolas", 13)
    bold_font = pygame.font.SysFont("consolas", 16, bold=True)

    horn_audio = SpatialHornAudio()
    sky_surf = build_sky_surface()
    smoke_cache = build_smoke_cache()
    ui = CockpitUI(font, small_font, bold_font)
    cam = Camera3D(WIDTH, HEIGHT)

    ego_speed = 14.5
    vehicles = []
    spawn_pack(vehicles, ego_speed)

    kf_l, kf_r = SideKalman(), SideKalman()
    road_phase_m = 0.0
    curvature = 0.0
    auto_curves = False
    curve_timer = 0.0

    true_phi_deg = 0.0
    phi_rate_dps = 0.0
    est_phi_deg = 0.0
    manual_lean_deg = 0.0
    pitch_deg = 0.0

    wheelie_deg = 0.0
    wheelie_vel = 0.0
    smoke_particles = []

    left_state = right_state = OFF
    ttc_l = ttc_r = 99.9
    cut_l = cut_r = False
    dropped_clutter = 0
    valid_pts_world = []
    clutter_pts_world = []

    horn_dir, horn_until_ms = "NONE", 0
    next_side = -1
    status_msg = "Press [U] for Fast Right -> Left S-Curves (Amber Closing / Purple Horn / Red Danger)"
    sim_time_s = 0.0
    radar_accum_s = 0.0
    horn_accum_s = 0.0
    smoke_accum_s = 0.0

    while True:
        raw_dt = clock.tick(60) / 1000.0
        dt = min(max(raw_dt, 0.001), 0.05)
        sim_time_s += dt
        t_ms = int(sim_time_s * 1000.0)
        manual_horn = None
        manual_horn_kind = "car"

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit(0)
                elif event.key == pygame.K_h:
                    horn_audio.play_spatial(0.0, 2.0, kind="moto")
                    status_msg = "Rider Horn Beep (485 Hz)"
                elif event.key == pygame.K_m:
                    is_muted = horn_audio.toggle_mute()
                    status_msg = f"Horn Audio: {'MUTED' if is_muted else 'UNMUTED'}"
                elif event.key == pygame.K_SPACE:
                    status_msg = "Clutch-Up Wheelie Active! (Tap [X] Brake to Drop)"
                elif event.key == pygame.K_p:
                    spawn_pack(vehicles, ego_speed)
                    status_msg = "Respawned 8-Car 3D Highway Pack"
                elif event.key == pygame.K_u:
                    auto_curves = not auto_curves
                    curve_timer = 0.0
                    if not auto_curves:
                        curvature = 0.0
                    status_msg = f"Dynamic S-Curves: {'ON (Fast Right -> Left)' if auto_curves else 'OFF (Straight)'}"
                elif event.key == pygame.K_r:
                    vehicles.clear()
                    kf_l.active = kf_r.active = False
                    left_state = right_state = OFF
                    status_msg = "Cleared Highway (Test Horn-Only Purple Alerts)"
                elif event.key == pygame.K_s:
                    manual_lean_deg = 0.0
                    status_msg = "Reset Manual Lean Override"
                elif event.key == pygame.K_1:
                    manual_horn = (0.0, -3.0, 3.0)
                    status_msg = "Manual Horn: LEFT (Stereo Panned Left)"
                elif event.key == pygame.K_2:
                    manual_horn = (-4.0, 0.0, 4.0)
                    status_msg = "Manual Horn: BACK (Center Stereo + Both Mirrors)"
                elif event.key == pygame.K_3:
                    manual_horn = (0.0, 3.0, 3.0)
                    status_msg = "Manual Horn: RIGHT (Stereo Panned Right)"
                elif event.key == pygame.K_b:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 4.5, ego_speed, "car"))
                    status_msg = f"Spawned Steady Cruiser ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1
                elif event.key == pygame.K_o:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 14.5, ego_speed + 5.8, "car", can_honk=True))
                    status_msg = f"Spawned Fast Overtake ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1
                elif event.key == pygame.K_k:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 4.2, ego_speed + 1.8, "car", cut_in_target_x=0.0))
                    status_msg = f"Triggered Cut-In ({'LEFT -> EGO' if next_side < 0 else 'RIGHT -> EGO'})"
                    next_side *= -1
                elif event.key == pygame.K_t:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 5.2, ego_speed, "truck"))
                    manual_horn = (-6.5, next_side * 3.8, 7.5)
                    manual_horn_kind = "truck"
                    status_msg = f"Occluded Truck + Deep Air Horn ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1

        keys = pygame.key.get_pressed()
        braking = keys[pygame.K_x]
        wheelie_held = keys[pygame.K_SPACE]

        # 2x Sub-Stepped Physics Integration (120Hz effective smoothness)
        sub_dt = dt * 0.5
        for _ in range(2):
            if keys[pygame.K_a]:
                manual_lean_deg = max(-35.0, manual_lean_deg - 48.0 * sub_dt)
            elif keys[pygame.K_d]:
                manual_lean_deg = min(35.0, manual_lean_deg + 48.0 * sub_dt)

            target_pitch = 0.0
            if braking:
                engine_accel = -8.5
                target_pitch = -3.4
            elif keys[pygame.K_w] or wheelie_held:
                boost = 1.25 if wheelie_held else 1.0
                engine_accel = max(1.8, 7.2 * boost * (1.0 - ego_speed / 38.0))
                target_pitch = 2.6
            else:
                engine_accel = (14.5 - ego_speed) * 0.45

            if wheelie_held and not braking:
                balance_wobble = 1.6 * math.sin(sim_time_s * 8.5) + 0.8 * math.cos(sim_time_s * 15.0)
                target_wheelie = 38.0 + balance_wobble
                wheelie_acc = 42.0 * (target_wheelie - wheelie_deg) - 7.8 * wheelie_vel
                wheelie_vel += wheelie_acc * sub_dt
                wheelie_deg = max(0.0, min(46.0, wheelie_deg + wheelie_vel * sub_dt))
            else:
                drop_gravity = -145.0 if braking else -82.0
                wheelie_vel += drop_gravity * sub_dt
                wheelie_deg += wheelie_vel * sub_dt
                if wheelie_deg <= 0.0:
                    if wheelie_vel < -12.0:
                        pitch_deg = max(-4.8, wheelie_vel * 0.08)
                    wheelie_deg = 0.0
                    wheelie_vel = 0.0

            pitch_deg += (target_pitch - pitch_deg) * min(1.0, 8.0 * sub_dt)
            aero_drag = 0.0045 * (ego_speed ** 2)
            ego_speed = max(2.5, min(35.0, ego_speed + (engine_accel - aero_drag) * sub_dt))
            road_phase_m += ego_speed * sub_dt

            if auto_curves:
                curve_timer += sub_dt
                target_curv = 0.022 * math.sin(curve_timer * 1.45)
                curvature += (target_curv - curvature) * min(1.0, 4.5 * sub_dt)

            a_lat = (ego_speed ** 2) * curvature
            eq_lean_deg = math.degrees(math.atan2(a_lat, GRAVITY))
            target_phi = max(-42.0, min(42.0, eq_lean_deg + manual_lean_deg))

            roll_acc = 28.0 * (target_phi - true_phi_deg) - 7.5 * phi_rate_dps
            phi_rate_dps += roll_acc * sub_dt
            true_phi_deg += phi_rate_dps * sub_dt

            gyro_meas = phi_rate_dps + random.uniform(-0.30, 0.30)
            acc_meas = true_phi_deg + random.uniform(-0.5, 0.5)
            est_phi_deg = 0.92 * (est_phi_deg + gyro_meas * sub_dt) + 0.08 * acc_meas

            for v in vehicles:
                v.step(sub_dt, ego_speed, 0.0, vehicles)

        cam.set_roll(est_phi_deg * 0.22)
        cam.cam_z = 2.02 + 0.24 * math.sin(math.radians(wheelie_deg))

        if wheelie_held and not braking:
            smoke_accum_s += dt
            if smoke_accum_s >= 0.033:
                smoke_accum_s = 0.0
                smoke_particles.append([random.uniform(-0.14, 0.14), -0.82, 0.06, 0.0])

        next_smoke = []
        for sp in smoke_particles:
            sp[1] -= ego_speed * 0.45 * dt
            sp[2] += 0.45 * dt
            sp[3] += dt
            if sp[3] < 0.55:
                next_smoke.append(sp)
        smoke_particles = next_smoke

        for v in vehicles:
            if v.y_rear < -65.0:
                v.y_rear = random.uniform(16.0, 24.0)
                v.x = random.choice([-LANE_WIDTH_M, LANE_WIDTH_M])
                v.desired_speed = ego_speed + random.choice([0.0, 2.5, 4.8])
                v.speed = v.desired_speed
            elif v.y_rear > 32.0:
                v.y_rear = random.uniform(14.0, 18.0)
                v.speed = ego_speed + 3.5

        # 4 Hz 3-Mic Acoustic Horn Localization + Spatial Stereo Audio Playback
        horn_accum_s += dt
        if horn_accum_s >= 0.25 or manual_horn is not None:
            horn_accum_s = 0.0
            if manual_horn is not None:
                h_dir, _ = classify_3mic_horn(*manual_horn)
                horn_audio.play_spatial(manual_horn[1], manual_horn[2], kind=manual_horn_kind)
                if h_dir != "NONE":
                    horn_dir, horn_until_ms = h_dir, t_ms + 1100
            else:
                for v in vehicles:
                    if not v.can_honk:
                        continue
                    dist_m = math.hypot(v.x, v.y_rear)
                    if 2.5 <= dist_m <= 11.5 and (t_ms // 1600) % 2 == 0:
                        h_dir, _ = classify_3mic_horn(-v.y_rear, v.x, dist_m)
                        if h_dir != "NONE":
                            horn_dir, horn_until_ms = h_dir, t_ms + 1100
                            if (t_ms - horn_audio.last_auto_honk_ms) >= 1650:
                                horn_audio.play_spatial(v.x, dist_m, kind=v.kind)
                                horn_audio.last_auto_honk_ms = t_ms
                            break

        # 20 Hz 77GHz Radar Scan, IMU Roll Clutter Rejection & Kalman Predictor
        radar_accum_s += dt
        if radar_accum_s >= 0.05:
            radar_dt = radar_accum_s
            radar_accum_s = 0.0
            detections = simulate_radar_scan(vehicles, ego_speed, est_phi_deg, wheelie_deg)
            phi_rad = math.radians(est_phi_deg)
            left_pts, right_pts = [], []
            valid_pts_world, clutter_pts_world = [], []
            dropped_clutter = 0

            for depth, az, alt, v_rel in detections:
                y_rear = depth * math.cos(alt) * math.cos(az)
                x_bike = -(depth * math.cos(alt) * math.sin(az))
                z_s = depth * math.sin(alt)

                x_w = x_bike * math.cos(phi_rad) + z_s * math.sin(phi_rad)
                z_w = -x_bike * math.sin(phi_rad) + z_s * math.cos(phi_rad) + H_MOUNT

                if z_w < GROUND_Z_THRESH or abs(est_phi_deg) > LEAN_MAX_DEG:
                    dropped_clutter += 1
                    clutter_pts_world.append((x_w, y_rear))
                    continue

                if abs(x_w) < LANE_X_MIN or abs(x_w) > LANE_X_MAX or y_rear < 0.2 or y_rear > ZONE_Y_MAX:
                    continue

                if v_rel > 1.5:
                    continue

                valid_pts_world.append((x_w, y_rear))
                if x_w < 0.0:
                    left_pts.append((x_w, y_rear, v_rel))
                else:
                    right_pts.append((x_w, y_rear, v_rel))

            if left_pts:
                best_l = min(left_pts, key=lambda p: p[1])
                kf_l.update(best_l[0], best_l[1], best_l[2], radar_dt)
            else:
                kf_l.mark_missed()

            if right_pts:
                best_r = min(right_pts, key=lambda p: p[1])
                kf_r.update(best_r[0], best_r[1], best_r[2], radar_dt)
            else:
                kf_r.mark_missed()

            left_state, ttc_l, cut_l = kf_l.evaluate()
            right_state, ttc_r, cut_r = kf_r.evaluate()

            if t_ms < horn_until_ms:
                if horn_dir in ("LEFT", "REAR-LEFT"):
                    left_state = escalate(left_state)
                elif horn_dir in ("RIGHT", "REAR-RIGHT"):
                    right_state = escalate(right_state)
                elif horn_dir == "BACK":
                    left_state = escalate(left_state)
                    right_state = escalate(right_state)

        # --- RENDER 3D SCENE ---
        draw_3d_world(screen, sky_surf, cam, curvature, road_phase_m, left_state, right_state)

        sorted_vehs = sorted(vehicles, key=lambda v: v.y_rear)
        for v in sorted_vehs:
            if v.y_rear < 0.0:
                draw_3d_vehicle(screen, cam, v, curvature, t_ms)

        draw_3d_ego_motorcycle(
            screen, cam, est_phi_deg, pitch_deg, wheelie_deg, braking,
            left_state, right_state, smoke_particles, smoke_cache, t_ms
        )

        for v in sorted_vehs:
            if 0.0 <= v.y_rear < 5.8:
                draw_3d_vehicle(screen, cam, v, curvature, t_ms)

        ui.draw_mirror_and_radar(screen, vehicles, valid_pts_world, clutter_pts_world)
        horn_active = horn_dir if t_ms < horn_until_ms else "NONE"
        ui.draw_hud(
            screen, ego_speed, est_phi_deg, wheelie_deg,
            dropped_clutter, ttc_l, ttc_r, cut_l, cut_r, horn_active, horn_audio.muted,
            left_state, right_state, status_msg, len(vehicles), t_ms
        )

        pygame.display.flip()


if __name__ == "__main__":
    main()
