import math
import random
import sys
import numpy as np
import pygame

# Physical & Algorithm Constants (1:1 parity with CARLA & ESP32-S3 firmware)
H_MOUNT = 0.85
GROUND_Z_THRESH = 0.25
LEAN_MAX_DEG = 40.0
LANE_X_MIN = 0.60
LANE_X_MAX = 3.80
ZONE_Y_MAX = 15.0
HORN_CONF_THRESH = 0.82
MIC_SPACING_M = 0.24
SPEED_OF_SOUND = 343.0

OFF, BLUE, AMBER, PURPLE_3HZ, RED_5HZ = 0, 1, 2, 3, 4

# 2D Viewport & Road Geometry
WIDTH, HEIGHT = 920, 680
PPM = 18.0              # 18 pixels = 1 meter
EGO_SX = WIDTH // 2     # Motorcycle screen X
EGO_SY = 230            # Motorcycle screen Y (leaves ~24m visible behind)
LANE_WIDTH_M = 3.2      # Adjacent lane centers at x = -3.2m (Left) and +3.2m (Right)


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
        if self.y <= 6.5 and abs(self.x) <= 2.5 and self.vy <= 0.5:
            return BLUE, ttc, False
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
    if state == BLUE:
        return (0, 105, 255)
    if state == AMBER:
        return (255, 145, 0)
    if state == PURPLE_3HZ:
        return (195, 0, 255) if ((t_ms // 167) % 2 == 0) else (35, 35, 42)
    if state == RED_5HZ:
        return (255, 25, 25) if ((t_ms // 100) % 2 == 0) else (35, 35, 42)
    return (35, 35, 42)


def led_label(state):
    return {
        OFF: "CLEAR",
        BLUE: "BLUE (MATCH)",
        AMBER: "AMBER (APPROACH)",
        PURPLE_3HZ: "PURPLE 3Hz (HORN)",
        RED_5HZ: "RED 5Hz (DANGER)",
    }[state]


class TrafficVehicle:
    def __init__(self, x_m, y_rear_m, v_rel_mps, kind="car", cut_in_target_x=None, can_honk=False):
        self.x = x_m                  # Lateral offset from ego (+Right, -Left)
        self.y = y_rear_m             # Distance behind ego (+Rear, -Ahead)
        self.v_rel = v_rel_mps        # Relative closing speed (- = approaching ego)
        self.kind = kind              # "car" or "truck"
        self.cut_in_target_x = cut_in_target_x
        self.can_honk = can_honk
        self.vx = 0.0

        if kind == "truck":
            self.width_m = 2.4
            self.length_m = 7.2
            self.color = (195, 155, 65)
        else:
            self.width_m = 1.85
            self.length_m = 4.4
            self.color = random.choice([
                (70, 150, 220), (210, 75, 75), (85, 190, 120),
                (180, 185, 195), (155, 105, 215)
            ])

    def step(self, dt):
        # Advance longitudinal position (v_rel < 0 means vehicle closes distance toward ego)
        self.y += self.v_rel * dt

        # Smooth lateral lane-change maneuver if cut-in is active
        if self.cut_in_target_x is not None:
            err = self.cut_in_target_x - self.x
            if abs(err) > 0.05:
                desired_vx = max(-2.6, min(2.6, err * 2.4))
                self.vx += (desired_vx - self.vx) * min(1.0, 6.0 * dt)
                self.x += self.vx * dt
            else:
                self.x = self.cut_in_target_x
                self.vx = 0.0
                self.cut_in_target_x = None


def simulate_radar_scan(vehicles, eff_phi_deg):
    """Generates realistic 2D radar hits + lean-induced asphalt clutter returns."""
    detections = []
    phi_rad = math.radians(eff_phi_deg)

    # 1. Raycast 57 beams across 140-deg rear FOV against vehicle bounding boxes
    for az_deg in np.linspace(-70.0, 70.0, 57):
        az = math.radians(az_deg)
        sin_az = math.sin(az)
        cos_az = math.cos(az)

        best_d = 30.1
        best_veh = None
        for v in vehicles:
            hw = v.width_m * 0.5
            hl = v.length_m * 0.5
            # Check sample points along ray from 0.5m to 30m
            for d in np.linspace(0.6, 30.0, 60):
                rx = -d * sin_az
                ry = d * cos_az
                if abs(rx - v.x) <= hw and abs(ry - v.y) <= hl:
                    if d < best_d:
                        best_d = d
                        best_veh = v
                    break

        if best_veh is not None and best_d <= 30.0:
            # Sensor-frame elevation near vehicle bumper/body height
            z_s = random.uniform(-0.15, 0.35)
            depth = math.hypot(best_d, z_s)
            alt = math.atan2(z_s, best_d)
            v_noise = best_veh.v_rel + random.uniform(-0.15, 0.15)
            detections.append((depth, az, alt, v_noise))

    # 2. Simulate road-surface clutter strikes when leaning into a turn
    if abs(eff_phi_deg) > 4.0:
        lean_sign = 1.0 if eff_phi_deg > 0 else -1.0
        num_clutter = int(abs(eff_phi_deg) * 0.9)
        for _ in range(num_clutter):
            # Inside-of-turn azimuth beams dip toward the asphalt
            az = math.radians(lean_sign * random.uniform(12.0, 65.0))
            d_horiz = random.uniform(2.0, 14.0)
            # World height near ground (0.02m to 0.22m < GROUND_Z_THRESH)
            z_w_target = random.uniform(0.02, 0.22)
            x_bike = -d_horiz * math.sin(az)
            # Solve z_s so transformed z_w lands on the road surface
            z_s = (z_w_target - H_MOUNT + x_bike * math.sin(phi_rad)) / max(0.3, math.cos(phi_rad))
            depth = math.hypot(d_horiz, z_s)
            alt = math.atan2(z_s, d_horiz)
            detections.append((depth, az, alt, -8.0))

    return detections


def spawn_pack(vehicles):
    vehicles.clear()
    specs = [
        (-LANE_WIDTH_M, 4.2, -0.1, "car", None, False),     # Left blind-spot cruiser (Solid Blue)
        (-LANE_WIDTH_M, 13.5, -4.8, "car", None, True),     # Left fast overtake + horn (Amber -> Red)
        (LANE_WIDTH_M, 4.8, 0.0, "car", None, False),       # Right blind-spot cruiser (Solid Blue)
        (LANE_WIDTH_M, 14.5, -5.2, "car", None, True),      # Right fast overtake + horn (Amber -> Red)
        (0.0, 12.0, -3.5, "car", None, True),               # Center rear approaching + horn
        (-LANE_WIDTH_M, -7.5, 0.4, "car", None, False),     # Left lead car ahead
        (LANE_WIDTH_M, -8.5, 0.3, "car", None, False),      # Right lead car ahead
        (-LANE_WIDTH_M, 19.5, -4.2, "car", None, False),    # Second wave left overtaker
    ]
    for x, y, vr, kind, cut_x, honk in specs:
        vehicles.append(TrafficVehicle(x, y, vr, kind, cut_x, honk))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("2D Motorcycle Blind-Spot, IMU Lean & 3-Mic Horn Simulator (60 FPS)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    small_font = pygame.font.SysFont("consolas", 13)
    bold_font = pygame.font.SysFont("consolas", 16, bold=True)

    vehicles = []
    spawn_pack(vehicles)

    kf_l, kf_r = SideKalman(), SideKalman()
    ego_speed_mps = 12.5      # ~45 km/h
    road_scroll_px = 0.0
    phi_deg = 0.0
    manual_lean_deg = 0.0

    left_state = right_state = OFF
    ttc_l = ttc_r = 99.9
    cut_l = cut_r = False
    dropped_clutter = 0
    valid_pts_world = []
    clutter_pts_world = []

    horn_dir, horn_until_ms = "NONE", 0
    next_side = -1            # Alternates -1 (Left) and +1 (Right)
    status_msg = "8-Car Surrounding Pack Active"
    tick = 0

    while True:
        dt = 1.0 / 60.0
        t_ms = int(tick * dt * 1000)
        manual_horn = None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit(0)
                elif event.key == pygame.K_p:
                    spawn_pack(vehicles)
                    status_msg = "Respawned 8-Car Multi-Lane Pack"
                elif event.key == pygame.K_r:
                    vehicles.clear()
                    kf_l.active = kf_r.active = False
                    left_state = right_state = OFF
                    status_msg = "Cleared Road (Test Horn-Only Purple Alerts)"
                elif event.key == pygame.K_s:
                    manual_lean_deg = 0.0
                    status_msg = "Motorcycle Upright (0.0 deg)"
                elif event.key == pygame.K_1:
                    manual_horn = (0.0, -3.0, 3.0)
                    status_msg = "Manual Horn: LEFT"
                elif event.key == pygame.K_2:
                    manual_horn = (-4.0, 0.0, 4.0)
                    status_msg = "Manual Horn: BACK (Both LEDs)"
                elif event.key == pygame.K_3:
                    manual_horn = (0.0, 3.0, 3.0)
                    status_msg = "Manual Horn: RIGHT"
                elif event.key == pygame.K_b:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 4.5, 0.0, "car"))
                    status_msg = f"Spawned Blind-Spot Cruiser ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1
                elif event.key == pygame.K_o:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 14.5, -5.5, "car", can_honk=True))
                    status_msg = f"Spawned Fast Overtake ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1
                elif event.key == pygame.K_k:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 4.2, -1.8, "car", cut_in_target_x=0.0))
                    status_msg = f"Triggered Cut-In ({'LEFT -> EGO' if next_side < 0 else 'RIGHT -> EGO'})"
                    next_side *= -1
                elif event.key == pygame.K_t:
                    side_x = next_side * LANE_WIDTH_M
                    vehicles.append(TrafficVehicle(side_x, 5.2, 0.0, "truck"))
                    manual_horn = (-6.5, next_side * 3.8, 7.5)
                    status_msg = f"Occluded Truck + Rear Horn ({'LEFT' if next_side < 0 else 'RIGHT'})"
                    next_side *= -1
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                click_x_m = (mx - EGO_SX) / PPM
                click_y_m = (my - EGO_SY) / PPM
                if abs(click_x_m) <= 5.5 and -12.0 <= click_y_m <= 22.0:
                    vehicles.append(TrafficVehicle(click_x_m, click_y_m, -2.5, "car"))
                    status_msg = f"Clicked Vehicle at x={click_x_m:+.1f}m, y={click_y_m:+.1f}m"

        keys = pygame.key.get_pressed()
        if keys[pygame.K_a]:
            manual_lean_deg = max(-35.0, manual_lean_deg - 45.0 * dt)
        elif keys[pygame.K_d]:
            manual_lean_deg = min(35.0, manual_lean_deg + 45.0 * dt)

        if keys[pygame.K_w]:
            ego_speed_mps = min(25.0, ego_speed_mps + 8.0 * dt)
        elif keys[pygame.K_x]:
            ego_speed_mps = max(3.0, ego_speed_mps - 10.0 * dt)

        # Complementary IMU roll filter
        gyro_rate = (manual_lean_deg - phi_deg) * 8.0
        phi_deg = 0.92 * (phi_deg + gyro_rate * dt) + 0.08 * manual_lean_deg
        eff_phi_deg = max(-45.0, min(45.0, phi_deg))

        # Step traffic & recycle vehicles that move far past the motorcycle
        for v in vehicles:
            v.step(dt)
            if v.y < -16.0:
                v.y = random.uniform(16.0, 22.0)
                v.x = random.choice([-LANE_WIDTH_M, LANE_WIDTH_M])
                v.v_rel = random.choice([-4.5, -2.5, 0.0])
            elif v.y > 26.0:
                v.y = random.uniform(13.0, 16.0)

        road_scroll_px = (road_scroll_px + ego_speed_mps * PPM * dt) % 60.0

        # 4 Hz Acoustic 3-Mic Horn Classifier (every 15 frames = 250ms)
        if tick % 15 == 0 or manual_horn is not None:
            if manual_horn is not None:
                h_dir, _ = classify_3mic_horn(*manual_horn)
                if h_dir != "NONE":
                    horn_dir, horn_until_ms = h_dir, t_ms + 1100
            else:
                for v in vehicles:
                    if not v.can_honk:
                        continue
                    dist_m = math.hypot(v.x, v.y)
                    if 2.5 <= dist_m <= 11.5 and (t_ms // 1600) % 2 == 0:
                        # rel_x_fwd = -v.y (behind is negative), rel_y_right = v.x
                        h_dir, _ = classify_3mic_horn(-v.y, v.x, dist_m)
                        if h_dir != "NONE":
                            horn_dir, horn_until_ms = h_dir, t_ms + 1100
                            break

        # 20 Hz Radar Scan, IMU Rotation, Clutter Rejection & Kalman Update (every 3 frames = 50ms)
        if tick % 3 == 0:
            detections = simulate_radar_scan(vehicles, eff_phi_deg)
            phi_rad = math.radians(eff_phi_deg)
            left_pts, right_pts = [], []
            valid_pts_world, clutter_pts_world = [], []
            dropped_clutter = 0

            for depth, az, alt, v_rel in detections:
                y_rear = depth * math.cos(alt) * math.cos(az)
                x_bike = -(depth * math.cos(alt) * math.sin(az))
                z_s = depth * math.sin(alt)

                x_w = x_bike * math.cos(phi_rad) + z_s * math.sin(phi_rad)
                z_w = -x_bike * math.sin(phi_rad) + z_s * math.cos(phi_rad) + H_MOUNT

                if z_w < GROUND_Z_THRESH or abs(eff_phi_deg) > LEAN_MAX_DEG:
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
                kf_l.update(best_l[0], best_l[1], best_l[2], 0.05)
            else:
                kf_l.mark_missed()

            if right_pts:
                best_r = min(right_pts, key=lambda p: p[1])
                kf_r.update(best_r[0], best_r[1], best_r[2], 0.05)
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

        # --- RENDERING ---
        screen.fill((28, 34, 28))  # Roadside grass/shoulder

        # 3-Lane Asphalt Highway
        road_w_px = int(3 * LANE_WIDTH_M * PPM + 24)
        road_x0 = EGO_SX - road_w_px // 2
        pygame.draw.rect(screen, (48, 52, 58), (road_x0, 0, road_w_px, HEIGHT))
        pygame.draw.line(screen, (235, 200, 60), (road_x0 + 6, 0), (road_x0 + 6, HEIGHT), 3)
        pygame.draw.line(screen, (235, 200, 60), (road_x0 + road_w_px - 6, 0), (road_x0 + road_w_px - 6, HEIGHT), 3)

        # Dashed Lane Dividers
        for div_x in (EGO_SX - int(0.5 * LANE_WIDTH_M * PPM), EGO_SX + int(0.5 * LANE_WIDTH_M * PPM)):
            y_dash = -60 + int(road_scroll_px)
            while y_dash < HEIGHT:
                pygame.draw.line(screen, (215, 220, 225), (div_x, y_dash), (div_x, y_dash + 30), 2)
                y_dash += 60

        # Shaded Blind-Spot Detection Zones (Left & Right)
        zone_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        z_h = int(ZONE_Y_MAX * PPM)
        z_w = int((LANE_X_MAX - LANE_X_MIN) * PPM)
        l_zx = EGO_SX - int(LANE_X_MAX * PPM)
        r_zx = EGO_SX + int(LANE_X_MIN * PPM)
        pygame.draw.rect(zone_surf, (0, 140, 255, 28), (l_zx, EGO_SY, z_w, z_h))
        pygame.draw.rect(zone_surf, (0, 140, 255, 28), (r_zx, EGO_SY, z_w, z_h))
        screen.blit(zone_surf, (0, 0))
        pygame.draw.rect(screen, (60, 130, 190), (l_zx, EGO_SY, z_w, z_h), 1)
        pygame.draw.rect(screen, (60, 130, 190), (r_zx, EGO_SY, z_w, z_h), 1)

        # Draw Traffic Vehicles
        for v in vehicles:
            vsx = int(EGO_SX + v.x * PPM)
            vsy = int(EGO_SY + v.y * PPM)
            vw = int(v.width_m * PPM)
            vl = int(v.length_m * PPM)
            rect = pygame.Rect(vsx - vw // 2, vsy - vl // 2, vw, vl)
            pygame.draw.rect(screen, v.color, rect, border_radius=5)
            pygame.draw.rect(screen, (20, 22, 26), rect, 2, border_radius=5)
            # Windshield & Taillights
            pygame.draw.rect(screen, (30, 40, 50), (rect.x + 4, rect.y + 6, vw - 8, int(vl * 0.22)), border_radius=2)
            pygame.draw.rect(screen, (255, 50, 50), (rect.x + 3, rect.bottom - 5, 7, 4))
            pygame.draw.rect(screen, (255, 50, 50), (rect.right - 10, rect.bottom - 5, 7, 4))

        # Draw Radar Points (Gray = Rejected Tarmac Clutter, Orange = Valid Target Hits)
        for cx, cy in clutter_pts_world:
            px = int(EGO_SX + cx * PPM)
            py = int(EGO_SY + cy * PPM)
            pygame.draw.circle(screen, (145, 145, 150), (px, py), 3)

        for vx, vy in valid_pts_world:
            px = int(EGO_SX + vx * PPM)
            py = int(EGO_SY + vy * PPM)
            pygame.draw.circle(screen, (255, 110, 20), (px, py), 4)

        # Draw Ego Motorcycle (tilts visually with lean angle)
        bike_surf = pygame.Surface((26, 54), pygame.SRCALPHA)
        pygame.draw.rect(bike_surf, (245, 245, 250), (7, 4, 12, 46), border_radius=5)
        pygame.draw.rect(bike_surf, (220, 40, 40), (9, 14, 8, 18), border_radius=3)
        pygame.draw.line(bike_surf, (200, 205, 210), (2, 16), (24, 16), 3)  # Handlebars
        rot_bike = pygame.transform.rotate(bike_surf, -eff_phi_deg * 0.6)
        screen.blit(rot_bike, rot_bike.get_rect(center=(EGO_SX, EGO_SY)))

        # Top Telemetry HUD
        pygame.draw.rect(screen, (16, 18, 24), (0, 0, WIDTH, 64))
        pygame.draw.line(screen, (65, 75, 90), (0, 64), (WIDTH, 64), 1)
        top_line = (
            f"Speed: {ego_speed_mps * 3.6:4.1f} km/h | Lean: {eff_phi_deg:+5.1f} deg | "
            f"Clutter Dropped: {dropped_clutter:2d} | "
            f"L-TTC: {ttc_l:4.1f}s{' [CUT-IN]' if cut_l else ''} | "
            f"R-TTC: {ttc_r:4.1f}s{' [CUT-IN]' if cut_r else ''} | "
            f"Horn: {horn_dir if t_ms < horn_until_ms else 'NONE'}"
        )
        ctrl_line = "[P]8-CarPack [B]BlindSpot [O]Overtake [K]CutIn [T]Truck+Horn [1/2/3]Horn [A/D/S]Lean [W/X]Spd [Click]AddCar"
        screen.blit(font.render(top_line, True, (240, 245, 250)), (12, 10))
        screen.blit(small_font.render(ctrl_line, True, (145, 210, 255)), (12, 36))

        # Left & Right Handlebar RGB LED Panels
        pygame.draw.rect(screen, (18, 20, 26), (18, HEIGHT - 135, 210, 118), border_radius=10)
        pygame.draw.rect(screen, (75, 85, 100), (18, HEIGHT - 135, 210, 118), 1, border_radius=10)
        pygame.draw.circle(screen, (255, 255, 255), (65, HEIGHT - 82), 28, 2)
        pygame.draw.circle(screen, led_rgb(left_state, t_ms), (65, HEIGHT - 82), 24)
        screen.blit(bold_font.render("LEFT LED", True, (255, 255, 255)), (105, HEIGHT - 102))
        screen.blit(small_font.render(led_label(left_state), True, (200, 210, 220)), (105, HEIGHT - 76))

        pygame.draw.rect(screen, (18, 20, 26), (WIDTH - 228, HEIGHT - 135, 210, 118), border_radius=10)
        pygame.draw.rect(screen, (75, 85, 100), (WIDTH - 228, HEIGHT - 135, 210, 118), 1, border_radius=10)
        pygame.draw.circle(screen, (255, 255, 255), (WIDTH - 181, HEIGHT - 82), 28, 2)
        pygame.draw.circle(screen, led_rgb(right_state, t_ms), (WIDTH - 181, HEIGHT - 82), 24)
        screen.blit(bold_font.render("RIGHT LED", True, (255, 255, 255)), (WIDTH - 142, HEIGHT - 102))
        screen.blit(small_font.render(led_label(right_state), True, (200, 210, 220)), (WIDTH - 142, HEIGHT - 76))

        # Bottom Status Bar
        status_surf = small_font.render(f"Status: {status_msg} | Active Vehicles: {len(vehicles)}", True, (180, 235, 180))
        screen.blit(status_surf, (WIDTH // 2 - status_surf.get_width() // 2, HEIGHT - 28))

        pygame.display.flip()
        clock.tick(60)
        tick += 1


if __name__ == "__main__":
    main()