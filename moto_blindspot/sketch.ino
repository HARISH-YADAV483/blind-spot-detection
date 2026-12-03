#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_NeoPixel.h>
#include <math.h>
#include <string.h>

#define I2C_SDA         8
#define I2C_SCL         9
#define ISM330DHCX_ADDR 0x6A

#define RADAR_RX_PIN    18
#define RADAR_TX_PIN    19
#define RADAR_BAUD      115200

#define NEOPIXEL_PIN    10
#define NUM_LEDS        2

#define BTN_MIC_L       15
#define BTN_MIC_B       16
#define BTN_MIC_R       17

const float H_MOUNT          = 0.85f;
const float GROUND_Z_THRESH  = 0.25f;
const float LEAN_MAX_DEG     = 40.0f;
const float LANE_X_MIN       = 0.60f;
const float LANE_X_MAX       = 3.80f;
const float ZONE_Y_MAX       = 15.0f;
const float HORN_CONF_THRESH = 0.82f;

enum LedState {
  LED_OFF = 0,
  LED_BLUE,
  LED_AMBER,
  LED_PURPLE_FLASH,
  LED_RED_FLASH
};

enum HornDir {
  HORN_NONE = 0, HORN_LEFT, HORN_RIGHT, HORN_BACK, HORN_REAR_LEFT, HORN_REAR_RIGHT
};

struct RadarTarget {
  float x, y, z, v_rel;
};

struct SharedAcousticState {
  bool active;
  HornDir dir;
  float confidence;
  uint32_t timestampMs;
};

portMUX_TYPE acousticMux = portMUX_INITIALIZER_UNLOCKED;
SharedAcousticState sharedHorn = { false, HORN_NONE, 0.0f, 0 };

Adafruit_NeoPixel leds(NUM_LEDS, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);
HardwareSerial RadarSerial(2);

void ism330WriteReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(ISM330DHCX_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

uint8_t ism330ReadReg(uint8_t reg) {
  Wire.beginTransmission(ISM330DHCX_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(ISM330DHCX_ADDR, 1, true);
  return Wire.available() ? Wire.read() : 0x00;
}

bool ism330Init() {
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);
  if (ism330ReadReg(0x0F) != 0x6B) return false;
  ism330WriteReg(0x10, 0x40);
  ism330WriteReg(0x11, 0x40);
  ism330WriteReg(0x12, 0x44);
  return true;
}

bool ism330Read(float &ay_g, float &az_g, float &gx_dps) {
  Wire.beginTransmission(ISM330DHCX_ADDR);
  Wire.write(0x22);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(ISM330DHCX_ADDR, 12, true) < 12) return false;

  uint8_t b[12];
  for (int i = 0; i < 12; i++) b[i] = Wire.read();

  int16_t gx = (int16_t)((b[1]  << 8) | b[0]);
  int16_t ay = (int16_t)((b[9]  << 8) | b[8]);
  int16_t az = (int16_t)((b[11] << 8) | b[10]);

  gx_dps = gx * 0.00875f;
  ay_g   = ay * 0.000061f;
  az_g   = az * 0.000061f;
  return true;
}

static const uint8_t TI_MAGIC[8] = { 0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07 };

class Awr1843Parser {
public:
  bool pollFrame(RadarTarget *outTargets, int maxTargets, int &outCount) {
    while (RadarSerial.available()) {
      uint8_t c = RadarSerial.read();
      if (state == WAIT_MAGIC) {
        if (c == TI_MAGIC[idx]) {
          buf[idx++] = c;
          if (idx == 8) state = READ_HDR;
        } else {
          idx = (c == TI_MAGIC[0]) ? 1 : 0;
          if (idx == 1) buf[0] = c;
        }
      } else if (state == READ_HDR) {
        buf[idx++] = c;
        if (idx == 40) {
          memcpy(&packetLen, &buf[12], 4);
          if (packetLen < 40 || packetLen > sizeof(buf)) {
            reset();
          } else if (packetLen == 40) {
            outCount = 0;
            reset();
            return true;
          } else {
            state = READ_BODY;
          }
        }
      } else if (state == READ_BODY) {
        buf[idx++] = c;
        if (idx >= packetLen) {
          outCount = parseTLVs(outTargets, maxTargets);
          reset();
          return true;
        }
      }
    }
    return false;
  }

private:
  enum { WAIT_MAGIC, READ_HDR, READ_BODY } state = WAIT_MAGIC;
  uint8_t buf[512];
  uint32_t idx = 0, packetLen = 0;

  void reset() { state = WAIT_MAGIC; idx = 0; packetLen = 0; }

  int parseTLVs(RadarTarget *outTargets, int maxTargets) {
    uint32_t numTLVs = 0;
    memcpy(&numTLVs, &buf[32], 4);
    uint32_t pos = 40;
    int count = 0;

    for (uint32_t t = 0; t < numTLVs && pos + 8 <= packetLen; t++) {
      uint32_t tlvType = 0, tlvLen = 0;
      memcpy(&tlvType, &buf[pos], 4);
      memcpy(&tlvLen,  &buf[pos + 4], 4);
      pos += 8;

      if (tlvType == 1 && pos + tlvLen <= packetLen) {
        int n = tlvLen / 16;
        for (int i = 0; i < n && count < maxTargets; i++) {
          uint32_t off = pos + i * 16;
          memcpy(&outTargets[count].x,     &buf[off],      4);
          memcpy(&outTargets[count].y,     &buf[off + 4],  4);
          memcpy(&outTargets[count].z,     &buf[off + 8],  4);
          memcpy(&outTargets[count].v_rel, &buf[off + 12], 4);
          count++;
        }
      }
      pos += tlvLen;
    }
    return count;
  }
};

struct SideKalman {
  float x = 0, y = 15, vx = 0, vy = 0, ax = 0, ay = 0;
  bool active = false;
  int age = 0, misses = 0;

  void update(float mx, float my, float mv_rel, float dt) {
    if (!active) {
      x = mx; y = my; vx = 0; vy = mv_rel; ax = 0; ay = 0;
      active = true; age = 1; misses = 0;
      return;
    }
    float xp = x + vx * dt + 0.5f * ax * dt * dt;
    float yp = y + vy * dt + 0.5f * ay * dt * dt;
    float vxp = vx + ax * dt;
    float vyp = vy + ay * dt;

    float ex = mx - xp;
    float ey = my - yp;
    float ev = mv_rel - vyp;

    x  = xp  + 0.45f * ex;
    vx = vxp + (0.25f / dt) * ex;
    ax = 0.85f * ax + (0.04f / (dt * dt)) * ex;

    y  = yp  + 0.40f * ey;
    vy = vyp + 0.55f * ev;
    ay = 0.85f * ay + (0.15f / dt) * ev;

    age++;
    misses = 0;
  }

  void markMissed() {
    if (++misses > 5) { active = false; age = 0; }
  }

  LedState evaluateThreat(float &outTTC, bool &outCutIn) {
    outTTC = 99.9f;
    outCutIn = false;
    if (!active) return LED_OFF;

    outTTC = (vy < -0.5f) ? (y / -vy) : 99.9f;

    for (float tau = 0.1f; tau <= 1.5f; tau += 0.1f) {
      float xf = x + vx * tau + 0.5f * ax * tau * tau;
      float yf = y + vy * tau + 0.5f * ay * tau * tau;

      if (fabs(xf) <= 0.85f && yf >= -1.8f && yf <= 2.2f) {
        if (tau <= 0.8f) { outCutIn = true; return LED_RED_FLASH; }
        return LED_AMBER;
      }
    }

    if (outTTC < 2.5f || vy < -6.0f || y < 1.8f) return LED_RED_FLASH;
    if (outTTC < 4.0f || vy < -2.0f) return LED_AMBER;
    if (y <= 6.5f && fabs(x) <= 2.5f && vy <= 0.5f) return LED_BLUE;
    return LED_OFF;
  }
};

float goertzelPower(const float *buf, int N, float targetHz, float fs) {
  float w = (2.0f * PI * targetHz) / fs;
  float coeff = 2.0f * cosf(w);
  float s0 = 0, s1 = 0, s2 = 0;
  for (int i = 0; i < N; i++) {
    s0 = buf[i] + coeff * s1 - s2;
    s2 = s1; s1 = s0;
  }
  return (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (N * N);
}

float runInt8HornClassifier(const float *buf, int N, float fs) {
  int8_t f[4] = {
    (int8_t)constrain((int)(goertzelPower(buf, N, 120.0f,  fs) * 400.0f), 0, 127),
    (int8_t)constrain((int)(goertzelPower(buf, N, 440.0f,  fs) * 400.0f), 0, 127),
    (int8_t)constrain((int)(goertzelPower(buf, N, 550.0f,  fs) * 400.0f), 0, 127),
    (int8_t)constrain((int)(goertzelPower(buf, N, 1500.0f, fs) * 400.0f), 0, 127)
  };
  const int8_t w[4] = { -18, 52, 54, -22 };
  int32_t acc = -2200;
  for (int i = 0; i < 4; i++) acc += (int32_t)f[i] * (int32_t)w[i];
  return 1.0f / (1.0f + expf(-(acc / 600.0f)));
}

void core1AcousticTask(void *pvParams) {
  const int N = 128;
  const float FS = 4000.0f;
  static float chL[N], chR[N], chB[N];

  for (;;) {
    bool hL = (digitalRead(BTN_MIC_L) == LOW);
    bool hB = (digitalRead(BTN_MIC_B) == LOW);
    bool hR = (digitalRead(BTN_MIC_R) == LOW);

    int lag = hL ? -3 : (hR ? 3 : 0);
    for (int i = 0; i < N; i++) {
      float t = i / FS;
      float noise   = (random(-100, 100) / 1000.0f) + 0.08f * sinf(2 * PI * 120.0f * t);
      float hornNow = 0.70f * sinf(2 * PI * 440.0f * t) + 0.65f * sinf(2 * PI * 550.0f * t);
      float tDel    = (i - abs(lag)) / FS;
      float hornDel = 0.32f * (sinf(2 * PI * 440.0f * tDel) + sinf(2 * PI * 550.0f * tDel));

      chL[i] = noise + (hL ? hornNow : 0) + (hR ? hornDel : 0) + (hB ? 0.35f * hornNow : 0);
      chR[i] = noise + (hR ? hornNow : 0) + (hL ? hornDel : 0) + (hB ? 0.35f * hornNow : 0);
      chB[i] = noise + (hB ? hornNow : 0) + ((hL || hR) ? 0.30f * hornNow : 0);
    }

    float eL = 0, eR = 0, eB = 0;
    for (int i = 0; i < N; i++) {
      eL += chL[i] * chL[i];
      eR += chR[i] * chR[i];
      eB += chB[i] * chB[i];
    }

    const float *dom = (eL >= eR && eL >= eB) ? chL : ((eR >= eB) ? chR : chB);
    float pHorn = runInt8HornClassifier(dom, N, FS);

    if (pHorn >= HORN_CONF_THRESH) {
      int bestLag = 0; float maxC = -1e9f;
      for (int l = -5; l <= 5; l++) {
        float c = 0;
        for (int i = 5; i < N - 5; i++) c += chL[i] * chR[i + l];
        if (c > maxC) { maxC = c; bestLag = l; }
      }

      HornDir dir = HORN_BACK;
      if (eL > 1.4f * eR && eL > 1.3f * eB && bestLag <= 0)      dir = HORN_LEFT;
      else if (eR > 1.4f * eL && eR > 1.3f * eB && bestLag >= 0) dir = HORN_RIGHT;
      else if (eB >= eL && eB >= eR && fabs(eL - eR) < 0.25f * eB) dir = HORN_BACK;
      else if (eL > eR) dir = HORN_REAR_LEFT;
      else if (eR > eL) dir = HORN_REAR_RIGHT;

      taskENTER_CRITICAL(&acousticMux);
      sharedHorn = { true, dir, pHorn, millis() };
      taskEXIT_CRITICAL(&acousticMux);
    }
    vTaskDelay(pdMS_TO_TICKS(250));
  }
}

LedState escalateWithHorn(LedState base) {
  return (base == LED_OFF) ? LED_PURPLE_FLASH : LED_RED_FLASH;
}

uint32_t stateToColor(LedState st, bool f3, bool f5) {
  switch (st) {
    case LED_BLUE:         return leds.Color(0, 80, 255);
    case LED_AMBER:        return leds.Color(255, 130, 0);
    case LED_PURPLE_FLASH: return f3 ? leds.Color(180, 0, 255) : 0;
    case LED_RED_FLASH:    return f5 ? leds.Color(255, 0, 0)   : 0;
    default:               return 0;
  }
}

const char* stateStr(LedState st) {
  switch (st) {
    case LED_BLUE: return "BLUE"; case LED_AMBER: return "AMBER";
    case LED_PURPLE_FLASH: return "PURPLE_3Hz"; case LED_RED_FLASH: return "RED_5Hz";
    default: return "OFF";
  }
}

const char* hornStr(HornDir d) {
  switch (d) {
    case HORN_LEFT: return "LEFT"; case HORN_RIGHT: return "RIGHT";
    case HORN_BACK: return "BACK"; case HORN_REAR_LEFT: return "REAR-L";
    case HORN_REAR_RIGHT: return "REAR-R"; default: return "NONE";
  }
}

void core0SafetyTask(void *pvParams) {
  if (!ism330Init()) {
    Serial.println("[ERR] ISM330DHCX WHO_AM_I failed!");
  } else {
    Serial.println("[OK] ISM330DHCX detected (WHO_AM_I=0x6B). Calibrating baseline (2s)...");
  }

  float baseAngle = 0.0f, baseGx = 0.0f;
  for (int i = 0; i < 200; i++) {
    float ay, az, gx;
    if (ism330Read(ay, az, gx)) {
      baseAngle += atan2f(ay, az) * RAD_TO_DEG;
      baseGx    += gx;
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
  baseAngle /= 200.0f;
  baseGx    /= 200.0f;
  Serial.printf("[READY] ISM330DHCX roll baseline=%.2f deg\n", baseAngle);

  Awr1843Parser parser;
  SideKalman kfL, kfR;
  float phiDeg = 0.0f;
  LedState leftState = LED_OFF, rightState = LED_OFF;
  bool clutterDropped = false;
  float lastZw = H_MOUNT;

  uint32_t lastImuMs = millis(), lastPrintMs = millis();

  for (;;) {
    uint32_t now = millis();

    if (now - lastImuMs >= 10) {
      float dt = (now - lastImuMs) * 0.001f;
      lastImuMs = now;
      float ay, az, gx;
      if (ism330Read(ay, az, gx)) {
        float phiAcc = atan2f(ay, az) * RAD_TO_DEG - baseAngle;
        phiDeg = 0.92f * (phiDeg + (gx - baseGx) * dt) + 0.08f * phiAcc;
      }
    }

    RadarTarget targets[4];
    int nTargets = 0;
    if (parser.pollFrame(targets, 4, nTargets)) {
      bool seenL = false, seenR = false;
      clutterDropped = false;
      float phiRad = phiDeg * DEG_TO_RAD;

      for (int i = 0; i < nTargets; i++) {
        float x_w =  targets[i].x * cosf(phiRad) + targets[i].z * sinf(phiRad);
        float y_w =  targets[i].y;
        float z_w = -targets[i].x * sinf(phiRad) + targets[i].z * cosf(phiRad) + H_MOUNT;
        lastZw = z_w;

        if (z_w < GROUND_Z_THRESH || fabs(phiDeg) > LEAN_MAX_DEG) {
          clutterDropped = true;
          continue;
        }
        if (fabs(x_w) < LANE_X_MIN || fabs(x_w) > LANE_X_MAX || y_w < 0.2f || y_w > ZONE_Y_MAX) {
          continue;
        }

        if (x_w < 0.0f) { kfL.update(x_w, y_w, targets[i].v_rel, 0.05f); seenL = true; }
        else            { kfR.update(x_w, y_w, targets[i].v_rel, 0.05f); seenR = true; }
      }

      if (!seenL) kfL.markMissed();
      if (!seenR) kfR.markMissed();

      float ttcL = 99.9f, ttcR = 99.9f;
      bool cutL = false, cutR = false;
      leftState  = kfL.evaluateThreat(ttcL, cutL);
      rightState = kfR.evaluateThreat(ttcR, cutR);

      SharedAcousticState hornCopy;
      taskENTER_CRITICAL(&acousticMux);
      hornCopy = sharedHorn;
      taskEXIT_CRITICAL(&acousticMux);

      bool hornValid = hornCopy.active && ((now - hornCopy.timestampMs) < 1000);
      if (hornValid) {
        if (hornCopy.dir == HORN_LEFT || hornCopy.dir == HORN_REAR_LEFT) {
          leftState = escalateWithHorn(leftState);
        } else if (hornCopy.dir == HORN_RIGHT || hornCopy.dir == HORN_REAR_RIGHT) {
          rightState = escalateWithHorn(rightState);
        } else if (hornCopy.dir == HORN_BACK) {
          leftState  = escalateWithHorn(leftState);
          rightState = escalateWithHorn(rightState);
        }
      }

      if (now - lastPrintMs >= 300) {
        lastPrintMs = now;
        Serial.printf(
          "Lean:%+5.1f° z_w:%4.2fm%s | L:[%s TTC:%4.1f%s] | R:[%s TTC:%4.1f%s] | Horn:%s\n",
          phiDeg, lastZw, clutterDropped ? "(CLUTTER)" : "",
          stateStr(leftState),  ttcL, cutL ? " CUT-IN" : "",
          stateStr(rightState), ttcR, cutR ? " CUT-IN" : "",
          hornValid ? hornStr(hornCopy.dir) : "NONE"
        );
      }
    }

    bool f3 = ((now / 167) % 2) == 0;
    bool f5 = ((now / 100) % 2) == 0;
    leds.setPixelColor(0, stateToColor(leftState,  f3, f5));
    leds.setPixelColor(1, stateToColor(rightState, f3, f5));
    leds.show();

    vTaskDelay(pdMS_TO_TICKS(5));
  }
}

void setup() {
  Serial.begin(115200);
  RadarSerial.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);

  pinMode(BTN_MIC_L, INPUT_PULLUP);
  pinMode(BTN_MIC_B, INPUT_PULLUP);
  pinMode(BTN_MIC_R, INPUT_PULLUP);

  leds.begin();
  leds.setBrightness(200);
  leds.clear();
  leds.show();

  xTaskCreatePinnedToCore(core0SafetyTask,   "Core0_Safety", 8192, NULL, 2, NULL, 0);
  xTaskCreatePinnedToCore(core1AcousticTask, "Core1_TinyML", 8192, NULL, 1, NULL, 1);
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));
}