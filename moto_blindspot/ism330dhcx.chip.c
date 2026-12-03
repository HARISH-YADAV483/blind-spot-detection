#include "wokwi-api.h"
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#define ISM330DHCX_ADDR 0x6A
#define REG_WHO_AM_I    0x0F
#define WHO_AM_I_VAL    0x6B

typedef struct {
  uint8_t regs[128];
  uint8_t reg_addr;
  bool expect_reg_addr;
  uint32_t roll_attr;
  uint32_t gyro_attr;
} chip_state_t;

static void write_i16_le(uint8_t *buf, int16_t val) {
  buf[0] = (uint8_t)(val & 0xFF);
  buf[1] = (uint8_t)((val >> 8) & 0xFF);
}

static void refresh_imu_regs(chip_state_t *chip) {
  float roll_deg   = attr_read_float(chip->roll_attr);
  float gyro_x_dps = attr_read_float(chip->gyro_attr);
  float phi        = roll_deg * 0.0174532925f;

  int16_t gx = (int16_t)(gyro_x_dps * 114.2857f);
  int16_t ay = (int16_t)(sinf(phi) * 16393.44f);
  int16_t az = (int16_t)(cosf(phi) * 16393.44f);

  write_i16_le(&chip->regs[0x22], gx);
  write_i16_le(&chip->regs[0x24], 0);
  write_i16_le(&chip->regs[0x26], 0);
  write_i16_le(&chip->regs[0x28], 0);
  write_i16_le(&chip->regs[0x2A], ay);
  write_i16_le(&chip->regs[0x2C], az);
}

static bool on_i2c_connect(void *user_data, uint32_t address, bool read) {
  chip_state_t *chip = (chip_state_t *)user_data;
  if (address != ISM330DHCX_ADDR) return false;
  if (read) refresh_imu_regs(chip);
  else chip->expect_reg_addr = true;
  return true;
}

static uint8_t on_i2c_read(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  uint8_t val = chip->regs[chip->reg_addr & 0x7F];
  chip->reg_addr = (chip->reg_addr + 1) & 0x7F;
  return val;
}

static bool on_i2c_write(void *user_data, uint8_t data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  if (chip->expect_reg_addr) {
    chip->reg_addr = data & 0x7F;
    chip->expect_reg_addr = false;
  } else {
    if (chip->reg_addr != REG_WHO_AM_I) chip->regs[chip->reg_addr & 0x7F] = data;
    chip->reg_addr = (chip->reg_addr + 1) & 0x7F;
  }
  return true;
}

void chip_init(void) {
  chip_state_t *chip = calloc(1, sizeof(chip_state_t));
  chip->regs[REG_WHO_AM_I] = WHO_AM_I_VAL;
  chip->roll_attr = attr_init_float("roll_deg", 0.0f);
  chip->gyro_attr = attr_init_float("gyro_x_dps", 0.0f);

  const i2c_config_t i2c_cfg = {
    .address   = ISM330DHCX_ADDR,
    .scl       = pin_init("SCL", INPUT),
    .sda       = pin_init("SDA", INPUT),
    .connect   = on_i2c_connect,
    .read      = on_i2c_read,
    .write     = on_i2c_write,
    .user_data = chip,
  };
  i2c_init(&i2c_cfg);
}