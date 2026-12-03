#include "wokwi-api.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  uart_dev_t uart;
  uint32_t frame_num;
  uint8_t tx_buf[64];
  uint32_t active_attr;
  uint32_t x_attr;
  uint32_t y_attr;
  uint32_t z_attr;
  uint32_t v_attr;
} chip_state_t;

static void put_u32(uint8_t *dst, uint32_t v) { memcpy(dst, &v, 4); }
static void put_f32(uint8_t *dst, float v)    { memcpy(dst, &v, 4); }

static void on_radar_frame_timer(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  bool active = (attr_read_float(chip->active_attr) >= 0.5f);

  uint32_t num_obj   = active ? 1 : 0;
  uint32_t num_tlvs  = active ? 1 : 0;
  uint32_t total_len = active ? 64 : 40;

  static const uint8_t magic[8] = { 0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07 };
  memcpy(&chip->tx_buf[0], magic, 8);

  put_u32(&chip->tx_buf[8],  0x03050004);
  put_u32(&chip->tx_buf[12], total_len);
  put_u32(&chip->tx_buf[16], 0x000A1843);
  put_u32(&chip->tx_buf[20], ++chip->frame_num);
  put_u32(&chip->tx_buf[24], 0);
  put_u32(&chip->tx_buf[28], num_obj);
  put_u32(&chip->tx_buf[32], num_tlvs);
  put_u32(&chip->tx_buf[36], 0);

  if (active) {
    put_u32(&chip->tx_buf[40], 1);
    put_u32(&chip->tx_buf[44], 16);
    put_f32(&chip->tx_buf[48], attr_read_float(chip->x_attr));
    put_f32(&chip->tx_buf[52], attr_read_float(chip->y_attr));
    put_f32(&chip->tx_buf[56], attr_read_float(chip->z_attr));
    put_f32(&chip->tx_buf[60], attr_read_float(chip->v_attr));
  }

  uart_write(chip->uart, chip->tx_buf, total_len);
}

void chip_init(void) {
  chip_state_t *chip = calloc(1, sizeof(chip_state_t));
  chip->active_attr = attr_init_float("targetActive", 0.0f);
  chip->x_attr      = attr_init_float("targetX", -1.6f);
  chip->y_attr      = attr_init_float("targetY",  5.0f);
  chip->z_attr      = attr_init_float("targetZ",  0.0f);
  chip->v_attr      = attr_init_float("targetVel", 0.0f);

  const uart_config_t uart_cfg = {
    .tx        = pin_init("TX", OUTPUT),
    .rx        = pin_init("RX", INPUT),
    .baud_rate = 115200,
    .user_data = chip,
  };
  chip->uart = uart_init(&uart_cfg);

  const timer_config_t timer_cfg = {
    .callback  = on_radar_frame_timer,
    .user_data = chip,
  };
  timer_t t = timer_init(&timer_cfg);
  timer_start(t, 50000, true);
}