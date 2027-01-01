/* Safety controller: the only code allowed to move the steering wheel and pedals.
 * Portable C99, no heap, no hardware access: the board's main loop fills sc_in, calls sc_step every 10 ms
 * and applies sc_out. The same file is compiled for the simulator (drive/controller.py). */
#ifndef SAFETY_H
#define SAFETY_H
#include <stdbool.h>
#include <stdint.h>

#define SC_WHEELBASE 2.780f
#define SC_V_MAX 2.24f          /* m/s, 5 mph */
#define SC_V_OVER 0.6f          /* this far above V_MAX is a fault */
#define SC_STEER_MAX 0.55f      /* road-wheel angle, rad */
#define SC_STEER_RATE 0.35f     /* rad/s */
#define SC_LAT_ACC 1.2f         /* m/s^2 */
#define SC_CMD_TIMEOUT 200u     /* ms */
#define SC_THROTTLE_MAX 0.25f
#define SC_ACC_FULL 4.2f         /* m/s^2 at full throttle near standstill: launch force / mass */
#define SC_BRAKE_HOLD 0.30f     /* pedal fraction that holds the car against idle creep */
#define SC_BRAKE_STOP 0.35f
#define SC_BRAKE_ESTOP 0.75f
#define SC_TORQUE_OVERRIDE 3.0f /* N m of driver effort on the steering wheel */

enum { SC_READY = 0, SC_AUTO = 1, SC_STOPPING = 2, SC_ESTOP = 3 };
enum { SC_OK = 0, SC_F_LINK, SC_F_AUTONOMY, SC_F_SPEED_SENSOR, SC_F_STEER_SENSOR, SC_F_STEER_TRACK,
       SC_F_OVERSPEED, SC_F_ESTOP };

typedef struct {
    uint32_t now_ms;
    float speed, steer;         /* measured: wheel speed m/s, road-wheel angle rad (left positive) */
    float driver_torque;        /* N m */
    uint8_t speed_ok, steer_ok;
    uint8_t estop;              /* button pressed, or its wire broken */
    uint8_t enable;             /* dash button */
    uint8_t driver_brake;       /* force sensor on the pedal face: the driver's foot, not the actuator */
} sc_in;

typedef struct {
    float steer, throttle, brake;       /* rad, 0..1, 0..1 */
    uint8_t steer_on, pedals_on;        /* 0 = actuator released, the driver has it */
    uint8_t mode, fault;
} sc_out;

typedef struct {
    uint8_t mode, fault, enable_prev, foot_down, have_cmd, counter, healthy;
    uint32_t last_ms, cmd_ms, torque_ms, track_ms, stop_ms;
    uint8_t started;
    float cmd_steer, cmd_speed, steer_t, integ, brake;
} sc_state;

void sc_init(sc_state *s);
/* Command frame, 8 bytes, CAN id 0x100: steer i16 0.1 mrad | speed u16 mm/s | flags u8 (1 = healthy) | 0 |
 * counter u8 | CRC-8 (poly 0x1D, init 0xFF, xor 0xFF) of bytes 0..6. Little endian. Returns true if accepted. */
bool sc_receive(sc_state *s, const uint8_t f[8], uint32_t now_ms);
void sc_step(sc_state *s, const sc_in *in, sc_out *out);
uint8_t sc_crc8(const uint8_t *p, uint32_t n);
uint32_t sc_state_size(void);
#endif
