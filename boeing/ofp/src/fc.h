/* 767 lab flight control program (simulation only). Portable C99: no heap, no I/O, no operating system.
 * The caller fills fc_in and fc_targets, calls fc_step every 20 ms, and applies fc_out.
 * Tags like [HLR-001] trace the code to requirements.toml; verify.py checks them. */
#ifndef FC_H
#define FC_H
#include <stdbool.h>
#include <stdint.h>

#define FC_HZ 50u
#define FC_DT 0.02f

#define FC_WARN_AIRSPEED 1u
#define FC_WARN_AOA 2u
#define FC_WARN_STALL 4u
#define FC_WARN_ENGINE 8u
#define FC_WARN_DISENGAGED 16u

/* Every member is 32 bits wide, so there is no padding and ofp.py can mirror the layout. */
typedef struct {
    float airspeed_kt[3];
    float aoa_deg[2];
    float alt_ft, vs_fpm, mach, tas_kt;
    float roll_deg, pitch_deg, heading_deg;
    float roll_rate, pitch_rate, yaw_rate;      /* deg/s */
    float ny;                                   /* side acceleration, g, right positive */
    float n1[2];                                /* engine speed, 0..1, left then right */
} fc_in;

typedef struct {
    float alt_ft, speed_kt, heading_deg, flaps_deg;
} fc_targets;

typedef struct {
    float aileron, elevator, rudder, trim;      /* -1..1: roll right, pitch up, yaw right, nose up */
    float throttle, flaps_deg;                  /* 0..1, 0..30 */
    float speed_kt, vs_cmd, pitch_cmd, bank_cmd; /* what the program is using and asking for: for display and test */
    uint32_t warnings;                          /* FC_WARN_ bits */
} fc_out;

typedef struct {
    bool started, disengaged;
    bool ias_failed[3];
    uint32_t ias_ticks[3], lost_ticks, invalid_ticks, engine_ticks;
    float speed, accel, throttle0, aoa_path;
    float i_pitch, i_roll, i_yaw, i_thr, i_vs;
    fc_out last;
} fc_state;

void fc_init(fc_state *s);
void fc_step(fc_state *s, const fc_in *in, const fc_targets *t, fc_out *out);
uint32_t fc_sizes(uint32_t which);              /* 0 fc_in, 1 fc_targets, 2 fc_out, 3 fc_state */
#endif
