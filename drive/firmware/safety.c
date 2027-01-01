#include "safety.h"
#include <math.h>
#include <string.h>

static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

uint32_t sc_state_size(void) { return (uint32_t)sizeof(sc_state); }

uint8_t sc_crc8(const uint8_t *p, uint32_t n) {
    uint8_t c = 0xFF;
    while (n--) {
        c ^= *p++;
        for (int i = 0; i < 8; i++) c = (uint8_t)((c & 0x80) ? (c << 1) ^ 0x1D : c << 1);
    }
    return c ^ 0xFF;
}

void sc_init(sc_state *s) { memset(s, 0, sizeof *s); }

bool sc_receive(sc_state *s, const uint8_t f[8], uint32_t now) {
    if (sc_crc8(f, 7) != f[7]) return false;
    /* A repeated or older counter is a frozen or replayed sender. The count may only restart outside AUTO. */
    uint8_t step = (uint8_t)(f[6] - s->counter);
    bool restart = s->mode != SC_AUTO && now - s->cmd_ms > 500u;
    if (s->have_cmd && !restart && (step == 0 || step >= 128)) return false;
    s->have_cmd = 1;
    s->counter = f[6];
    s->cmd_ms = now;
    s->cmd_steer = (float)(int16_t)(uint16_t)(f[0] | (f[1] << 8)) * 1e-4f;
    s->cmd_speed = (float)(uint16_t)(f[2] | (f[3] << 8)) * 1e-3f;
    s->healthy = f[4] & 1u;
    return true;
}

static void enter(sc_state *s, uint8_t mode, uint8_t fault, uint32_t now) {
    s->mode = mode;
    s->fault = fault;
    s->stop_ms = now;
    s->integ = 0.0f;
}

/* First thing wrong that must end automatic driving, or SC_OK. */
static uint8_t check(sc_state *s, const sc_in *in) {
    if (!in->speed_ok || !isfinite(in->speed)) return SC_F_SPEED_SENSOR;
    if (!in->steer_ok || !isfinite(in->steer)) return SC_F_STEER_SENSOR;
    if (!s->have_cmd || in->now_ms - s->cmd_ms > SC_CMD_TIMEOUT) return SC_F_LINK;
    if (!s->healthy) return SC_F_AUTONOMY;
    if (in->speed > SC_V_MAX + SC_V_OVER) return SC_F_OVERSPEED;
    return SC_OK;
}

void sc_step(sc_state *s, const sc_in *in, sc_out *out) {
    const uint32_t now = in->now_ms;
    float dt = s->started ? (float)(now - s->last_ms) * 1e-3f : 0.01f;
    dt = clampf(dt, 0.0f, 0.05f);
    s->last_ms = now;
    s->started = 1;
    const bool pressed = in->enable && !s->enable_prev;
    s->enable_prev = in->enable;
    const bool stopped = in->speed_ok && isfinite(in->speed) && in->speed < 0.1f;

    /* Driver effort on the wheel, held for 50 ms so a bump does not count. */
    if (!(fabsf(in->driver_torque) > SC_TORQUE_OVERRIDE)) s->torque_ms = now;
    const bool grabbed = now - s->torque_ms >= 50u;

    if (in->estop) {
        if (s->mode != SC_ESTOP) enter(s, SC_ESTOP, SC_F_ESTOP, now);
    } else if (s->mode == SC_ESTOP) {
        /* Reset is deliberate: button out, stopped, foot on the brake, press enable. It never resumes driving. */
        if (stopped && in->driver_brake && pressed) enter(s, SC_READY, SC_OK, now);
    } else if (s->mode == SC_READY) {
        /* Start is also deliberate: stopped, foot on the brake, press enable; the car moves once the foot lifts. */
        if (pressed && stopped && in->driver_brake && !grabbed && check(s, in) == SC_OK) {
            enter(s, SC_AUTO, SC_OK, now);
            s->foot_down = 1;
            s->steer_t = in->steer;
            s->track_ms = now;
            s->brake = SC_BRAKE_HOLD;
        }
    } else {
        if (!in->driver_brake) s->foot_down = 0;
        if (grabbed || (in->driver_brake && !s->foot_down)) {
            enter(s, SC_READY, s->mode == SC_STOPPING ? s->fault : (uint8_t)SC_OK, now);
        } else if (s->mode == SC_AUTO) {
            uint8_t f = check(s, in);
            if (f == SC_OK) {
                if (fabsf(s->steer_t - in->steer) < 0.15f) s->track_ms = now;
                if (now - s->track_ms > 400u) f = SC_F_STEER_TRACK;
            }
            if (f != SC_OK) enter(s, SC_STOPPING, f, now);
        }
    }

    memset(out, 0, sizeof *out);
    out->mode = s->mode;
    out->fault = s->fault;
    if (s->mode == SC_READY) {
        s->brake = 0.0f;
        return;                                 /* everything released */
    }
    out->pedals_on = 1;
    if (s->mode == SC_ESTOP) {
        out->brake = s->brake = SC_BRAKE_ESTOP;
        return;                                 /* steering released to the driver */
    }
    out->steer_on = 1;
    if (s->mode == SC_STOPPING) {               /* straight to the brake, steering held; stays until the driver acts */
        const bool late = now - s->stop_ms > 3000u && !stopped;
        s->brake = fmaxf(s->brake, late ? SC_BRAKE_ESTOP : SC_BRAKE_STOP);
        out->brake = s->brake;
        out->steer = s->steer_t;
        return;
    }

    /* AUTO: rate-limited steering, then speed control within the limits above. */
    const float want = clampf(s->cmd_steer, -SC_STEER_MAX, SC_STEER_MAX);
    s->steer_t += clampf(want - s->steer_t, -SC_STEER_RATE * dt, SC_STEER_RATE * dt);
    out->steer = s->steer_t;
    const float curv = tanf(fmaxf(fabsf(s->steer_t), fabsf(in->steer))) / SC_WHEELBASE;
    float vt = fminf(s->cmd_speed, SC_V_MAX);
    if (curv > 1e-3f) vt = fminf(vt, sqrtf(SC_LAT_ACC / curv));
    if (s->foot_down) vt = 0.0f;
    if (vt < 0.05f && in->speed < 0.15f) {      /* hold against idle creep */
        s->integ = 0.0f;
        s->brake = fminf(SC_BRAKE_HOLD, s->brake + 0.8f * dt);
        out->brake = s->brake;
        return;
    }
    const float e = vt - in->speed;
    const float a = clampf(1.1f * e, -2.5f, 0.6f);
    if (vt < 0.05f) s->integ = fminf(s->integ, 0.0f);
    if (a > -2.5f && a < 0.6f)                  /* no wind-up while the request is at its limit */
        s->integ = clampf(s->integ + 0.25f * e * dt, -0.5f, 0.5f);
    const float u = a + s->integ;               /* m/s^2 asked of the car */
    if (u >= 0.0f) out->throttle = fminf(u / SC_ACC_FULL, SC_THROTTLE_MAX);
    else out->brake = fminf(-u / 8.0f, 0.5f);
    s->brake = out->brake;
}
