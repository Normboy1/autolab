#include "fc.h"
#include <math.h>
#include <string.h>

#define DEG 57.29578f
#define G_KT_S 19.0626f                 /* gravity in knots per second */
#define FPM_PER_KT 101.2686f
#define VMO_KT 360.0f
#define MMO 0.86f
#define SPEED_MARGIN 5.0f
#define IAS_MIN 30.0f
#define IAS_MAX 450.0f
#define IAS_MISCOMPARE 10.0f
#define AOA_MISCOMPARE 4.0f
#define AOA_LIMIT 11.0f
#define TICKS_1S 50u
#define TICKS_HALF_S 25u
#define TICKS_2S 100u

typedef struct { float value, lo, hi; } ranged;

static float clampf(float x, float lo, float hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }

/* False for NaN as well: every comparison with NaN is false. */
static bool in_range(float x, float lo, float hi) { return (x >= lo) && (x <= hi); }

static float wrap180(float a) {
    const float r = fmodf(a + 180.0f, 360.0f);
    return (r < 0.0f) ? (r + 180.0f) : (r - 180.0f);
}

static float median3(float a, float b, float c) { return fmaxf(fminf(a, b), fminf(fmaxf(a, b), c)); }

/* True once cond has held for limit consecutive steps. */
static bool persists(uint32_t *ticks, bool cond, uint32_t limit) {
    if (!cond) {
        *ticks = 0u;
        return false;
    }
    if (*ticks < limit) {
        (*ticks)++;
    }
    return *ticks >= limit;
}

/* [HLR-007] Every single-source input and target must be finite and physically possible. */
static bool inputs_valid(const fc_in *in, const fc_targets *t) {
    const ranged r[] = {
        {in->alt_ft, -1000.0f, 50000.0f}, {in->vs_fpm, -20000.0f, 20000.0f}, {in->mach, 0.0f, 1.0f}, {in->tas_kt, 30.0f, 700.0f},
        {in->roll_deg, -180.0f, 180.0f}, {in->pitch_deg, -90.0f, 90.0f}, {in->heading_deg, 0.0f, 360.0f},
        {in->roll_rate, -100.0f, 100.0f}, {in->pitch_rate, -100.0f, 100.0f}, {in->yaw_rate, -100.0f, 100.0f},
        {in->ny, -3.0f, 3.0f}, {in->n1[0], -0.05f, 1.2f}, {in->n1[1], -0.05f, 1.2f},
        {t->alt_ft, -1e6f, 1e6f}, {t->speed_kt, -1e6f, 1e6f}, {t->heading_deg, -1e4f, 1e4f}, {t->flaps_deg, -1e4f, 1e4f}};
    bool ok = true;
    for (uint32_t i = 0u; i < (uint32_t)(sizeof r / sizeof r[0]); i++) {
        if (!in_range(r[i].value, r[i].lo, r[i].hi)) {
            ok = false;
        }
    }
    return ok;
}

/* [HLR-001] [HLR-002] [HLR-003] [HLR-004] Returns true when a voted airspeed was written to *voted. */
static bool vote_airspeed(fc_state *s, const float ias[3], float *voted) {
    float use[3] = {0.0f, 0.0f, 0.0f};
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < 3u; i++) {
        if (!s->ias_failed[i] && in_range(ias[i], IAS_MIN, IAS_MAX)) {
            use[n] = ias[i];
            n++;
        }
    }
    const bool ok = (n == 3u) || ((n == 2u) && (fabsf(use[0] - use[1]) <= IAS_MISCOMPARE));
    if (ok) {
        *voted = (n == 3u) ? median3(use[0], use[1], use[2]) : (0.5f * (use[0] + use[1]));
        for (uint32_t i = 0u; i < 3u; i++) {
            /* written so that NaN counts as a miscompare */
            const bool agrees = in_range(ias[i] - *voted, -IAS_MISCOMPARE, IAS_MISCOMPARE);
            if (persists(&s->ias_ticks[i], !agrees, TICKS_1S)) {
                s->ias_failed[i] = true;
            }
        }
    }
    return ok;
}

/* [HLR-005] Two vanes cannot be voted: use them only while they agree. */
static bool aoa_agrees(const float aoa[2]) {
    return in_range(aoa[0], -30.0f, 40.0f) && in_range(aoa[1], -30.0f, 40.0f) && (fabsf(aoa[0] - aoa[1]) <= AOA_MISCOMPARE);
}

/* [HLR-011] [HLR-020] */
static float autothrottle(fc_state *s, float target, float mach) {
    const float vmax = fminf(VMO_KT, (MMO / fmaxf(mach, 0.2f)) * s->speed) - SPEED_MARGIN;
    const float err = clampf(fminf(target, vmax) - s->speed, -20.0f, 20.0f);
    const float thr = clampf(s->throttle0 + (0.045f * err) - (0.25f * s->accel) + s->i_thr, 0.0f, 1.0f);
    const bool stuck = ((thr >= 1.0f) && (err > 0.0f)) || ((thr <= 0.0f) && (err < 0.0f));
    if (!stuck) {                                               /* no wind-up while the lever is at a stop */
        s->i_thr += 0.0035f * err * FC_DT;
    }
    return thr;
}

/* [HLR-006] [HLR-012] [HLR-013] [HLR-017] [HLR-023] [HLR-025] [HLR-026] Altitude -> vertical speed -> pitch -> elevator and stabilizer. */
static void vertical(fc_state *s, const fc_in *in, const fc_targets *t, float v, float sched, fc_out *out) {
    const float climb = (in->alt_ft > 25000.0f) ? 1500.0f : 2200.0f;
    float vs = clampf(6.0f * (t->alt_ft - in->alt_ft), -2000.0f, climb);
    const float slow = t->speed_kt - s->speed - 8.0f;
    if ((slow > 0.0f) && (out->throttle > 0.97f)) {
        vs = fminf(vs, clampf(climb - (150.0f * slow), -1000.0f, climb));
    }
    s->i_vs = clampf(s->i_vs + (0.00025f * (vs - in->vs_fpm) * FC_DT), -3.0f, 3.0f);
    const float path = asinf(clampf(in->vs_fpm / FPM_PER_KT / v, -0.5f, 0.5f)) * DEG;
    s->aoa_path += (in->pitch_deg - path - s->aoa_path) * FC_DT / 3.0f;
    float pitch = clampf(((vs / FPM_PER_KT / v) * DEG) + s->aoa_path + s->i_vs, -10.0f, 18.0f);

    if (aoa_agrees(in->aoa_deg)) {
        const float aoa = 0.5f * (in->aoa_deg[0] + in->aoa_deg[1]);
        if (aoa > AOA_LIMIT) {
            out->warnings |= FC_WARN_STALL;
            pitch = fminf(pitch, in->pitch_deg - (1.5f * (aoa - AOA_LIMIT)));
        }
    } else {
        out->warnings |= FC_WARN_AOA;
    }
    const float roll = in->roll_deg / DEG;
    const float turn = (G_KT_S / v) * DEG * sinf(roll) * tanf(clampf(roll, -1.0f, 1.0f));      /* pitch rate of a level turn */
    const float err = (0.8f * clampf(pitch - in->pitch_deg, -4.0f, 4.0f)) + turn - in->pitch_rate;
    s->i_pitch = clampf(s->i_pitch + (0.05f * sched * err * FC_DT), -0.6f, 0.6f);
    out->elevator = clampf((0.045f * sched * err) + s->i_pitch, -1.0f, 1.0f);
    out->trim = clampf(1.5f * s->i_pitch, -1.0f, 1.0f);
    out->vs_cmd = vs;
    out->pitch_cmd = pitch;
}

/* [HLR-014] [HLR-016] [HLR-023] [HLR-025] [HLR-026] Heading -> bank -> aileron; rudder damps yaw and removes side acceleration. */
static void lateral(fc_state *s, const fc_in *in, const fc_targets *t, float v, float sched, fc_out *out) {
    const float bank = clampf(1.1f * wrap180(t->heading_deg - in->heading_deg), -25.0f, 25.0f);
    const float err = clampf(0.7f * (bank - in->roll_deg), -6.0f, 6.0f) - in->roll_rate;
    s->i_roll = clampf(s->i_roll + (0.03f * err * FC_DT), -0.8f, 0.8f);
    out->aileron = clampf((0.08f * sqrtf(sched) * err) + s->i_roll, -1.0f, 1.0f);
    const float turn = (G_KT_S / v) * DEG * sinf(in->roll_deg / DEG);
    s->i_yaw = clampf(s->i_yaw - (0.9f * in->ny * FC_DT), -0.9f, 0.9f);
    out->rudder = clampf((0.05f * sched * (turn - in->yaw_rate)) - (0.8f * in->ny) + s->i_yaw, -1.0f, 1.0f);
    out->bank_cmd = bank;
}

/* [HLR-008] Hand back: surfaces to neutral, engines and flaps left alone. */
static void disengage(fc_state *s) {
    s->disengaged = true;
    s->last.aileron = 0.0f;
    s->last.elevator = 0.0f;
    s->last.rudder = 0.0f;
    s->last.trim = 0.0f;
    s->last.warnings |= FC_WARN_DISENGAGED;
}

/* [HLR-009] [HLR-010] [HLR-015] [HLR-021] [HLR-024] One control step with good inputs. */
static void control(fc_state *s, const fc_in *in, const fc_targets *asked, float voted) {
    const fc_targets t = {clampf(asked->alt_ft, 1000.0f, 43000.0f), clampf(asked->speed_kt, 110.0f, VMO_KT),
                          asked->heading_deg, clampf(asked->flaps_deg, 0.0f, 30.0f)};
    fc_out out = {0};
    if (!s->started) {                                          /* take over smoothly from the present state */
        s->started = true;
        s->speed = voted;
        s->throttle0 = clampf(0.5f * (in->n1[0] + in->n1[1]), 0.0f, 1.0f);
        s->aoa_path = in->pitch_deg;
    }
    const float before = s->speed;
    s->speed += (voted - s->speed) * FC_DT / 0.7f;
    s->accel += (((s->speed - before) / FC_DT) - s->accel) * FC_DT;
    const float v = fmaxf(in->tas_kt, 100.0f);
    const float ratio = 250.0f / fmaxf(s->speed, 110.0f);
    const float sched = clampf(ratio * ratio, 0.4f, 3.0f);      /* surfaces bite harder at speed */

    if (s->ias_failed[0] || s->ias_failed[1] || s->ias_failed[2]) {
        out.warnings |= FC_WARN_AIRSPEED;
    }
    if (persists(&s->engine_ticks, fabsf(in->n1[0] - in->n1[1]) > 0.15f, TICKS_2S)) {
        out.warnings |= FC_WARN_ENGINE;
    }
    out.throttle = autothrottle(s, t.speed_kt, in->mach);
    vertical(s, in, &t, v, sched, &out);
    lateral(s, in, &t, v, sched, &out);
    /* Open requirement HLR-022 (flap speed limits) belongs here. */
    out.flaps_deg = t.flaps_deg;
    out.speed_kt = s->speed;
    s->last = out;
}

/* [HLR-008] */
void fc_init(fc_state *s) { memset(s, 0, sizeof *s); }

/* [HLR-004] [HLR-007] [HLR-008] Until inputs are good again, repeat the last output; if they stay bad, hand back. */
void fc_step(fc_state *s, const fc_in *in, const fc_targets *t, fc_out *out) {
    if (!s->disengaged) {
        float voted = 0.0f;
        const bool valid = inputs_valid(in, t);
        const bool have_speed = vote_airspeed(s, in->airspeed_kt, &voted);
        const bool invalid_long = persists(&s->invalid_ticks, !valid, TICKS_HALF_S);
        const bool speed_long = persists(&s->lost_ticks, !have_speed, TICKS_1S);
        if (invalid_long || speed_long) {
            disengage(s);
        } else if (valid && have_speed) {
            control(s, in, t, voted);
        } else {
            /* hold s->last */
        }
    }
    *out = s->last;
}

/* [HLR-018] Lets the caller check that its copy of the data layout matches. */
uint32_t fc_sizes(uint32_t which) {
    static const uint32_t sizes[4] = {(uint32_t)sizeof(fc_in), (uint32_t)sizeof(fc_targets), (uint32_t)sizeof(fc_out), (uint32_t)sizeof(fc_state)};
    return sizes[which & 3u];
}
