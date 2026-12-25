/* Requirement-based tests. Expected values come from requirements.toml, not from reading the code. */
#include "../src/fc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures;
static fc_state S;
static fc_in I;
static fc_targets T;
static fc_out O;

#define CHECK(req, what, cond) do { const int ok_ = (cond) ? 1 : 0; failures += !ok_; printf("%s|%s|%s\n", ok_ ? "PASS" : "FAIL", req, what); } while (0)
#define WARN(bit) ((O.warnings & (bit)) != 0u)

static void run(int n) { while (n-- > 0) { fc_step(&S, &I, &T, &O); } }

static void ias(float a, float b, float c) { I.airspeed_kt[0] = a; I.airspeed_kt[1] = b; I.airspeed_kt[2] = c; }

/* steady level flight, 10 000 ft, 250 kt, on target */
static void level(void) {
    fc_init(&S);
    I = (fc_in){{250, 250, 250}, {3, 3}, 10000, 0, 0.45f, 288, 0, 3, 0, 0, 0, 0, 0, {0.3f, 0.3f}};
    T = (fc_targets){10000, 250, 0, 0};
    run(1);
}

static int same(const fc_out *a, const fc_out *b) {
    return a->aileron == b->aileron && a->elevator == b->elevator && a->rudder == b->rudder && a->trim == b->trim && a->throttle == b->throttle && a->flaps_deg == b->flaps_deg;
}
static int neutral(void) { return O.aileron == 0 && O.elevator == 0 && O.rudder == 0 && O.trim == 0 && WARN(FC_WARN_DISENGAGED); }
static int sane(void) {
    const float s[4] = {O.aileron, O.elevator, O.rudder, O.trim};
    for (int i = 0; i < 4; i++) if (!(s[i] >= -1 && s[i] <= 1)) return 0;
    return O.throttle >= 0 && O.throttle <= 1 && O.flaps_deg >= 0 && O.flaps_deg <= 30 && isfinite(O.speed_kt) && isfinite(O.vs_cmd) && isfinite(O.pitch_cmd) && isfinite(O.bank_cmd);
}

static int near(float a, float b, float tol) { return fabsf(a - b) <= tol; }

static float first_speed(float a, float b, float c) { level(); fc_init(&S); ias(a, b, c); run(1); return O.speed_kt; }

static void airspeed(void) {
    CHECK("HLR-001", "450 kt is usable, 451 is not", first_speed(450, 440, 446) == 446 && first_speed(451, 440, 446) == 443);
    CHECK("HLR-001", "30 kt is usable, 29 is not", first_speed(30, 31, 35) == 31 && first_speed(29, 31, 35) == 33);
    CHECK("HLR-002", "exactly 10 kt apart still agrees", first_speed(NAN, 240, 250) == 245);
    level();
    fc_init(&S); ias(252, 244, 249); run(1);
    CHECK("HLR-001", "middle of 252/244/249 is 249", O.speed_kt == 249);
    fc_init(&S); ias(400, 249, 100); run(1);
    CHECK("HLR-001", "one very high and one very low channel are ignored", O.speed_kt == 249);

    for (int bad = 0; bad < 3; bad++) {
        level(); I.airspeed_kt[bad] = 261; run(49);
        const int before = !WARN(FC_WARN_AIRSPEED);
        run(2);
        CHECK("HLR-003", "11 kt off: no warning at 0.98 s, warning after 1 s", before && WARN(FC_WARN_AIRSPEED));
        I.airspeed_kt[bad] = 250; run(100);
        CHECK("HLR-003", "excluded channel stays excluded after it recovers", WARN(FC_WARN_AIRSPEED));
    }
    level(); ias(259, 250, 250); run(200);
    CHECK("HLR-003", "9 kt off is tolerated", !WARN(FC_WARN_AIRSPEED));
    level(); ias(261, 250, 250); run(40); ias(250, 250, 250); run(1); ias(261, 250, 250); run(40);
    CHECK("HLR-003", "the 1 s must be continuous", !WARN(FC_WARN_AIRSPEED));

    level(); ias(NAN, 246, 254); run(400);
    CHECK("HLR-002", "average of the two that remain", fabsf(O.speed_kt - 250) < 0.1f && !WARN(FC_WARN_DISENGAGED));
    CHECK("HLR-003", "not-a-number is excluded with a warning", WARN(FC_WARN_AIRSPEED));
    level(); ias(500, 246, 254); run(400);
    CHECK("HLR-002", "a channel above 450 kt is not used", fabsf(O.speed_kt - 250) < 0.1f);

    level(); T.alt_ft = 12000; run(10); const fc_out held = O;
    ias(NAN, 230, 270); I.pitch_deg = 5; run(49);
    CHECK("HLR-004", "two channels 40 kt apart: last output repeated for 0.98 s", same(&held, &O));
    run(1);
    CHECK("HLR-004", "disengaged at 1 s", neutral());
    level(); ias(NAN, NAN, 250); run(49);
    const int still = !WARN(FC_WARN_DISENGAGED);
    run(1);
    CHECK("HLR-004", "a single channel is never trusted", still && neutral());
    level(); ias(NAN, 0, 250); run(30); ias(250, 250, 250); run(30);
    CHECK("HLR-004", "recovers if airspeed returns within 1 s", !WARN(FC_WARN_DISENGAGED));
}

static void aoa(void) {
    level(); I.aoa_deg[0] = 13; I.aoa_deg[1] = 13; T.alt_ft = 12000; run(1);
    CHECK("HLR-006", "13 degrees in a climb: pitch commanded 3 below the present 3", near(O.pitch_cmd, 0, 0.01f) && WARN(FC_WARN_STALL));
    level(); I.aoa_deg[0] = 10.9f; I.aoa_deg[1] = 10.9f; run(1);
    CHECK("HLR-006", "10.9 degrees: no stall action", !WARN(FC_WARN_STALL));
    level(); const float normal = O.pitch_cmd;
    I.aoa_deg[0] = 22; run(1);
    CHECK("HLR-005", "one vane stuck at 22: warned, no nose-down command", WARN(FC_WARN_AOA) && !WARN(FC_WARN_STALL) && fabsf(O.pitch_cmd - normal) < 0.1f);
    level(); I.aoa_deg[0] = 7; run(1); const int four = !WARN(FC_WARN_AOA); I.aoa_deg[0] = 7.1f; run(1);
    CHECK("HLR-005", "4.0 degrees apart is accepted, 4.1 is not", four && WARN(FC_WARN_AOA));
    const float edge[4][3] = {{-30, -28, 0}, {-31, -29, 1}, {40, 38, 0}, {41, 39, 1}};
    int ok = 1;
    for (int k = 0; k < 8; k++) {
        level(); I.aoa_deg[k & 1] = edge[k / 2][0]; I.aoa_deg[1 - (k & 1)] = edge[k / 2][1]; run(1); ok &= WARN(FC_WARN_AOA) == (int)edge[k / 2][2];
    }
    CHECK("HLR-005", "both vanes: -30 and 40 accepted, -31 and 41 not", ok);
    level(); I.aoa_deg[0] = NAN; run(1);
    CHECK("HLR-005", "left vane not a number", WARN(FC_WARN_AOA));
    level(); I.aoa_deg[0] = 39; I.aoa_deg[1] = 41; run(1);
    CHECK("HLR-005", "right vane out of range", WARN(FC_WARN_AOA) && !WARN(FC_WARN_STALL));
}

static void bad_inputs(void) {
    float *const field[] = {&I.alt_ft, &I.vs_fpm, &I.mach, &I.tas_kt, &I.roll_deg, &I.pitch_deg, &I.heading_deg, &I.roll_rate, &I.pitch_rate,
                            &I.yaw_rate, &I.ny, &I.n1[0], &I.n1[1], &T.alt_ft, &T.speed_kt, &T.heading_deg, &T.flaps_deg};
    const float bad[] = {NAN, INFINITY, -INFINITY, 1e9f};
    int held_ok = 1, out_ok = 1;
    for (size_t f = 0; f < sizeof field / sizeof field[0]; f++) {
        for (size_t b = 0; b < 4; b++) {
            level(); T.alt_ft = 12000; run(5); const fc_out held = O;
            *field[f] = bad[b]; run(24); held_ok &= same(&held, &O) && !WARN(FC_WARN_DISENGAGED);
            run(1); out_ok &= neutral();
        }
    }
    CHECK("HLR-007", "17 inputs x 4 bad values: last output repeated for 0.48 s", held_ok);
    CHECK("HLR-007", "17 inputs x 4 bad values: disengaged at 0.5 s", out_ok);
    const float lim[][3] = {{-1000, 50000, 1}, {-20000, 20000, 1}, {0, 1, 0.01f}, {30, 700, 0.1f}, {-180, 180, 0.1f}, {-90, 90, 0.1f}, {0, 360, 0.1f}, {-100, 100, 0.1f},
                            {-100, 100, 0.1f}, {-100, 100, 0.1f}, {-3, 3, 0.01f}, {-0.05f, 1.2f, 0.001f}, {-0.05f, 1.2f, 0.001f}, {-1e6f, 1e6f, 100}, {-1e6f, 1e6f, 100}, {-1e4f, 1e4f, 1}, {-1e4f, 1e4f, 1}};
    int edges = 1;
    for (size_t f = 0; f < sizeof lim / sizeof lim[0]; f++) {
        for (int hi = 0; hi < 2; hi++) {
            level(); *field[f] = lim[f][hi]; run(30); edges &= !WARN(FC_WARN_DISENGAGED);
            level(); *field[f] = lim[f][hi] + (hi ? lim[f][2] : -lim[f][2]); run(30); edges &= WARN(FC_WARN_DISENGAGED);
        }
    }
    CHECK("HLR-007", "each range: its ends accepted, just outside refused", edges);
    level(); I.alt_ft = NAN; run(20); I.alt_ft = 10000; run(20);
    CHECK("HLR-007", "a short dropout is ridden out", !WARN(FC_WARN_DISENGAGED));

    level(); ias(170, 170, 170); fc_init(&S); T.speed_kt = 170; T.flaps_deg = 5; T.alt_ft = 12000; run(20); const fc_out last = O;
    I.roll_deg = NAN; run(25);
    CHECK("HLR-008", "surfaces neutral, throttle and flaps kept", neutral() && O.throttle == last.throttle && O.flaps_deg == 5);
    I.roll_deg = 0; run(500);
    CHECK("HLR-008", "stays disengaged when inputs recover", neutral());
    fc_init(&S); run(1);
    CHECK("HLR-008", "reset engages again", !WARN(FC_WARN_DISENGAGED));
}

static float rnd(float lo, float hi) { return lo + (hi - lo) * (float)rand() / (float)RAND_MAX; }

static void robustness(void) {
    int ok = 1;
    srand(1);
    for (int trial = 0; trial < 3000; trial++) {
        level();
        for (int k = 0; k < 60; k++) {
            float *const p = (float *)&I;
            for (size_t i = 0; i < sizeof I / sizeof(float); i++) if (rand() % 4 == 0) p[i] = rnd(-1, 1) * powf(10, rnd(-2, 4.5f));
            if (trial % 2) {                    /* half the trials stay valid but wild, so the control laws run */
                const float v = rnd(30, 450);
                I = (fc_in){{v, v, v}, {rnd(-30, 40), rnd(-30, 40)}, rnd(-1000, 50000), rnd(-20000, 20000), rnd(0, 1), rnd(30, 700), rnd(-180, 180), rnd(-90, 90),
                            rnd(0, 360), rnd(-100, 100), rnd(-100, 100), rnd(-100, 100), rnd(-3, 3), {rnd(0, 1), rnd(0, 1)}};
            } else if (rand() % 50 == 0) {
                p[rand() % (int)(sizeof I / sizeof(float))] = NAN;
            }
            T = (fc_targets){rnd(-1e5f, 1e5f), rnd(-1000, 1000), rnd(-1000, 1000), rnd(-100, 100)};
            run(1);
            ok &= sane();
        }
    }
    CHECK("HLR-009", "180 000 random steps: every output finite and in range", ok);
}

static void targets(void) {
    level(); ias(170, 170, 170); fc_init(&S); T.flaps_deg = 99; run(1); const float hi = O.flaps_deg; T.flaps_deg = -9; run(1);
    CHECK("HLR-010", "flaps limited to 0..30", hi == 30 && O.flaps_deg == 0);
    level(); I.alt_ft = 1000; T.alt_ft = -5000; run(1);
    CHECK("HLR-010", "will not descend below 1000 ft", O.vs_cmd == 0);
    level(); I.alt_ft = 43000; T.alt_ft = 90000; run(1);
    CHECK("HLR-010", "will not climb above 43 000 ft", O.vs_cmd == 0);
    level(); ias(110, 110, 110); fc_init(&S); T.speed_kt = 20; run(200);
    CHECK("HLR-010", "will not slow below 110 kt", near(O.throttle, 0.3f, 0.001f));
    level(); ias(170, 170, 170); fc_init(&S); T.flaps_deg = 20; run(1);
    CHECK("HLR-021", "selected flaps are commanded", O.flaps_deg == 20);
}

static void speed(void) {
    level(); T.speed_kt = 255; run(1); const float up = O.throttle; run(100);
    CHECK("HLR-020", "slow: throttle rises, and keeps rising, gradually", up > 0.3f && O.throttle > up && O.throttle < up + 0.1f);
    level(); T.speed_kt = 245; run(1); const float dn = O.throttle; run(100);
    CHECK("HLR-020", "fast: throttle falls, and keeps falling", dn < 0.3f && O.throttle < dn);
    level(); T.speed_kt = 300; run(3000); const float full = O.throttle; T.speed_kt = 230; run(50);
    CHECK("HLR-020", "a long time at full throttle does not delay slowing down", full == 1 && O.throttle < 0.5f);
    level(); T.speed_kt = 200; run(3000); const float idle = O.throttle; T.speed_kt = 270; run(50);
    CHECK("HLR-020", "a long time at idle does not delay speeding up", idle == 0 && O.throttle > 0.5f);

    level(); for (int k = 0; k < 100; k++) { const float v = I.airspeed_kt[0] + 0.02f; ias(v, v, v); run(1); }
    CHECK("HLR-020", "speeding up through the target: throttle eased well before the error is large", O.throttle < 0.2f && O.throttle > 0);
    level(); ias(354, 354, 354); I.mach = 0.6f; fc_init(&S); T.speed_kt = 360; run(1);
    CHECK("HLR-011", "at 354 kt, asked for 360: may still gain 1 kt", O.throttle > 0.3f);
    level(); fc_init(&S); I.n1[0] = 0.4f; I.n1[1] = 0.6f; run(1); const float start = O.throttle; I.n1[0] = I.n1[1] = 0.9f; run(1);
    CHECK("HLR-024", "starts at the present throttle, then keeps its own", near(start, 0.5f, 0.001f) && near(O.throttle, 0.5f, 0.001f));
    level(); ias(258, 258, 258); run(1);
    CHECK("HLR-024", "8 kt jump moves the speed in use by less than 1 kt", O.speed_kt > 250 && O.speed_kt < 251);
    level(); ias(355, 355, 355); I.mach = 0.6f; fc_init(&S); T.speed_kt = 360; run(500);
    CHECK("HLR-011", "at 355 kt, asked for 360: no more throttle", O.throttle <= 0.301f);
    level(); ias(270, 270, 270); I.mach = 0.86f; fc_init(&S); T.speed_kt = 300; run(100);
    CHECK("HLR-011", "at Mach 0.86, asked for more: throttle reduced", O.throttle < 0.3f);
}

static void vertical(void) {
    level(); T.alt_ft = 20000; run(1); const float up = O.vs_cmd; T.alt_ft = 1000; run(1);
    CHECK("HLR-012", "limits below 25 000 ft: +2200, -2000", up == 2200 && O.vs_cmd == -2000);
    level(); I.alt_ft = 25001; T.alt_ft = 40000; run(1); const float high = O.vs_cmd; I.alt_ft = 25000; run(1);
    CHECK("HLR-012", "+1500 above 25 000 ft, +2200 at it", high == 1500 && O.vs_cmd == 2200);
    /* 2200 ft/min at 288 kt true is a 4.33 degree path; level flight here needs 3 degrees of pitch */
    level(); T.alt_ft = 20000; run(1); const float want = O.pitch_cmd; run(400);
    CHECK("HLR-012", "climb pitch is 3 + 4.33 degrees, and grows if the climb does not come", near(want, 7.33f, 0.05f) && O.pitch_cmd > want + 0.2f);
    level(); T.alt_ft = 20000; I.vs_fpm = 2200; I.pitch_deg = 7.33f; run(400);
    CHECK("HLR-012", "when the climb is as asked, pitch stays", near(O.pitch_cmd, 7.33f, 0.05f));
    level(); T.alt_ft = 10020; run(1); const float small = O.elevator; run(50);
    CHECK("HLR-012", "a small error moves the elevator a little, growing gradually", small > 0 && O.elevator > small && O.elevator < 2 * small + 0.02f);
    CHECK("HLR-017", "a small steady demand trims gently", O.trim > 0 && O.trim < 0.1f);
    level(); T.alt_ft = 10100; run(1);
    CHECK("HLR-012", "a larger error moves it more", O.elevator > 2 * small);
    level(); T.alt_ft = 10100; run(1); const float e = O.elevator; T.alt_ft = 9900; run(1);
    CHECK("HLR-012", "below target pitches up, above target pitches down", e > 0 && O.elevator < 0);

    level(); T.alt_ft = 20000; T.speed_kt = 270; I.n1[0] = I.n1[1] = 1; fc_init(&S); run(1);
    CHECK("HLR-013", "full throttle, 20 kt slow: climb reduced", O.throttle > 0.97f && O.vs_cmd < 2200);
    const float slowest = O.vs_cmd;
    T.speed_kt = 259; run(1);
    CHECK("HLR-013", "full throttle, 9 kt slow: climb reduced less", O.throttle > 0.97f && O.vs_cmd < 2200 && O.vs_cmd > slowest + 500);
    T.speed_kt = 256; run(1);
    CHECK("HLR-013", "full throttle, 6 kt slow: full climb", O.throttle > 0.97f && O.vs_cmd == 2200);
    level(); T.alt_ft = 20000; T.speed_kt = 260; fc_init(&S); run(1);
    CHECK("HLR-013", "10 kt slow with throttle to spare: full climb", O.throttle < 0.97f && O.vs_cmd == 2200);

    level(); T.alt_ft = 12000; run(200); const float nose_up = O.trim;
    level(); T.alt_ft = 8000; run(200);
    CHECK("HLR-017", "steady up elevator trims up, steady down trims down", nose_up > 0 && O.trim < 0);
}

static void lateral(void) {
    level(); T.heading_deg = 90; run(1);
    CHECK("HLR-014", "90 right: 25 degrees right bank", O.bank_cmd == 25 && O.aileron > 0);
    T.heading_deg = 270; run(1);
    CHECK("HLR-014", "270 from 0 is a left turn", O.bank_cmd == -25);
    I.heading_deg = 350; T.heading_deg = 10; run(1); const float r = O.bank_cmd; I.heading_deg = 10; T.heading_deg = 350; run(1);
    CHECK("HLR-014", "350 to 10 turns right through north, 10 to 350 left, less than full bank", r > 0 && r < 25 && O.bank_cmd < 0 && O.bank_cmd > -25);

    level(); T.heading_deg = 2; run(1); const float few = O.aileron; run(50); const float later = O.aileron;
    CHECK("HLR-014", "a small bank error moves the aileron a little, growing gradually", few > 0 && later > few && later < 2 * few);
    level(); T.heading_deg = 6; run(1);
    CHECK("HLR-014", "a larger one moves it more", O.aileron > 2 * few);

    level(); I.roll_rate = 3; I.pitch_rate = 2; I.yaw_rate = 2; run(1); const int against = O.aileron < 0 && O.elevator < 0 && O.rudder < 0;
    level(); I.roll_rate = -3; I.pitch_rate = -2; I.yaw_rate = -2; run(1);
    CHECK("HLR-023", "surfaces oppose rotation both ways", against && O.aileron > 0 && O.elevator > 0 && O.rudder > 0);

    float e[2][3];
    for (int k = 0; k < 2; k++) {
        const float v = k ? 320 : 180;
        level(); ias(v, v, v); T = (fc_targets){10100, v, 5, 0}; I.yaw_rate = -1; fc_init(&S); run(1);
        e[k][0] = O.aileron; e[k][1] = O.elevator; e[k][2] = O.rudder;
    }
    CHECK("HLR-025", "all three surfaces move less at 320 kt than at 180", e[1][0] > 0 && e[1][1] > 0 && e[1][2] > 0 && e[1][0] < 0.8f * e[0][0] && e[1][1] < 0.8f * e[0][1] && e[1][2] < 0.8f * e[0][2]);

    /* 25 degree level turn at 288 kt true: g tan(25)/V = 1.77 deg/s, so 0.75 in pitch and 1.60 in yaw */
    int turn = 1;
    for (int side = -1; side <= 1; side += 2) {
        level(); I.roll_deg = 25.0f * (float)side; T.heading_deg = side > 0 ? 90 : 270; I.pitch_rate = 0.75f; I.yaw_rate = 1.60f * (float)side; run(1);
        turn &= near(O.elevator, 0, 0.002f) && near(O.rudder, 0, 0.002f) && near(O.aileron, 0, 0.002f);
    }
    CHECK("HLR-026", "established 25 degree turn, both ways: no surface needed", turn);

    level(); I.ny = 0.05f; run(1); const float first = O.rudder; run(50);
    CHECK("HLR-016", "pushed right: left rudder, growing while it lasts", first < 0 && O.rudder < first);
    level(); I.ny = -0.05f; run(1);
    CHECK("HLR-016", "pushed left: right rudder", O.rudder > 0);

    level(); I.n1[0] = 0; run(99); const int early = WARN(FC_WARN_ENGINE); run(1);
    CHECK("HLR-015", "left engine down: warning at 2 s, not before", !early && WARN(FC_WARN_ENGINE));
    level(); I.n1[0] = 0.44f; run(500); const int fourteen = WARN(FC_WARN_ENGINE); I.n1[0] = 0.46f; run(100);
    CHECK("HLR-015", "14 percent apart: no warning, 16 percent: warning", !fourteen && WARN(FC_WARN_ENGINE));
}

int main(void) {
    airspeed(); aoa(); bad_inputs(); robustness(); targets(); speed(); vertical(); lateral();
    CHECK("HLR-018", "data layout has no padding", fc_sizes(0) == 18 * 4 && fc_sizes(1) == 4 * 4 && fc_sizes(2) == 11 * 4 && fc_sizes(3) == sizeof(fc_state));
    return failures ? 1 : 0;
}
