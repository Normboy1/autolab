/* Time per step on this computer, in nanoseconds: "mean p99.9 max". */
#include "../src/fc.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 500000
static int up(const void *a, const void *b) { const double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0); }
int main(void) {
    static double ns[N];
    fc_state s; fc_out o; double sum = 0;
    fc_init(&s);
    for (int i = 0; i < N; i++) {
        const float w = (float)(i % 1000) * 0.01f;
        const fc_in in = {{250 + w, 250, 250 - w}, {3 + w, 3}, 9000 + 100 * w, 0, 0.45f, 288, w, 3, 10 + w, 0, 0, 0, 0, {0.3f, 0.3f}};
        const fc_targets t = {12000, 260, 90, 5};
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a); fc_step(&s, &in, &t, &o); clock_gettime(CLOCK_MONOTONIC, &b);
        ns[i] = (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec); sum += ns[i];
    }
    qsort(ns, N, sizeof ns[0], up);
    printf("%.0f %.0f %.0f\n", sum / N, ns[N - N / 1000], ns[N - 1]);
    return o.warnings & FC_WARN_DISENGAGED ? 1 : 0;
}
