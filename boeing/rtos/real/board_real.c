/* The board on the real FreeRTOS kernel, as a program on this computer: work is a loop that uses real processor time. */
#include "FreeRTOS.h"
#include "task.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static uint64_t clock_us(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u; }
/* A desktop computer delivers the 1 ms tick late, so a tick lasts longer than 1 ms. Work is scaled by the measured length: "3 ms of
 * work" is then three ticks' worth, as on a board with an exact timer. */
void board_work(uint32_t us) {
    static uint64_t t0;
    static TickType_t n0;
    const uint64_t t = clock_us(CLOCK_MONOTONIC);
    const TickType_t n = xTaskGetTickCount();
    if (t0 == 0) { t0 = t; n0 = n; }
    const double tick = n - n0 < 20 ? 1250.0 : (double)(t - t0) / (double)(n - n0);
    const uint64_t end = clock_us(CLOCK_THREAD_CPUTIME_ID) + (uint64_t)((double)us * tick / 1000.0);
    while (clock_us(CLOCK_THREAD_CPUTIME_ID) < end) { }
}
uint32_t board_now_us(void) { return (uint32_t)clock_us(CLOCK_MONOTONIC); }
void vAssertCalled(const char *file, int line, const char *what) { fprintf(stderr, "assert %s:%d %s\n", file, line, what); _Exit(3); }
