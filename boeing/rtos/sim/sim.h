/* The simulator's own controls: not part of FreeRTOS. */
#ifndef SIM_H
#define SIM_H
#include <stdint.h>
void sim_reset(void);                                   /* throw every task away */
void sim_start(void);                                   /* scheduler ready, time 0, nothing has run */
int sim_run(uint32_t us);                               /* advance simulated time; 0 = ok, 1 = see sim_error() */
const char *sim_error(void);
uint64_t sim_now_us(void);
void sim_work(uint32_t us);                             /* called by a task: use this much processor time */
typedef struct { uint64_t us; int32_t task; uint32_t priority; } sim_switch;
uint32_t sim_trace(sim_switch *out, uint32_t max);      /* the latest task switches, oldest first */
int sim_task_info(int i, char name[16], uint64_t *run_us);
#endif
