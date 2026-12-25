#ifndef FLIGHT_TASKS_H
#define FLIGHT_TASKS_H
#include <stdint.h>
#define DEADLINE_US 10000u              /* sensors read to surfaces commanded */
typedef struct { const char *name; uint32_t priority, period_ms, offset_ms, work_us, lock_us; } task_plan;
#define N_TASKS 5
extern const task_plan plan[N_TASKS];   /* highest priority first */
void flight_create_tasks(void);
#endif
