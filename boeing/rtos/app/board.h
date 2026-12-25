/* What the flight tasks need from the board. The simulator and the real FreeRTOS build each provide their own. */
#ifndef BOARD_H
#define BOARD_H
#include "../../ofp/src/fc.h"

#define FAULT_CONTROL_HANGS 1u
#define FAULT_NO_INHERITANCE 2u
#define FAULT_SENSORS_SLOW 4u
#define FAULT_SENSORS_SILENT 8u

typedef struct {
    /* in: from the aeroplane */
    fc_in in;
    fc_targets targets;
    uint32_t faults;
    /* out: to the aeroplane */
    fc_out out;
    uint32_t tripped;                   /* the watchdog has taken over */
    /* measurements */
    uint32_t frames, late, worst_us;    /* control frames done, frames past the deadline, longest sensor-to-surface time */
} board_t;
extern board_t board;

void board_work(uint32_t us);           /* use processor time, as the real calculation would */
uint32_t board_now_us(void);
#endif
