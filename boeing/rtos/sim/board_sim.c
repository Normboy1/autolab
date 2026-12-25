/* The simulated board, driven from Python (flight_rtos.py). */
#include "../app/board.h"
#include "../app/flight_tasks.h"
#include "sim.h"
#include <string.h>
board_t board;
void board_work(uint32_t us) { sim_work(us); }
uint32_t board_now_us(void) { return (uint32_t)sim_now_us(); }
uint32_t board_size(void) { return (uint32_t)sizeof board; }
void board_boot(void) {
    sim_reset();
    memset(&board, 0, sizeof board);
    flight_create_tasks();
    sim_start();
}
