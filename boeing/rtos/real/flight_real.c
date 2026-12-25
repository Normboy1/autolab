/* The flight tasks on the real FreeRTOS kernel, with steady inputs. Prints: frames in 1 s, tripped by then, tripped after a hang. */
#include "FreeRTOS.h"
#include "task.h"
#include "../app/board.h"
#include "../app/flight_tasks.h"
#include <stdio.h>
#include <stdlib.h>
board_t board;
static void script(void *arg) {
    (void)arg;
    vTaskDelay(1000);
    const unsigned frames = board.frames, early = board.tripped;
    board.faults = FAULT_CONTROL_HANGS;
    vTaskDelay(200);
    printf("%u %u %u\n", frames, early, (unsigned)board.tripped);
    fflush(stdout);
    _Exit(0);
}
int main(void) {
    board.in = (fc_in){{250, 250, 250}, {3, 3}, 10000, 0, 0.45f, 288, 0, 3, 0, 0, 0, 0, 0, {0.3f, 0.3f}};
    board.targets = (fc_targets){10000, 250, 0, 0};
    flight_create_tasks();
    xTaskCreate(script, "SCRIPT", configMINIMAL_STACK_SIZE, NULL, 7, NULL);
    vTaskStartScheduler();
    return 1;
}
