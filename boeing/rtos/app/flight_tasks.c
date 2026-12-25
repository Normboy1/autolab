/* The 767 flight program as FreeRTOS tasks. Plain FreeRTOS calls only: the same file builds for the simulated kernel and the real one.
 *
 *   MONITOR   watchdog: if CONTROL stops finishing frames, hand the aeroplane back
 *   SENSORS   read the sensors every 20 ms and send them on
 *   CONTROL   run the control laws (ofp/src/fc.c) as soon as sensor data arrives
 *   SELFTEST  long, unimportant work
 *   DISPLAY   draw the latest values; shares them with CONTROL behind a mutex */
#include "flight_tasks.h"
#include "FreeRTOS.h"
#include "board.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"
#include <string.h>

enum { MONITOR, SENSORS, CONTROL, SELFTEST, DISPLAY };

/* Work times are made up, sized for a small microcontroller. lock_us is the part done while holding the mutex. */
const task_plan plan[N_TASKS] = {
    {"MONITOR", 5, 10, 0, 100, 0},
    {"SENSORS", 4, 20, 0, 1500, 0},
    {"CONTROL", 3, 20, 0, 3000, 200},
    {"SELFTEST", 2, 100, 41, 25000, 0},
    {"DISPLAY", 1, 40, 0, 5000, 4000},
};
#define WATCHDOG_MS 60u

typedef struct { fc_in in; fc_targets targets; uint32_t read_us; } sample;

static QueueHandle_t samples;                   /* length 1: always the newest */
static SemaphoreHandle_t mutex, plain;          /* plain has no priority inheritance: only for the fault */
static fc_state fc;
static fc_out shown;                            /* shared by CONTROL and DISPLAY */

static SemaphoreHandle_t guard(void) { return (board.faults & FAULT_NO_INHERITANCE) ? plain : mutex; }

static void monitor(void *arg) {
    TickType_t wake = xTaskGetTickCount(), alive = wake;
    uint32_t seen = 0;
    (void)arg;
    for (;;) {
        board_work(plan[MONITOR].work_us);
        const TickType_t now = xTaskGetTickCount();
        if (board.frames != seen) { seen = board.frames; alive = now; }
        if (!board.tripped && now - alive > pdMS_TO_TICKS(WATCHDOG_MS)) {
            board.tripped = 1;                  /* from here on only this task writes the outputs */
            board.out.aileron = board.out.elevator = board.out.rudder = board.out.trim = 0.0f;
            board.out.warnings |= FC_WARN_DISENGAGED;
        }
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(plan[MONITOR].period_ms));
    }
}

static void sensors(void *arg) {
    TickType_t wake = xTaskGetTickCount();
    (void)arg;
    for (;;) {
        sample s;
        s.read_us = board_now_us();
        s.in = board.in;
        s.targets = board.targets;
        board_work((board.faults & FAULT_SENSORS_SLOW) ? 12000u : plan[SENSORS].work_us);
        if (!(board.faults & FAULT_SENSORS_SILENT)) xQueueOverwrite(samples, &s);
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(plan[SENSORS].period_ms));
    }
}

static void control(void *arg) {
    (void)arg;
    fc_init(&fc);
    for (;;) {
        sample s;
        fc_out out;
        while (board.faults & FAULT_CONTROL_HANGS) board_work(1000);
        if (xQueueReceive(samples, &s, pdMS_TO_TICKS(100)) != pdPASS) continue;     /* no frame finished: the watchdog notices */
        fc_step(&fc, &s.in, &s.targets, &out);
        board_work(plan[CONTROL].work_us - plan[CONTROL].lock_us);
        SemaphoreHandle_t g = guard();
        xSemaphoreTake(g, portMAX_DELAY);
        shown = out;
        board_work(plan[CONTROL].lock_us);
        xSemaphoreGive(g);
        if (!board.tripped) board.out = out;
        const uint32_t took = board_now_us() - s.read_us;
        if (took > board.worst_us) board.worst_us = took;
        if (took > DEADLINE_US) board.late++;
        board.frames++;
    }
}

static void selftest(void *arg) {
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(plan[SELFTEST].offset_ms));
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        board_work(plan[SELFTEST].work_us);
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(plan[SELFTEST].period_ms));
    }
}

static void display(void *arg) {
    TickType_t wake = xTaskGetTickCount();
    (void)arg;
    for (;;) {
        SemaphoreHandle_t g = guard();
        xSemaphoreTake(g, portMAX_DELAY);
        const fc_out copy = shown;
        board_work(plan[DISPLAY].lock_us);
        xSemaphoreGive(g);
        (void)copy;
        board_work(plan[DISPLAY].work_us - plan[DISPLAY].lock_us);
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(plan[DISPLAY].period_ms));
    }
}

void flight_create_tasks(void) {
    static const TaskFunction_t code[N_TASKS] = {monitor, sensors, control, selftest, display};
    memset(&shown, 0, sizeof shown);
    samples = xQueueCreate(1, sizeof(sample));
    mutex = xSemaphoreCreateMutex();
    plain = xSemaphoreCreateBinary();
    configASSERT(samples && mutex && plain);
    xSemaphoreGive(plain);
    for (int i = 0; i < N_TASKS; i++) {
        const BaseType_t ok = xTaskCreate(code[i], plan[i].name, configMINIMAL_STACK_SIZE * 8, NULL, plan[i].priority, NULL);
        configASSERT(ok == pdPASS);
        (void)ok;
    }
}
