/* What FreeRTOS does, written down by running it. The same program runs on the simulated kernel and on the real FreeRTOS kernel;
 * the two logs must be identical (rtos/conformance.py). */
#include "FreeRTOS.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"
#include <stdio.h>
#include <stdlib.h>

void board_work(uint32_t us);

static struct { const char *who, *what; long v; } logs[2000];
static volatile int n_logs;
static void say(const char *who, const char *what, long v) {
    taskENTER_CRITICAL();
    if (n_logs < 2000) { logs[n_logs].who = who; logs[n_logs].what = what; logs[n_logs].v = v; n_logs++; }
    taskEXIT_CRITICAL();
}
static QueueHandle_t q;
static SemaphoreHandle_t m, m2;
static TaskHandle_t h_low, h_a;

static void go(TaskFunction_t f, const char *name, UBaseType_t p, TaskHandle_t *h) { xTaskCreate(f, name, configMINIMAL_STACK_SIZE * 8, (void *)name, p, h); }

/* 1: tasks of equal priority take turns on yield */
static void yielder(void *a) { for (int i = 0; i < 4; i++) { say(a, "turn", i); taskYIELD(); } vTaskDelete(NULL); }
/* 2: equal priority shares time by 1 ms slices: A needs 21 ms and B 29 ms, and both get on with it at once */
static void slicer(void *a) { say(a, "start", 0); for (int i = 1; i <= 2; i++) { board_work(*(const char *)a == 'A' ? 10500 : 14500); say(a, "part", i); } vTaskDelete(NULL); }
/* 3: a higher task preempts, and returning peers move on in the ready list */
static void peer(void *a) { say(a, "start", 0); board_work(30); xTaskNotifyGive(h_a); say(a, "after waking the high task", 0); taskYIELD(); say(a, "end", 0); vTaskDelete(NULL); }
static void waker(void *a) { for (int i = 0; i < 3; i++) say(a, "notified", (long)ulTaskNotifyTake(pdTRUE, portMAX_DELAY)); vTaskDelete(NULL); }
/* 4: queues: blocking when full, order, timeouts */
static void producer(void *a) { for (int i = 0; i < 6; i++) { say(a, "sending", i); xQueueSend(q, &i, portMAX_DELAY); say(a, "sent", i); } vTaskDelete(NULL); }
static void consumer(void *a) {
    int x;
    for (int i = 0; i < 6; i++) { vTaskDelay(5); xQueueReceive(q, &x, portMAX_DELAY); say(a, "got", x); }
    TickType_t t = xTaskGetTickCount();
    const long r = (long)xQueueReceive(q, &x, 7);
    say(a, "empty queue result", r); say(a, "waited", (long)(xTaskGetTickCount() - t));
    vTaskDelete(NULL);
}
/* 5 and 6: priority inversion with a mutex, then with a binary semaphore */
static void low(void *a) {
    xSemaphoreTake(m, portMAX_DELAY); say(a, "locked", (long)uxTaskPriorityGet(NULL));
    board_work(20000);
    say(a, "about to unlock, priority", (long)uxTaskPriorityGet(NULL)); xSemaphoreGive(m);
    say(a, "unlocked, priority", (long)uxTaskPriorityGet(NULL)); vTaskDelete(NULL);
}
static void mid(void *a) { vTaskDelay(10); say(a, "start", 0); board_work(40000); say(a, "end", 0); vTaskDelete(NULL); }
static void high(void *a) { vTaskDelay(5); say(a, "wants lock", 0); xSemaphoreTake(m, portMAX_DELAY); say(a, "has lock", 0); xSemaphoreGive(m); vTaskDelete(NULL); }
/* 7: giving up on a mutex takes the lent priority back */
static void quitter(void *a) {
    vTaskDelay(5); const long r = (long)xSemaphoreTake(m, 8); say(a, "gave up", r); say(a, "holder now has", (long)uxTaskPriorityGet(h_low)); vTaskDelete(NULL);
}
/* 8: two mutexes: priority is kept until both are free */
static void nested(void *a) {
    xSemaphoreTake(m, portMAX_DELAY); xSemaphoreTake(m2, portMAX_DELAY); board_work(12000);
    xSemaphoreGive(m); say(a, "gave the wanted one, priority", (long)uxTaskPriorityGet(NULL));
    xSemaphoreGive(m2); say(a, "gave the other, priority", (long)uxTaskPriorityGet(NULL)); vTaskDelete(NULL);
}
/* 9: a periodic task does not drift; an overrun is reported */
static void periodic(void *a) {
    TickType_t w = xTaskGetTickCount();
    const TickType_t z = w;
    for (int i = 0; i < 4; i++) {
        board_work(i == 2 ? 46000 : 3000);
        const long r = (long)xTaskDelayUntil(&w, 40);
        const TickType_t late = xTaskGetTickCount() - w;            /* read at once: a desktop's tick can slip in, so 2 are allowed */
        say(a, "on time", r);
        if (r) { say(a, "due at", (long)(w - z)); say(a, "released then", late <= 2); }
    }
    vTaskDelete(NULL);
}
/* 10: notifications count; the highest waiting task gets the item first */
static void counter(void *a) { vTaskDelay(5); for (int i = 0; i < 4; i++) say(a, "take one", (long)ulTaskNotifyTake(pdFALSE, 0)); vTaskDelete(NULL); }
static void taker(void *a) { int x; xQueueReceive(q, &x, portMAX_DELAY); say(a, "got", x); vTaskDelete(NULL); }

/* Let the new tasks run, starting just after a tick: on a real timer a tick could otherwise fall between any two lines. */
static void run(TickType_t ticks) {
    const TickType_t t = xTaskGetTickCount();
    while (xTaskGetTickCount() == t) board_work(20);
    vTaskDelay(ticks);
}

static void director(void *arg) {
    (void)arg;
#define PART(n) say("---- part", "", n)
    PART(1); go(yielder, "A", 2, NULL); go(yielder, "B", 2, NULL); go(yielder, "C", 2, NULL); run(20);
    PART(2); go(slicer, "A", 2, NULL); go(slicer, "B", 2, NULL); run(100);
    PART(3); go(waker, "HIGH", 4, &h_a); go(peer, "A", 2, NULL); go(peer, "B", 2, NULL); go(peer, "C", 2, NULL); run(40);
    PART(4); q = xQueueCreate(2, sizeof(int)); go(producer, "P", 2, NULL); go(consumer, "C", 3, NULL); run(100);
    PART(5); m = xSemaphoreCreateMutex(); go(low, "LOW", 1, &h_low); go(mid, "MID", 2, NULL); go(high, "HIGH", 3, NULL); run(150);
    PART(6); m = xSemaphoreCreateBinary(); xSemaphoreGive(m); go(low, "LOW", 1, &h_low); go(mid, "MID", 2, NULL); go(high, "HIGH", 3, NULL); run(150);
    PART(7); m = xSemaphoreCreateMutex(); go(low, "LOW", 1, &h_low); go(quitter, "HIGH", 3, NULL); run(80);
    PART(8); m = xSemaphoreCreateMutex(); m2 = xSemaphoreCreateMutex(); go(nested, "LOW", 1, NULL); go(high, "HIGH", 3, NULL); run(60);
    PART(9); go(periodic, "P", 2, NULL); run(250);
    PART(10); go(counter, "N", 2, &h_a); xTaskNotifyGive(h_a); xTaskNotifyGive(h_a); run(20);
    go(taker, "T2a", 2, NULL); go(taker, "T3", 3, NULL); go(taker, "T2b", 2, NULL); run(5);
    for (int i = 0; i < 3; i++) xQueueSend(q, &i, 0);
    say("D", "still in the queue", (long)uxQueueMessagesWaiting(q)); run(10);
    const int one = 1; q = xQueueCreate(1, sizeof one);
    say("D", "send", (long)xQueueSend(q, &one, 0)); say("D", "send when full", (long)xQueueSend(q, &one, 3)); say("D", "overwrite", (long)xQueueOverwrite(q, &one));
    say("D", "give a free mutex", (long)xSemaphoreGive(m));
    say("D", "director priority", (long)uxTaskPriorityGet(NULL));
    for (int i = 0; i < n_logs; i++) printf("%s %s %ld\n", logs[i].who, logs[i].what, logs[i].v);
    fflush(stdout);
    _Exit(0);
}

#ifdef SIMULATED
#include "sim.h"
void board_work(uint32_t us) { sim_work(us); }
#endif

int main(void) {
#ifdef SIMULATED
    sim_reset();
#endif
    go(director, "D", 7, NULL);
    vTaskStartScheduler();
#ifdef SIMULATED
    fprintf(stderr, "%s\n", sim_error());
#endif
    return 1;
}
