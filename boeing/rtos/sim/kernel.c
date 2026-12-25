/* A FreeRTOS look-alike on simulated time.
 *
 * Each task is a thread, but only the one holding the "turn" ever runs, so results are exactly repeatable. Time stands still
 * while task code runs and moves only in sim_work(), which says how long that code would take on the real processor.
 *
 * Modelled as in FreeRTOS: fixed-priority preemption, round robin with a 1 ms time slice, blocking with timeouts, queues,
 * mutexes with priority inheritance, binary semaphores, task notifications.
 * Not modelled: interrupts and the FromISR calls, stack overflow, heap limits, software timers, more than one core. */
#include "semphr.h"
#include "sim.h"
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_TASKS 48
#define MAX_QUEUES 32
#define TRACE 4096u
#define TICK_US 1000u

typedef struct node { struct node *next, *prev; struct sim_task *t; } node;
typedef struct { node end, *index; int len; } ring;              /* one ready list per priority, walked the way FreeRTOS walks it */
typedef enum { READY, BLOCKED, DELETED } state_t;
typedef enum { ON_TIME, ON_SEND, ON_RECEIVE, ON_NOTIFY } wait_t;

struct sim_task {
    char name[16];
    UBaseType_t prio, base;
    state_t state;
    wait_t wait;
    struct sim_queue *obj;
    bool timed;
    TickType_t wake;
    uint64_t order, run_us;
    uint32_t notes;
    int id, mutexes;
    node link;
    TaskFunction_t code;
    void *arg;
    pthread_t thread;
    pthread_cond_t cv;
};
struct sim_queue { uint8_t *buf; UBaseType_t len, size, count, head; bool mutex; struct sim_task *holder; };

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t main_cv = PTHREAD_COND_INITIALIZER;
static struct sim_task *turn, *current, *tasks[MAX_TASKS];
static struct sim_queue *queues[MAX_QUEUES];
static ring ready[configMAX_PRIORITIES];
static int n_tasks, n_queues, critical;
static bool started, killing, stuck, ended;
static TickType_t ticks_now;
static uint64_t now, next_tick, limit, order;
static sim_switch trace[TRACE];
static uint64_t n_trace;
static char error[256];

/* ------------------------------------------------------------------ whose turn */
/* Give the turn to a task, or to the caller of sim_run (NULL), and wait for it to come back. */
static void hand(struct sim_task *to, struct sim_task *me) {
    pthread_mutex_lock(&lock);
    turn = to;
    pthread_cond_signal(to ? &to->cv : &main_cv);
    while (me && turn != me && !killing) pthread_cond_wait(&me->cv, &lock);
    const bool die = killing;
    pthread_mutex_unlock(&lock);
    if (die) pthread_exit(NULL);
}

static void fail(const char *msg) {
    if (!error[0]) snprintf(error, sizeof error, "%s", msg);
    if (started && current && pthread_equal(pthread_self(), current->thread)) hand(NULL, current);      /* never handed back */
}

void vAssertCalled(const char *file, int line, const char *what) {
    char m[256];
    const char *base = strrchr(file, '/');
    snprintf(m, sizeof m, "assertion failed in task %s: %s (%s:%d)", current ? current->name : "none", what, base ? base + 1 : file, line);
    fail(m);
}

/* ------------------------------------------------------------------ ready lists */
static void ring_add(struct sim_task *t) {                       /* last to be visited, counting from the present position */
    ring *r = &ready[t->prio];
    node *n = &t->link;
    n->next = r->index; n->prev = r->index->prev;
    r->index->prev->next = n; r->index->prev = n;
    r->len++;
}
static void ring_remove(struct sim_task *t) {
    ring *r = &ready[t->prio];
    t->link.prev->next = t->link.next; t->link.next->prev = t->link.prev;
    if (r->index == &t->link) r->index = t->link.prev;
    r->len--;
}
static void set_priority(struct sim_task *t, UBaseType_t p) {
    if (t->state == READY) { ring_remove(t); t->prio = p; ring_add(t); } else t->prio = p;
}

/* Run the highest-priority ready task; the next in turn when several share that priority. */
static void dispatch(void) {
    struct sim_task *me = current;
    int p = configMAX_PRIORITIES - 1;
    while (ready[p].len == 0) p--;
    ring *r = &ready[p];
    r->index = r->index->next;
    if (r->index == &r->end) r->index = r->index->next;
    current = r->index->t;
    if (current == me) return;
    trace[n_trace++ % TRACE] = (sim_switch){now, current->id, (uint32_t)current->prio};
    hand(current, me && me->state != DELETED ? me : NULL);
}

static void block(wait_t why, struct sim_queue *q, TickType_t ticks) {
    struct sim_task *t = current;
    configASSERT(critical == 0);
    ring_remove(t);
    t->state = BLOCKED; t->wait = why; t->obj = q; t->order = ++order;
    t->timed = ticks != portMAX_DELAY; t->wake = ticks_now + ticks;
    dispatch();
}
static void unblock(struct sim_task *t) { t->state = READY; t->obj = NULL; ring_add(t); }

static struct sim_task *waiter(const struct sim_queue *q, wait_t why) {      /* highest priority, then longest waiting */
    struct sim_task *best = NULL;
    for (int i = 0; i < n_tasks; i++) {
        struct sim_task *t = tasks[i];
        if (t->state != BLOCKED || t->obj != q || t->wait != why) continue;
        if (!best || t->prio > best->prio || (t->prio == best->prio && t->order < best->order)) best = t;
    }
    return best;
}

/* ------------------------------------------------------------------ time */
static bool tick(void) {
    bool sw = false;
    ticks_now++;
    next_tick += TICK_US;
    for (;;) {
        struct sim_task *first = NULL;
        for (int i = 0; i < n_tasks; i++) {
            struct sim_task *t = tasks[i];
            if (t->state == BLOCKED && t->timed && t->wake == ticks_now && (!first || t->order < first->order)) first = t;
        }
        if (!first) break;
        unblock(first);
        sw = sw || first->prio > current->prio;
    }
    return sw || ready[current->prio].len > 1;                   /* a time slice ends */
}

void sim_work(uint32_t us) {
    struct sim_task *me = current;
    configASSERT(critical == 0);                                 /* long work with interrupts off would lose ticks */
    while (us > 0) {
        const uint64_t stop = next_tick < limit ? next_tick : limit;
        const uint32_t d = us < stop - now ? us : (uint32_t)(stop - now);
        now += d; us -= d; me->run_us += d;
        const bool sw = now == next_tick && tick();
        if (now == limit) hand(NULL, me);
        if (sw) dispatch();
    }
}

static void idle(void *arg) { (void)arg; for (;;) sim_work(0xffffffffu); }

/* ------------------------------------------------------------------ tasks */
static void *entry(void *p) {
    struct sim_task *t = p;
    pthread_mutex_lock(&lock);
    while (turn != t && !killing) pthread_cond_wait(&t->cv, &lock);
    const bool die = killing;
    pthread_mutex_unlock(&lock);
    if (die) return NULL;
    t->code(t->arg);
    if (t->state != DELETED) {
        char m[96];
        snprintf(m, sizeof m, "task %s returned: a FreeRTOS task must loop for ever or delete itself", t->name);
        fail(m);
    }
    return NULL;
}

BaseType_t xTaskCreate(TaskFunction_t code, const char *name, uint32_t stack, void *arg, UBaseType_t prio, TaskHandle_t *out) {
    (void)stack;
    configASSERT(prio < configMAX_PRIORITIES && n_tasks < MAX_TASKS);
    if (prio >= configMAX_PRIORITIES || n_tasks >= MAX_TASKS) return pdFAIL;
    struct sim_task *t = calloc(1, sizeof *t);
    if (!t) return pdFAIL;
    snprintf(t->name, sizeof t->name, "%s", name);
    t->prio = t->base = prio; t->code = code; t->arg = arg; t->id = n_tasks; t->link.t = t;
    pthread_cond_init(&t->cv, NULL);
    if (pthread_create(&t->thread, NULL, entry, t)) { free(t); return pdFAIL; }
    tasks[n_tasks++] = t;
    ring_add(t);
    if (out) *out = t;
    if (started && prio > current->prio) dispatch();
    return pdPASS;
}

void vTaskDelete(TaskHandle_t t) {
    configASSERT(t == NULL);
    ring_remove(current);
    current->state = DELETED;
    dispatch();
    pthread_exit(NULL);
}

void vTaskDelay(TickType_t ticks) { if (ticks > 0) block(ON_TIME, NULL, ticks); else dispatch(); }

BaseType_t xTaskDelayUntil(TickType_t *previous, TickType_t period) {
    configASSERT(period > 0);
    *previous += period;
    const int32_t left = (int32_t)(*previous - ticks_now);
    if (left > 0) block(ON_TIME, NULL, (TickType_t)left); else dispatch();
    return left > 0 ? pdTRUE : pdFALSE;
}

TickType_t xTaskGetTickCount(void) { return ticks_now; }
UBaseType_t uxTaskPriorityGet(TaskHandle_t t) { return (t ? t : current)->prio; }
void vTaskYield(void) { dispatch(); }
void vTaskEnterCritical(void) { critical++; }
void vTaskExitCritical(void) { configASSERT(critical > 0); critical--; }

BaseType_t xTaskNotifyGive(TaskHandle_t t) {
    t->notes++;
    if (t->state == BLOCKED && t->wait == ON_NOTIFY) {
        unblock(t);
        if (t->prio > current->prio) dispatch();
    }
    return pdPASS;
}

uint32_t ulTaskNotifyTake(BaseType_t clear, TickType_t ticks) {
    struct sim_task *me = current;
    if (me->notes == 0 && ticks > 0) block(ON_NOTIFY, NULL, ticks);
    const uint32_t n = me->notes;
    if (n > 0) me->notes = clear ? 0 : n - 1;
    return n;
}

/* ------------------------------------------------------------------ queues, semaphores, mutexes */
static struct sim_queue *make(UBaseType_t len, UBaseType_t size) {
    configASSERT(n_queues < MAX_QUEUES && len > 0);
    if (n_queues >= MAX_QUEUES || len == 0) return NULL;
    struct sim_queue *q = calloc(1, sizeof *q);
    if (!q || !(q->buf = calloc(len, size ? size : 1))) { free(q); return NULL; }
    q->len = len; q->size = size;
    return queues[n_queues++] = q;
}

static bool expired(TickType_t start, TickType_t ticks) { return ticks != portMAX_DELAY && ticks_now - start >= ticks; }

/* A mutex holder drops back to its own priority once it holds no mutex. */
static bool disinherit(struct sim_queue *q) {
    struct sim_task *h = q->holder;
    configASSERT(h == current);                                  /* only the holder may give a mutex */
    q->holder = NULL;
    if (--h->mutexes > 0 || h->prio == h->base) return false;
    set_priority(h, h->base);
    return true;
}

static BaseType_t send(struct sim_queue *q, const void *item, TickType_t ticks, bool overwrite) {
    const TickType_t start = ticks_now;
    configASSERT(q != NULL);
    while (q->count == q->len && !overwrite) {
        if (ticks == 0 || expired(start, ticks)) return pdFAIL;
        block(ON_SEND, q, ticks == portMAX_DELAY ? ticks : ticks - (ticks_now - start));
    }
    bool sw = q->mutex && disinherit(q);
    if (overwrite && q->count == q->len) q->count--;
    if (q->size) memcpy(q->buf + ((q->head + q->count) % q->len) * q->size, item, q->size);
    q->count++;
    struct sim_task *w = waiter(q, ON_RECEIVE);
    if (w) { unblock(w); sw = w->prio > current->prio; }
    if (sw) dispatch();
    return pdPASS;
}

QueueHandle_t xQueueCreate(UBaseType_t length, UBaseType_t item_size) { return make(length, item_size); }
BaseType_t xQueueSend(QueueHandle_t q, const void *item, TickType_t ticks) { return send(q, item, ticks, false); }
BaseType_t xQueueOverwrite(QueueHandle_t q, const void *item) { configASSERT(q->len == 1); return send(q, item, 0, true); }
UBaseType_t uxQueueMessagesWaiting(QueueHandle_t q) { return q->count; }

BaseType_t xQueueReceive(QueueHandle_t q, void *item, TickType_t ticks) {
    const TickType_t start = ticks_now;
    struct sim_task *me = current;
    bool lent = false;
    configASSERT(q != NULL);
    while (q->count == 0) {
        if (ticks == 0 || expired(start, ticks)) {
            if (lent && q->holder && q->holder->mutexes == 1) {  /* gave up waiting: the holder keeps only what others still lend */
                const struct sim_task *w = waiter(q, ON_RECEIVE);
                const UBaseType_t p = w && w->prio > q->holder->base ? w->prio : q->holder->base;
                if (p != q->holder->prio) set_priority(q->holder, p);
            }
            return pdFAIL;
        }
        if (q->mutex && q->holder && q->holder->prio < me->prio) { set_priority(q->holder, me->prio); lent = true; }
        block(ON_RECEIVE, q, ticks == portMAX_DELAY ? ticks : ticks - (ticks_now - start));
    }
    if (q->size) memcpy(item, q->buf + q->head * q->size, q->size);
    q->head = (q->head + 1) % q->len;
    q->count--;
    if (q->mutex) { q->holder = me; me->mutexes++; }
    struct sim_task *w = waiter(q, ON_SEND);
    if (w) { unblock(w); if (w->prio > me->prio) dispatch(); }
    return pdPASS;
}

SemaphoreHandle_t xSemaphoreCreateBinary(void) { return make(1, 0); }
SemaphoreHandle_t xSemaphoreCreateMutex(void) {
    struct sim_queue *q = make(1, 0);
    if (q) { q->mutex = true; q->count = 1; }
    return q;
}
BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t ticks) { return xQueueReceive(s, NULL, ticks); }
BaseType_t xSemaphoreGive(SemaphoreHandle_t s) {
    if (s->count == s->len) return pdFAIL;                       /* already given */
    return send(s, NULL, 0, false);
}

/* ------------------------------------------------------------------ simulator controls */
void sim_reset(void) {
    if (!stuck) {
        pthread_mutex_lock(&lock);
        killing = true;
        for (int i = 0; i < n_tasks; i++) pthread_cond_broadcast(&tasks[i]->cv);
        pthread_mutex_unlock(&lock);
        for (int i = 0; i < n_tasks; i++) { pthread_join(tasks[i]->thread, NULL); pthread_cond_destroy(&tasks[i]->cv); free(tasks[i]); }
        for (int i = 0; i < n_queues; i++) { free(queues[i]->buf); free(queues[i]); }
        killing = false;
        error[0] = 0;
    }
    n_tasks = n_queues = critical = 0;
    started = ended = false;
    turn = current = NULL;
    ticks_now = 0; now = 0; next_tick = TICK_US; limit = 0; order = 0; n_trace = 0;
    for (int p = 0; p < configMAX_PRIORITIES; p++) {
        ready[p].end.next = ready[p].end.prev = ready[p].index = &ready[p].end;
        ready[p].len = 0;
    }
}

void sim_start(void) {
    xTaskCreate(idle, "IDLE", configMINIMAL_STACK_SIZE, NULL, tskIDLE_PRIORITY, NULL);
    started = true;
}

int sim_run(uint32_t us) {
    if (error[0] || stuck) return 1;
    limit = us == 0xffffffffu ? UINT64_MAX : now + us;
    struct timespec give_up;
    clock_gettime(CLOCK_REALTIME, &give_up);
    give_up.tv_sec += 5;
    if (!current) {                                              /* first run: pick the first task without waiting for one to stop */
        dispatch();
    } else {
        hand(current, NULL);
    }
    pthread_mutex_lock(&lock);
    while (turn != NULL) {
        if (limit == UINT64_MAX) {
            pthread_cond_wait(&main_cv, &lock);
        } else if (pthread_cond_timedwait(&main_cv, &lock, &give_up) == ETIMEDOUT && turn != NULL) {
            stuck = true;                                        /* its thread can't be stopped: this copy of the library is finished */
            snprintf(error, sizeof error, "task %s is stuck in a loop that never blocks or uses time", current->name);
            break;
        }
    }
    pthread_mutex_unlock(&lock);
    return error[0] ? 1 : 0;
}

void vTaskStartScheduler(void) { sim_start(); sim_run(0xffffffffu); }
void vTaskEndScheduler(void) { ended = true; hand(NULL, current); }

const char *sim_error(void) { return error; }
uint64_t sim_now_us(void) { return now; }

uint32_t sim_trace(sim_switch *out, uint32_t max) {
    uint64_t n = n_trace < TRACE ? n_trace : TRACE;
    if (n > max) n = max;
    for (uint64_t i = 0; i < n; i++) out[i] = trace[(n_trace - n + i) % TRACE];
    return (uint32_t)n;
}

int sim_task_info(int i, char name[16], uint64_t *run_us) {
    if (i < 0 || i >= n_tasks) return 0;
    memcpy(name, tasks[i]->name, 16);
    *run_us = tasks[i]->run_us;
    return 1;
}
