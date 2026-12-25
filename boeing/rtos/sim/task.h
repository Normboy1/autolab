#ifndef SIM_TASK_H
#define SIM_TASK_H
#include "FreeRTOS.h"
typedef struct sim_task *TaskHandle_t;
typedef void (*TaskFunction_t)(void *);
BaseType_t xTaskCreate(TaskFunction_t code, const char *name, uint32_t stack, void *arg, UBaseType_t priority, TaskHandle_t *out);
void vTaskDelete(TaskHandle_t t);                       /* only NULL (the calling task) */
void vTaskStartScheduler(void);
void vTaskEndScheduler(void);
void vTaskDelay(TickType_t ticks);
BaseType_t xTaskDelayUntil(TickType_t *previous, TickType_t period);
#define vTaskDelayUntil(p, n) ((void)xTaskDelayUntil((p), (n)))
TickType_t xTaskGetTickCount(void);
UBaseType_t uxTaskPriorityGet(TaskHandle_t t);
BaseType_t xTaskNotifyGive(TaskHandle_t t);
uint32_t ulTaskNotifyTake(BaseType_t clear, TickType_t ticks);
void vTaskYield(void);
void vTaskEnterCritical(void);
void vTaskExitCritical(void);
#define taskYIELD() vTaskYield()
#define taskENTER_CRITICAL() vTaskEnterCritical()
#define taskEXIT_CRITICAL() vTaskExitCritical()
#endif
