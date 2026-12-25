#ifndef SIM_SEMPHR_H
#define SIM_SEMPHR_H
#include "queue.h"
typedef QueueHandle_t SemaphoreHandle_t;
SemaphoreHandle_t xSemaphoreCreateMutex(void);          /* with priority inheritance; starts free */
SemaphoreHandle_t xSemaphoreCreateBinary(void);         /* no inheritance; starts taken */
BaseType_t xSemaphoreTake(SemaphoreHandle_t s, TickType_t ticks);
BaseType_t xSemaphoreGive(SemaphoreHandle_t s);
#endif
