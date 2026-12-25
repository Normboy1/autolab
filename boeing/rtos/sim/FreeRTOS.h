/* Simulated FreeRTOS: the part of the FreeRTOS API used here, with the same names, types and rules, on simulated time.
 * Written from scratch; no FreeRTOS code. See kernel.c for what is and isn't modelled. */
#ifndef SIM_FREERTOS_H
#define SIM_FREERTOS_H
#include <stddef.h>
#include <stdint.h>

typedef long BaseType_t;
typedef unsigned long UBaseType_t;
typedef uint32_t TickType_t;

#define pdFALSE ((BaseType_t)0)
#define pdTRUE ((BaseType_t)1)
#define pdFAIL pdFALSE
#define pdPASS pdTRUE
#define configTICK_RATE_HZ 1000u
#define configMAX_PRIORITIES 8
#define configMINIMAL_STACK_SIZE 128
#define portMAX_DELAY ((TickType_t)0xffffffffu)
#define pdMS_TO_TICKS(ms) ((TickType_t)(ms))
#define tskIDLE_PRIORITY ((UBaseType_t)0)
void vAssertCalled(const char *file, int line, const char *what);
#define configASSERT(x) do { if (!(x)) { vAssertCalled(__FILE__, __LINE__, #x); } } while (0)
#endif
