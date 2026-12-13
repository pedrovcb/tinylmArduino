/* Virtual device: the same integer kernel, running on the PC and speaking the
 * same text protocol over stdin/stdout (docs/architecture.md §13.8).
 *
 * Latencies measured here are HOST timings and are only useful to check the
 * pipeline; every report built from a simulated run is watermarked SIMULATED.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "model_config.h"
#include "tinylm_infer.h"

static long now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000000L + (long)ts.tv_nsec / 1000L;
}

int main(void)
{
    char line[512];
    while (fgets(line, (int)sizeof(line), stdin) != NULL) {
        if (strncmp(line, "PING", 4) == 0) {
            printf("OK pong\n");
        } else if (strncmp(line, "INFO", 4) == 0) {
            printf("INFO id=%s bits=%d vocab=%d d_model=%d ctx=%d sram=%u\n",
                   tl_model_id(), TINYLM_BITS, TINYLM_VOCAB, TINYLM_D_MODEL,
                   TINYLM_CTX, (unsigned)tl_sram_bytes());
        } else if (strncmp(line, "MEM", 3) == 0) {
            printf("MEM sram_model=%u\n", (unsigned)tl_sram_bytes());
        } else if (strncmp(line, "RESET", 5) == 0) {
            printf("OK reset\n");
        } else if (line[0] == 'Q') {
            char *cursor = line + 1;
            int value;
            int consumed = 0;
            uint8_t ids[TINYLM_CTX];
            uint8_t count = 0;
            while (count < TINYLM_CTX &&
                   sscanf(cursor, "%d%n", &value, &consumed) == 1) {
                ids[count++] = (uint8_t)value;
                cursor += consumed;
            }
            if (count == 0) {
                printf("E empty_query\n");
                fflush(stdout);
                continue;
            }
            uint8_t out[TINYLM_MAX_STEPS];
            long start = now_us();
            uint8_t produced = tl_generate(ids, count, out, TINYLM_MAX_STEPS);
            long elapsed = now_us() - start;
            printf("A");
            for (uint8_t i = 0; i < produced; i++) {
                printf(" %u", (unsigned)out[i]);
            }
            printf(" | t_us=%ld | tok_us=%ld | peak_stack=0\n", elapsed,
                   produced > 0 ? elapsed / produced : elapsed);
        } else {
            printf("E bad_command\n");
        }
        fflush(stdout);
    }
    return 0;
}
