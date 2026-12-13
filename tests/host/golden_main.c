/* Host harness for the golden test: reads "n id0 id1 ..." lines on stdin and
 * prints "count tok0 tok1 ..." for each command, using the exact kernel that
 * runs on the board. */
#include <stdio.h>
#include <stdint.h>

#include "model_config.h"
#include "tinylm_infer.h"

int main(void)
{
    int count;
    while (scanf("%d", &count) == 1) {
        uint8_t ids[TINYLM_CTX];
        for (int i = 0; i < count; i++) {
            int value;
            if (scanf("%d", &value) != 1) {
                return 1;
            }
            ids[i] = (uint8_t)value;
        }
        uint8_t out[TINYLM_MAX_STEPS];
        uint8_t produced = tl_generate(ids, (uint8_t)count, out, TINYLM_MAX_STEPS);
        printf("%u", (unsigned)produced);
        for (uint8_t i = 0; i < produced; i++) {
            printf(" %u", (unsigned)out[i]);
        }
        printf("\n");
    }
    return 0;
}
