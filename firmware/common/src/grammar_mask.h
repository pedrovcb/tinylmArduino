/* Grammar mask tables. The data comes from model_config.h, generated from
 * config/task.yaml by scripts/export_c.py. */
#ifndef TINYLM_GRAMMAR_MASK_H
#define TINYLM_GRAMMAR_MASK_H

#include <stdint.h>

#include "tinylm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Number of legal tokens at `step` given the intent already chosen (-1 if none). */
uint8_t tl_grammar_count(uint8_t step, int16_t intent_token);

/* The `index`-th legal token id (order is stable and matches the Python side). */
uint16_t tl_grammar_token(uint8_t step, int16_t intent_token, uint8_t index);

#ifdef __cplusplus
}
#endif

#endif /* TINYLM_GRAMMAR_MASK_H */
