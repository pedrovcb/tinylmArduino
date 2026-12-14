/* Integer inference kernel shared by the sketches, the simulator and the host
 * golden test. Mirrors src/tinylm/infer_int exactly; see docs/model_ladder.md. */
#ifndef TINYLM_INFER_H
#define TINYLM_INFER_H

#include <stdint.h>

#include "tinylm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runs one forward pass and leaves the last-position logits in tl_logits(). */
void tl_forward(const uint8_t *ids, uint8_t len);

/* Greedy decoding with the grammar mask. Returns the number of command tokens
 * written to `out` (never more than TINYLM_MAX_STEPS, <eos> excluded). */
uint8_t tl_generate(const uint8_t *ids, uint8_t len, uint8_t *out, uint8_t max_tokens);

/* Logits of the last forward pass: TINYLM_VOCAB int8 for the transformer,
 * 3 * TINYLM_VOCAB for the MLP (one block per output position). */
const int8_t *tl_logits(void);

const char *tl_model_id(void);
uint16_t tl_sram_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* TINYLM_INFER_H */
