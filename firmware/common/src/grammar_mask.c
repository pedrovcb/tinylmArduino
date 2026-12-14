#include "grammar_mask.h"

#include "model_config.h"

static int16_t intent_index(int16_t token)
{
    if (token < 0) {
        return -1;
    }
    for (uint16_t i = 0; i < TINYLM_N_INTENTS; i++) {
        if ((int16_t)TINYLM_R16(&TINYLM_INTENT_IDS[i]) == token) {
            return (int16_t)i;
        }
    }
    return -1;
}

static uint16_t arg_offset(int16_t index)
{
    uint16_t offset = 0;
    for (int16_t i = 0; i < index; i++) {
        offset = (uint16_t)(offset + TINYLM_R16(&TINYLM_INTENT_ARG_COUNT[i]));
    }
    return offset;
}

uint8_t tl_grammar_count(uint8_t step, int16_t intent_token)
{
    if (step == 0) {
        return (uint8_t)TINYLM_N_INTENTS;
    }
    int16_t index = intent_index(intent_token);
    if (index < 0) {
        return 0;
    }
    uint8_t args = (uint8_t)TINYLM_R16(&TINYLM_INTENT_ARG_COUNT[index]);
    if (step == 1) {
        return args > 0 ? args : 1; /* 1 == <eos> */
    }
    if (step == 2) {
        return args > 0 ? 1 : 0;
    }
    return 0;
}

uint16_t tl_grammar_token(uint8_t step, int16_t intent_token, uint8_t index)
{
    if (step == 0) {
        if (index >= TINYLM_N_INTENTS) {
            return TINYLM_EOS;
        }
        return TINYLM_R16(&TINYLM_INTENT_IDS[index]);
    }
    int16_t intent = intent_index(intent_token);
    if (intent < 0) {
        return TINYLM_EOS;
    }
    uint8_t args = (uint8_t)TINYLM_R16(&TINYLM_INTENT_ARG_COUNT[intent]);
    if (step == 1 && index < args) {
        uint16_t offset = arg_offset(intent);
        return TINYLM_R16(&TINYLM_INTENT_ARGS[offset + index]);
    }
    return TINYLM_EOS;
}
