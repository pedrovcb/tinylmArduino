/* Portability layer: PROGMEM on AVR, plain const on ARM.
 * No dynamic allocation anywhere in the kernel (safety rule S2/S5). */
#ifndef TINYLM_CONFIG_H
#define TINYLM_CONFIG_H

#include <stdint.h>
#include <string.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define TINYLM_ROM PROGMEM
#define TINYLM_R8(p) ((int8_t)pgm_read_byte(p))
#define TINYLM_R16(p) ((uint16_t)pgm_read_word(p))
#define TINYLM_R32(p) ((int32_t)pgm_read_dword(p))
#define TINYLM_IS_AVR 1
#else
#define TINYLM_ROM
#define TINYLM_R8(p) (*(const int8_t *)(p))
#define TINYLM_R16(p) (*(const uint16_t *)(p))
#define TINYLM_R32(p) (*(const int32_t *)(p))
#define TINYLM_IS_AVR 0
#endif

#define TINYLM_ACT_MAX ((int8_t)127)
#define TINYLM_ACT_MIN ((int8_t)-127)

/* One transformer layer, described by model_data.h. Pointers live in RAM so the
 * kernel can iterate without reading pointers out of flash. */
typedef struct {
    const int8_t *q;
    const int8_t *k;
    const int8_t *v;
    const int8_t *proj;
    const int8_t *fc1;
    const int8_t *fc2;
    const int32_t *q_bias;
    const int32_t *k_bias;
    const int32_t *v_bias;
    const int32_t *proj_bias;
    const int32_t *fc1_bias;
    const int32_t *fc2_bias;
    const int8_t *norm1;
    const int8_t *norm2;
    const int8_t *post1;
    const int8_t *post2;
    int32_t q_mult, k_mult, v_mult, proj_mult, fc1_mult, fc2_mult;
    uint8_t q_shift, k_shift, v_shift, proj_shift, fc1_shift, fc2_shift;
    int32_t res_mult, att_mult, attn_mult;
    uint8_t res_shift, att_shift, attn_shift;
} tinylm_layer_t;

#endif /* TINYLM_CONFIG_H */
