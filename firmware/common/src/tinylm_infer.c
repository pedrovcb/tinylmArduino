/* Portable integer inference kernel (AVR + ARM + host).
 *
 * Every helper mirrors src/tinylm/infer_int/ops.py one to one. If one side
 * changes, the other must change too: tests/test_golden_host.py compiles this
 * file on the PC and compares outputs with the NumPy reference for the whole
 * golden set.
 *
 * No floats, no malloc, no dynamic dispatch: all buffers are static and sized
 * by the generated model_config.h.
 */
#include "tinylm_infer.h"

#include "grammar_mask.h"
#include "model_config.h"
#include "model_data.h"

#define TINYLM_SEQ (TINYLM_CTX * TINYLM_D_MODEL)

static int8_t buf_x[TINYLM_SEQ];
static int8_t buf_h[TINYLM_SEQ];

#if TINYLM_KIND == 0
static int8_t buf_logits[TINYLM_VOCAB];
static int8_t buf_q[TINYLM_SEQ];
static int8_t buf_k[TINYLM_SEQ];
static int8_t buf_v[TINYLM_SEQ];
static int8_t buf_ctx[TINYLM_SEQ];
static int8_t buf_ff[TINYLM_CTX * TINYLM_D_FF];
static int16_t buf_scores[TINYLM_CTX];
static uint16_t buf_exp[TINYLM_CTX];
#else
static int8_t buf_pool[TINYLM_D_MODEL];
static int8_t buf_logits3[3 * TINYLM_VOCAB];
#endif

/* ------------------------------------------------------------------ helpers */

static int8_t clamp8(int32_t value)
{
    if (value > TINYLM_ACT_MAX) {
        return TINYLM_ACT_MAX;
    }
    if (value < TINYLM_ACT_MIN) {
        return TINYLM_ACT_MIN;
    }
    return (int8_t)value;
}

static int32_t div_floor(int32_t numerator, int32_t denominator)
{
    int32_t quotient = numerator / denominator;
    int32_t remainder = numerator % denominator;
    if (remainder != 0 && ((remainder < 0) != (denominator < 0))) {
        quotient--;
    }
    return quotient;
}

#if TINYLM_KIND == 0
static int32_t isqrt32(int32_t value)
{
    if (value <= 0) {
        return 1;
    }
    int32_t x = value;
    int32_t y = (x + 1) / 2;
    while (y < x) {
        x = y;
        y = (x + value / x) / 2;
    }
    return x < 1 ? 1 : x;
}
#endif /* transformer-only */

static int8_t requant(int32_t acc, int32_t mult, uint8_t shift)
{
    int64_t product = (int64_t)acc * (int64_t)mult;
    if (shift > 0) {
        product = (product + ((int64_t)1 << (shift - 1))) >> shift;
    }
    if (product > TINYLM_ACT_MAX) {
        return TINYLM_ACT_MAX;
    }
    if (product < TINYLM_ACT_MIN) {
        return TINYLM_ACT_MIN;
    }
    return (int8_t)product;
}

static int8_t weight_at(const int8_t *weights, uint32_t index)
{
#if TINYLM_BITS == 4
    uint8_t packed = (uint8_t)TINYLM_R8(&weights[index >> 1]);
    uint8_t nibble = (index & 1u) ? (uint8_t)(packed >> 4) : (uint8_t)(packed & 0x0Fu);
    if (nibble & 0x08u) {
        return (int8_t)(nibble - 16);
    }
    return (int8_t)nibble;
#else
    return TINYLM_R8(&weights[index]);
#endif
}

static void linear_row(const int8_t *x, uint16_t in_dim, const int8_t *weights,
                       const int32_t *bias, int32_t mult, uint8_t shift,
                       int8_t *out, uint16_t out_dim)
{
    for (uint16_t o = 0; o < out_dim; o++) {
        int32_t acc = 0;
        for (uint16_t i = 0; i < in_dim; i++) {
            /* The index is in elements, not bytes: 4-bit tensors are packed two
             * per byte, so row starts can be odd and a row pointer is not valid. */
            acc += (int32_t)x[i] * (int32_t)weight_at(weights, (uint32_t)o * in_dim + i);
        }
        acc += TINYLM_R32(&bias[o]);
        out[o] = requant(acc, mult, shift);
    }
}

#if TINYLM_KIND == 0
static void rmsnorm(const int8_t *x, const int8_t *gamma, int8_t *out, uint16_t dim)
{
    int32_t squares = 0;
    for (uint16_t i = 0; i < dim; i++) {
        squares += (int32_t)x[i] * (int32_t)x[i];
    }
    int32_t rms = isqrt32(squares / (int32_t)dim);
    if (rms < 1) {
        rms = 1;
    }
    for (uint16_t i = 0; i < dim; i++) {
        int32_t numerator = (int32_t)TINYLM_NORM_FACTOR * (int32_t)TINYLM_R8(&gamma[i]) *
                            (int32_t)x[i];
        out[i] = clamp8(div_floor(numerator + rms / 2, rms));
    }
}
#endif /* transformer-only */

/* x = rmsnorm(x + branch) over `len` positions. */
#if TINYLM_KIND == 0
static void residual_norm(const int8_t *branch, int8_t *x, const int8_t *gamma,
                          int32_t res_mult, uint8_t res_shift, uint8_t len)
{
    for (uint8_t t = 0; t < len; t++) {
        for (uint16_t i = 0; i < TINYLM_D_MODEL; i++) {
            uint32_t index = (uint32_t)t * TINYLM_D_MODEL + i;
            int8_t residual = requant(x[index], res_mult, res_shift);
            int16_t sum = (int16_t)residual + (int16_t)branch[index];
            x[index] = clamp8(sum);
        }
        rmsnorm(&x[(uint32_t)t * TINYLM_D_MODEL], gamma,
                &buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
    }
    memcpy(buf_x, buf_h, (uint16_t)(len * TINYLM_D_MODEL));
}
#endif /* transformer-only */

/* ---------------------------------------------------------------- embedding */

static void embed(const uint8_t *ids, uint8_t len)
{
    for (uint8_t t = 0; t < len; t++) {
        uint8_t token = ids[t];
        if (token >= TINYLM_VOCAB) {
            token = 0;
        }
        for (uint16_t i = 0; i < TINYLM_D_MODEL; i++) {
            int32_t value =
                (int32_t)TINYLM_R8(&TINYLM_TOK[(uint32_t)token * TINYLM_D_MODEL + i]);
#if TINYLM_KIND == 0
            value += (int32_t)TINYLM_R8(&TINYLM_POS[(uint32_t)t * TINYLM_D_MODEL + i]);
#endif
            if (value > 127) {
                value = 127;
            }
            if (value < -127) {
                value = -127;
            }
            buf_x[(uint32_t)t * TINYLM_D_MODEL + i] =
                requant((int32_t)value, TINYLM_EMB_MULT, TINYLM_EMB_SHIFT);
        }
    }
}

/* ------------------------------------------------------------- transformer */
#if TINYLM_KIND == 0
static void attention_layer(const tinylm_layer_t *layer, uint8_t len)
{
    for (uint8_t t = 0; t < len; t++) {
        rmsnorm(&buf_x[(uint32_t)t * TINYLM_D_MODEL], layer->norm1,
                &buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
    }
    for (uint8_t t = 0; t < len; t++) {
        const int8_t *row = &buf_h[(uint32_t)t * TINYLM_D_MODEL];
        linear_row(row, TINYLM_D_MODEL, layer->q, layer->q_bias, layer->q_mult,
                   layer->q_shift, &buf_q[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
        linear_row(row, TINYLM_D_MODEL, layer->k, layer->k_bias, layer->k_mult,
                   layer->k_shift, &buf_k[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
        linear_row(row, TINYLM_D_MODEL, layer->v, layer->v_bias, layer->v_mult,
                   layer->v_shift, &buf_v[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
    }

    for (uint8_t head = 0; head < TINYLM_N_HEADS; head++) {
        uint16_t base = (uint16_t)head * TINYLM_D_HEAD;
        for (uint8_t i = 0; i < len; i++) {
            const int8_t *qi = &buf_q[(uint32_t)i * TINYLM_D_MODEL + base];
            int16_t top = -32768;
            for (uint8_t j = 0; j <= i; j++) {
                const int8_t *kj = &buf_k[(uint32_t)j * TINYLM_D_MODEL + base];
                int32_t acc = 0;
                for (uint16_t d = 0; d < TINYLM_D_HEAD; d++) {
                    acc += (int32_t)qi[d] * (int32_t)kj[d];
                }
                int8_t score = requant(acc, layer->att_mult, layer->att_shift);
                buf_scores[j] = score;
                if (score > top) {
                    top = score;
                }
            }
            uint32_t total = 0;
            for (uint8_t j = 0; j <= i; j++) {
                int32_t index = (int32_t)top - (int32_t)buf_scores[j];
                if (index > 255) {
                    index = 255;
                }
                uint16_t weight = TINYLM_R16(&TINYLM_EXP_LUT[index]);
                buf_exp[j] = weight;
                total += weight;
            }
            for (uint16_t d = 0; d < TINYLM_D_HEAD; d++) {
                int32_t acc = 0;
                for (uint8_t j = 0; j <= i; j++) {
                    uint16_t weight = (uint16_t)(((uint32_t)buf_exp[j] * 255u) / total);
                    acc += (int32_t)weight *
                           (int32_t)buf_v[(uint32_t)j * TINYLM_D_MODEL + base + d];
                }
                buf_ctx[(uint32_t)i * TINYLM_D_MODEL + base + d] =
                    requant(acc, layer->attn_mult, layer->attn_shift);
            }
        }
    }

    for (uint8_t t = 0; t < len; t++) {
        linear_row(&buf_ctx[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL, layer->proj,
                   layer->proj_bias, layer->proj_mult, layer->proj_shift,
                   &buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
    }
    residual_norm(buf_h, buf_x, layer->post1, layer->res_mult, layer->res_shift, len);

    for (uint8_t t = 0; t < len; t++) {
        rmsnorm(&buf_x[(uint32_t)t * TINYLM_D_MODEL], layer->norm2,
                &buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
        linear_row(&buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL, layer->fc1,
                   layer->fc1_bias, layer->fc1_mult, layer->fc1_shift,
                   &buf_ff[(uint32_t)t * TINYLM_D_FF], TINYLM_D_FF);
        for (uint16_t i = 0; i < TINYLM_D_FF; i++) {
            int8_t value = buf_ff[(uint32_t)t * TINYLM_D_FF + i];
            buf_ff[(uint32_t)t * TINYLM_D_FF + i] = value > 0 ? value : 0;
        }
        linear_row(&buf_ff[(uint32_t)t * TINYLM_D_FF], TINYLM_D_FF, layer->fc2,
                   layer->fc2_bias, layer->fc2_mult, layer->fc2_shift,
                   &buf_h[(uint32_t)t * TINYLM_D_MODEL], TINYLM_D_MODEL);
    }
    residual_norm(buf_h, buf_x, layer->post2, layer->res_mult, layer->res_shift, len);
}
#endif /* transformer-only */

void tl_forward(const uint8_t *ids, uint8_t len)
{
    if (len == 0 || len > TINYLM_CTX) {
        len = (uint8_t)TINYLM_CTX;
    }
    embed(ids, len);
#if TINYLM_KIND == 0
    for (uint8_t layer = 0; layer < TINYLM_N_LAYERS; layer++) {
        attention_layer(&TINYLM_LAYERS[layer], len);
    }
    linear_row(&buf_x[(uint32_t)(len - 1) * TINYLM_D_MODEL], TINYLM_D_MODEL, TINYLM_HEAD,
               TINYLM_HEAD_BIAS, TINYLM_HEAD_MULT, TINYLM_HEAD_SHIFT, buf_logits,
               TINYLM_VOCAB);
#else
    static int32_t total[TINYLM_D_MODEL];
    for (uint16_t i = 0; i < TINYLM_D_MODEL; i++) {
        total[i] = 0;
    }
    for (uint8_t t = 0; t < len; t++) {
        for (uint16_t i = 0; i < TINYLM_D_MODEL; i++) {
            total[i] += (int32_t)buf_x[(uint32_t)t * TINYLM_D_MODEL + i];
        }
    }
    for (uint16_t i = 0; i < TINYLM_D_MODEL; i++) {
        buf_pool[i] = clamp8(div_floor(total[i] + (int32_t)len / 2, (int32_t)len));
    }
    linear_row(buf_pool, TINYLM_D_MODEL, TINYLM_H0, TINYLM_H0_BIAS, TINYLM_H0_MULT,
               TINYLM_H0_SHIFT, &buf_logits3[0], TINYLM_VOCAB);
    linear_row(buf_pool, TINYLM_D_MODEL, TINYLM_H1, TINYLM_H1_BIAS, TINYLM_H1_MULT,
               TINYLM_H1_SHIFT, &buf_logits3[TINYLM_VOCAB], TINYLM_VOCAB);
    linear_row(buf_pool, TINYLM_D_MODEL, TINYLM_H2, TINYLM_H2_BIAS, TINYLM_H2_MULT,
               TINYLM_H2_SHIFT, &buf_logits3[2 * TINYLM_VOCAB], TINYLM_VOCAB);
#endif
}

/* ----------------------------------------------------------------- decoding */

static int16_t pick_token(const int8_t *row, uint8_t step, int16_t intent_token)
{
    uint8_t count = tl_grammar_count(step, intent_token);
    int16_t best = -1;
    int8_t best_value = -128;
    for (uint8_t k = 0; k < count; k++) {
        uint16_t token = tl_grammar_token(step, intent_token, k);
        if (token >= TINYLM_VOCAB) {
            continue;
        }
        int8_t value = row[token];
        if (value > best_value) {
            best_value = value;
            best = (int16_t)token;
        }
    }
    return best;
}

uint8_t tl_generate(const uint8_t *ids, uint8_t len, uint8_t *out, uint8_t max_tokens)
{
#if TINYLM_KIND == 0
    uint8_t prompt[TINYLM_CTX];
    uint8_t prompt_len = len > TINYLM_CTX ? (uint8_t)TINYLM_CTX : len;
    memcpy(prompt, ids, prompt_len);
    uint8_t produced = 0;
    int16_t intent_token = -1;
    for (uint8_t step = 0; step < max_tokens && step < TINYLM_MAX_STEPS; step++) {
        tl_forward(prompt, prompt_len);
        int16_t token = pick_token(buf_logits, step, intent_token);
        if (token < 0 || token == TINYLM_EOS) {
            break;
        }
        out[produced++] = (uint8_t)token;
        if (step == 0) {
            intent_token = token;
        }
        if (prompt_len < TINYLM_CTX) {
            prompt[prompt_len++] = (uint8_t)token;
        }
    }
    return produced;
#else
    tl_forward(ids, len);
    uint8_t produced = 0;
    int16_t intent_token = -1;
    for (uint8_t step = 0; step < max_tokens && step < TINYLM_MAX_STEPS; step++) {
        int16_t token = pick_token(&buf_logits3[(uint32_t)step * TINYLM_VOCAB], step, intent_token);
        if (token < 0 || token == TINYLM_EOS) {
            break;
        }
        out[produced++] = (uint8_t)token;
        if (step == 0) {
            intent_token = token;
        }
    }
    return produced;
#endif
}

const int8_t *tl_logits(void)
{
#if TINYLM_KIND == 0
    return buf_logits;
#else
    return buf_logits3;
#endif
}

const char *tl_model_id(void)
{
    return TINYLM_MODEL_ID;
}

uint16_t tl_sram_bytes(void)
{
    uint16_t total = (uint16_t)(sizeof(buf_x) + sizeof(buf_h));
#if TINYLM_KIND == 0
    total = (uint16_t)(total + sizeof(buf_logits));
    total = (uint16_t)(total + sizeof(buf_q) + sizeof(buf_k) + sizeof(buf_v) + sizeof(buf_ctx));
    total = (uint16_t)(total + sizeof(buf_ff) + sizeof(buf_scores) + sizeof(buf_exp));
    total = (uint16_t)(total + sizeof(TINYLM_LAYERS));
#else
    total = (uint16_t)(total + sizeof(buf_pool) + sizeof(buf_logits3));
#endif
    return total;
}
