# Model ladder

All models share one interface: a list of input token ids (`<= 12`) comes in, up
to three command tokens come out. What changes is the body and the budget.

| ID | Type | Board | Structure | Params | Weights in flash (int8) |
|---|---|---|---|---|---|
| B0 | keyword rules | R3, R4 | no model, hand-written matcher in C | 0 | 0 |
| B1 | classifier | R3, R4 | bag-of-words MLP, 3 output heads, d=16 | 14.7 K | ~15 KB |
| M-R3 | causal LM | R3 | 1 layer, d=16, 2 heads, ffn=64, ctx=12 | 10.5 K | ~10.5 KB |
| M-R4a | causal LM | R4 | 2 layers, d=48, 4 heads, ffn=192, ctx=12 | 77.4 K | ~77 KB |
| M-R4a-4b | causal LM | R4 | same as M-R4a, 4-bit weights (ablation) | 77.4 K | ~44 KB |
| M-R4b | causal LM | R4 | 3 layers, d=64, 4 heads, ffn=256, ctx=12 | 177.2 K | ~177 KB |

The optional GRU from the paper plan is **not** in this release: making a gated
recurrent cell bit-exact with the integer LUT kernel was judged higher risk than
it is worth for an ablation, and it is listed as future work. The ladder above is
what the repository actually trains, exports and measures.

Names follow `docs/architecture.md` §10: `<type>-<board>-<bits>b-d<d_model>-l<layers>`,
e.g. `lm-r3-8b-d16-l1`.

## Design decisions

The architecture is chosen so that the **integer path is exact**, not merely
"close": whatever the firmware computes with `int8`/`int32` can be reproduced
bit for bit by the NumPy reference (`infer_int`) and by the C core compiled on
the PC (golden host test).

1. **No data-dependent normalization at inference.** LayerNorm/RMSNorm need a
   dynamic rescale that is painful to make bit-exact in integer arithmetic.
   Instead each residual branch is multiplied by a fixed power of two
   (`branch_shift` in the model YAML) and the residual stream is rescaled by a
   constant. Learned per-layer gains are folded into the following linear
   weights at export time, so they cost nothing on the device. Documented
   deviation from the standard pre-norm transformer; it costs a little training
   stability and buys exactness and a very small kernel.
2. **One activation scale for the whole network** (`s_act`, per model). Adds and
   copies are then exact integer adds. Only linear outputs need requantization,
   with a 15-bit multiplier and a shift (`acc * mult >> shift`, rounded).
3. **Per-tensor symmetric weight quantization.** int8 by default
   (`[-127, 127]`), int4 (`[-7, 7]`, two values per byte) as the ablation. No
   per-channel scales: one multiplier per layer keeps the kernel and the header
   small, which matters on the R3. In the 4-bit export only the **linear
   matrices and the head** are packed; the embedding tables and RMSNorm gains
   stay int8 because the kernel reads them byte by byte (unpacking them would
   make the firmware disagree with the integer reference).
4. **ReLU in the FFN.** A LUT activation would be one more thing to reproduce;
   ReLU is exact, free, and enough for a two-token classification-style output.
5. **Integer softmax** (`attention: lut`): scores are requantized to int8, the
   maximum is subtracted, `exp` comes from a 255-entry LUT, and the weights are
   `(e_i * 255) / sum(e_i)` with integer division. Deterministic in C and NumPy.
6. **Greedy decoding with the grammar mask.** No softmax is needed to pick the
   argmax, and the mask guarantees a valid command (see
   `docs/task_and_grammar.md` §2).
7. **Weights in flash always.** `PROGMEM` + `pgm_read_*` on AVR, `const` on ARM.
   Nothing is copied to SRAM except the activation buffers.
8. **Vocabulary is part of the budget.** The English corpus needs 216 tokens
   (see `docs/task_and_grammar.md` §4): 3.5 KB of int8 embeddings at `d=16` in
   flash and 216 B of logits in SRAM. B1/M-R3 pay that cost on the R3; the
   reported budgets include it.

## Memory model

`src/tinylm/export/budget.py` predicts, before compiling:

```
flash_weights = sum(quantized weight bytes) + header arrays overhead
sram_work     = activations + KV cache + logits + serial/protocol buffers
```

For the transformer:

| Buffer | Size (M-R3) |
|---|---|
| activations (`ctx * d`, int8) | 192 B |
| Q/K/V tiles (`3 * ctx * d`) | 576 B |
| attention scores (`ctx * ctx`, int16) | 288 B |
| logits (vocab, int8) | 216 B |
| protocol buffers | 160 B |
| **total** | **~1.4 KB** |

There is no KV cache: the command is short, so the firmware simply re-runs the
prefix forward pass for each of the three output steps.

The R3 profile allows 1024 B of model budget, so M-R3 exceeds the budget and
`export_c.py` refuses to write the header unless `--allow-overflow` is passed.
That is a *prediction*, not a measurement.

The **compiler** (no board needed) is the other half: with arduino-cli 1.6.0,
B1 links on the R3 (1 307 B of SRAM, 741 B left for the stack) while
`lm-r3-8b-d16-l1` does not link (2 573 B of 2 048 B). Both reports are in
`results/build/uno_r3/`. So the honest result is "the baseline fits the R3, the
causal LM does not" — see `docs/hardware_notes.md` for the full table and for
what was collected without a board.

## Training

- PTQ by default (`scripts/quantize.py`); QAT is listed as an ablation, not
  implemented in this release.
- Adam, fixed seeds, early stopping on the validation split, exact-match metric.
- CPU only: the whole ladder trains in minutes.
- The float model and the quantized model are both evaluated; the paper reports
  the quantized numbers, because those are what the device runs.

## Baselines

- **B0** — keyword rules (Python for reference, C for the device). It is the
  "no AI" floor every reviewer asks for.
- **B1** — bag-of-words MLP with three output heads (intent, argument, end).
  Same quantization and export path as the LMs, so the comparison is fair.
