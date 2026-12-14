# Serial protocol (host <-> device)

The same text protocol is spoken by the Arduino sketches and by the simulator
(`--board sim`), so the benchmark code is identical for both.

## Line format

Host to device, one command per line, `\n` terminated:

| Command | Meaning |
|---|---|
| `Q 12 7 33 2` | run inference on these input token ids (max `TINYLM_CTX`) |
| `PING` | liveness check, replies `OK pong` |
| `INFO` | model id, bits, vocabulary, `d_model`, context, static SRAM |
| `MEM` | static SRAM of the model plus free RAM (AVR only, else 0) |
| `RESET` | clear the stack high-water mark, replies `OK reset` |

Device to host:

| Reply | Meaning |
|---|---|
| `A <tok>... \| t_us=N \| tok_us=N \| peak_stack=N` | command tokens (without `<eos>`) plus timings |
| `OK ...` | control command accepted |
| `INFO key=value ...` | identification |
| `MEM key=value ...` | memory report |
| `E <reason>` | error (`bad_command`, `overflow`, `token_out_of_range`, `empty_query`) |

## Rules

- 115200 baud on both Unos (R3: hardware UART via the ATmega16U2; R4: native USB CDC).
- One command in flight; the host waits for the reply line with a timeout (3 s).
- `peak_stack` is the AVR stack high-water mark measured with the stack pointer
  after each command. On the R4 it is reported as `0`, which the benchmark
  records as **not measured** instead of inventing a number.
- On the simulator, `t_us` is a host timing: useful to check the pipeline, never
  a paper number. Runs from the simulator are marked `SIMULATED` in the report.
- The firmware never blocks indefinitely: the serial read is bounded and the
  input line is limited to `sizeof(line)-1` characters.
