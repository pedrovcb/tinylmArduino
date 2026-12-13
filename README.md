# tinylmArduino

Tiny language models for natural-language command parsing on the **Arduino Uno R3**
(ATmega328P) and **Arduino Uno R4** (Renesas RA4M1).

Given a natural-language command such as *"go forward thirty centimeters"*, a
model with tens of thousands of parameters runs **entirely on the
microcontroller** (no cloud, no FPU on the R3) and emits a short structured
command such as `FWD 30`. Every model in the ladder uses the same pipeline:
dataset generation, training, integer quantization, C export, firmware and
on-device benchmarking.

This repository accompanies the paper *Tiny Language Models for Entry-Level
Robotics* (CROS 2027) and is the source of every number reported there: no
result is typed by hand, all tables and figures are regenerated from
`results/raw/`.

Documentation starts at [`docs/README.md`](docs/README.md).

## License

MIT — see [`LICENSE`](LICENSE).
