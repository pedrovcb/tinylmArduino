**Português (Brasil)** | [English](README.md)

> **Professor(a): para rodar no Windows com o Arduino Uno R4 WiFi, siga o passo a passo de [`GUIA_R4_WIFI_WINDOWS.md`](GUIA_R4_WIFI_WINDOWS.md) — do clone ao `.zip` do relatório para compartilhar.**

# tinylmArduino

Modelos de linguagem minúsculos para interpretar comandos em linguagem natural no
**Arduino Uno R3** (ATmega328P) e no **Arduino Uno R4** (Renesas RA4M1).

Dado um comando como *"vá para frente trinta centímetros"*, um modelo com dezenas de
milhares de parâmetros roda **inteiro no microcontrolador** — sem nuvem, sem FPU no
R3 — e devolve um comando estruturado curto, como `FWD 30`. Todos os modelos da
escada passam pelo mesmo pipeline: geração do dataset, treino, quantização inteira,
exportação em C, firmware, benchmark no dispositivo e relatório gerado a partir dos
resultados brutos.

Este repositório acompanha o artigo *Tiny Language Models for Entry-Level Robotics*
(CROS 2027) e é a fonte de todos os números dele: nenhum resultado é digitado à mão.

## Início rápido

```bash
git clone https://github.com/pedrovcb/tinylmArduino
cd tinylmArduino
./setup.sh                                        # Windows: .\setup.ps1
source .venv/bin/activate
tinylm doctor                                     # diagnostica a máquina
tinylm run --board sim --suite smoke              # primeira execução, sem placa
tinylm detect                                     # varredura de placas (somente leitura, mostra o FQBN)
tinylm run --board uno_r4_minima --suite smoke --confirm
tinylm report --latest                            # relatório Markdown + figuras
```

O `setup.sh` instala tudo localmente (`.venv`, `.tools/arduino`), com versões
fixadas por sha256, e nunca usa `sudo` nem mexe na Arduino IDE. No Linux a porta
serial pertence ao grupo `uucp` (Arch) ou `dialout` (Debian/Ubuntu); o
`tinylm doctor` avisa e imprime o comando `usermod`. Para usar `arduino-cli`
manualmente, rode `source .tools/env.sh` uma vez.

## A escada de modelos

Todas as colunas abaixo foram coletadas **sem placa conectada** (veja a tabela
logo depois): acurácia pela referência inteira em NumPy, tamanhos pelo compilador.

| Modelo | Placa | Tipo | Parâmetros | val | test | ood | Orçamento 1 KB | Compilador (sem placa) |
|---|---|---|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | MLP bag-of-words | 14,7 K | 0.989 | 0.946 | 0.918 | acima (1 148 B) | **liga** — 21 794 B flash, 1 307 B SRAM |
| `lm-r3-8b-d16-l1` | Uno R3 | LM causal de 1 camada | 10,5 K | 0.891 | 0.924 | 0.876 | acima (2 364 B) | **não liga** — 2 573 B de 2 048 B |
| `lm-r4-8b-d48-l2` | Uno R4 | LM causal de 2 camadas | 77,4 K | 0.946 | 0.913 | 0.856 | dentro | liga — 124 156 B flash, 10 136 B SRAM |
| `lm-r4-8b-d64-l3` | Uno R4 | LM causal de 3 camadas | 177,2 K | 1.000 | 0.978 | 0.897 | dentro | liga — 227 332 B flash, 12 056 B SRAM |
| `lm-r4-4b-d48-l2` | Uno R4 | ablação em 4 bits | 77,4 K | 0.696 | 0.511 | 0.557 | dentro | liga — 91 356 B flash, 10 136 B SRAM |

São duas perguntas diferentes. **Orçamento** é a meta conservadora de 1 KB do
perfil do R3, usada pelo `export_c.py` antes de compilar. **Compilador** é o
resultado real do link com `arduino-cli 1.6.0`, gravado em
`results/build/<placa>/<modelo>/build.json` com `"method": "compiler-only"` e
`"board_attached": false`.

Por isso o par do R3 é interessante, e não apenas negativo: num chip com 2 KB de
SRAM em `ctx=12`, o baseline não generativo **liga** (sobram 741 B para a pilha) e
o LM causal não.

## O que foi coletado sem placa

| Informação | Como foi obtida | Placa? |
|---|---|---|
| Tamanho e sha256 do dataset | `scripts/gen_dataset.py` -> `data/generated/manifest.json` | **sem placa** |
| Acurácia float (val/test/ood) | treino na máquina, `scripts/train.py` | **sem placa** |
| Acurácia quantizada | `tinylm.infer_int` (NumPy inteiro, bit-exato com o núcleo C) | **sem placa** |
| Flash e SRAM estática | `arduino-cli compile` (tamanhos de link) | **sem placa** |
| Núcleo C == referência inteira | golden host: gcc compila o núcleo no PC | **sem placa** |
| Pipeline completo (protocolo, CSVs, relatório) | `tinylm run --board sim`, marcado `SIMULATED` | **sem placa** |
| Latência por token / fim a fim | `micros()` dentro do firmware | **com placa** |
| Pico de pilha e RAM livre | sonda de pilha do sketch (AVR) | **com placa** |
| Acurácia no dispositivo | benchmark pela serial | **com placa** |
| Golden test no hardware | comparação no dispositivo | **com placa** |
| Backup/restore verificado | adaptador da placa | **com placa** |

**Não existe nenhuma medição feita na placa neste repositório ainda**: nenhuma
latência, nenhum pico de pilha, nenhuma acurácia no dispositivo. Tudo o que exige
placa está marcado como `[VERIFICAR]` em `docs/reproducibility.md` e é preenchido
no primeiro `tinylm run --suite standard` em cada placa.

O `B0` (regras por palavra-chave, sem modelo) também faz parte da escada e está
implementado em Python (`src/tinylm/baselines/rules.py`) para a acurácia de
referência.

## O que vem no repositório

| Pasta | Conteúdo |
|---|---|
| `config/` | gramática da tarefa, um YAML por modelo, um por placa, regras de segurança e lock da toolchain |
| `data/` | gabaritos de frases (EN + pt-BR) e os splits gerados train/val/test/ood |
| `src/tinylm/` | dataset, modelos, treino, quantização, referência inteira, exportação, adaptadores de placa, camada de segurança, benchmark, relatório, simulador e CLI |
| `firmware/` | núcleo C portável, protocolo serial compartilhado e sketches para R3 e R4 |
| `artifacts/` | modelos quantizados, headers gerados, conjunto golden e manifesto sha256 |
| `results/` | CSVs brutos e relatórios de compilação (apenas execuções em hardware) |
| `tests/` | tudo o que roda sem placa, incluindo o golden host test |
| `docs/` | arquitetura, tarefa/gramática, escada, hardware, protocolo de bench, segurança, reprodutibilidade e reprodução |

## Rodando na placa

```bash
tinylm doctor                              # confere a máquina e imprime como corrigir
tinylm detect                              # somente leitura: FQBN + porta da placa
tinylm run --board uno_r4_wifi --suite standard --confirm
tinylm run --board uno_r3 --model mlp-r3-8b-d16 --suite standard --confirm
tinylm report --latest --zip               # um .zip para enviar + resumo + sha256
```

O modelo padrão depende da placa (`uno_r3` → `mlp-r3-8b-d16`, R4 →
`lm-r4-8b-d48-l2`); um modelo do R4 no R3 é recusado antes de compilar. Conecte
uma placa por vez, ou passe `--port` explicitamente. A execução pergunta três
confirmações, faz backup quando possível, compila, grava, espera a porta,
envia `PING` com retentativas e roda o **golden test primeiro** — se o firmware
não reproduzir a referência inteira, a execução é invalidada. No R4 (e em um R3
com optiboot) não é possível ler o firmware original de volta: a execução para e
pergunta se você tem o sketch original antes de gravar. Os resultados ficam em:

| Caminho | Conteúdo |
|---|---|
| `results/raw/<placa>/<modelo>/<run_id>/` | `run.json`, `accuracy.csv`, `latency.csv` |
| `results/build/<placa>/<modelo>/build.json` | flash/SRAM do compilador (não precisa de placa) |
| `reports/<data>_<placa>_<run_id>/` | `report.md`, figuras e dados brutos |
| `dist/tinylm-<placa>-<modelo>-<run>.zip` | o pacote para enviar; `tinylm verify --package` reconfere |

O Uno R4 WiFi (USB nativo + matriz de LED 12x8) é suportado; a matriz não é usada
pelo firmware do benchmark, que só aciona `LED_BUILTIN` e a serial. Guias:
[`docs/windows_r4.md`](docs/windows_r4.md) (português, Windows + R4 WiFi) e
[`docs/run_on_board.md`](docs/run_on_board.md) (inglês, Linux/macOS/Windows).

## Como a correção é garantida

- **Um único contrato inteiro.** O firmware, a referência em NumPy (`infer_int`) e o
  exportador compartilham o mesmo esquema de ponto fixo. O
  `tests/test_golden_host.py` compila o núcleo C real no PC e o compara token a token
  com a referência (0 divergências nas frases golden dos cinco artefatos publicados,
  incluindo os caminhos 4-bit e MLP).
- **Máscara gramatical.** A decodificação é restrita a cada passo, então é impossível
  emitir um comando inválido (verificado por `tests/test_grammar.py`).
- **Sem vazamento.** Os splits são atribuídos por gabarito; uma frase usada no treino
  nunca aparece em val/test, e o conjunto OOD é feito de formulações não vistas,
  comandos fora de escopo e números fora da grade.
- **Orçamento antes da compilação.** O `export_c.py` recusa um modelo que não cabe na
  placa (com `--allow-overflow` para medir e reportar o limite).

## Segurança em placas emprestadas

Só a área de aplicação da flash é escrita, pelo próprio bootloader da placa. O
firmware original é copiado antes, restaurado no final (inclusive em Ctrl-C ou
falha) e toda escrita fica registrada em `audit.jsonl`. Bootloader, fuses, lock bits,
EEPROM/NVS e qualquer pino além de `LED_BUILTIN` nunca são tocados; o firmware passa
por lint para isso antes de cada build. Veja
[`docs/safety.md`](docs/safety.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | o contrato do repositório |
| [`docs/task_and_grammar.md`](docs/task_and_grammar.md) | tarefa, intents, gramática de saída, discretização |
| [`docs/model_ladder.md`](docs/model_ladder.md) | modelos, decisões de projeto inteiro, orçamentos |
| [`docs/hardware_notes.md`](docs/hardware_notes.md) | limites de R3/R4, memória, como medir |
| [`docs/bench_protocol.md`](docs/bench_protocol.md) | suítes, golden test, latência, o que invalida |
| [`docs/safety.md`](docs/safety.md) | regras, backup/restore, checklist de empréstimo |
| [`docs/reproducibility.md`](docs/reproducibility.md) | sementes, versões, comando por trás de cada número |
| [`docs/reproduce.md`](docs/reproduce.md) | reprodução de ponta a ponta |

A documentação técnica é mantida em inglês, como o código; este README é a versão em
português do guia principal.

## Estado

- Dataset, treino, quantização, referência inteira, núcleo C, exportação, camada de
  segurança, simulador, CLI, benchmark e gerador de relatório: **implementados e
  testados sem hardware**.
- Execuções no dispositivo: **ainda não feitas** (nenhuma placa conectada à máquina
  que construiu esta revisão). Os tamanhos de flash/SRAM são saída do compilador,
  não medição na placa; toda métrica que exige hardware está marcada como
  `[VERIFICAR]` em `docs/reproducibility.md`.
- Extensão PT-BR: os gabaritos e um vocabulário separado estão no repositório; treinar
  modelos em português e normalizar números por extenso em português são trabalho
  futuro.
- Resultados de execução (hardware, simulado, relatórios e pacotes) **não são
  versionados**: são gerados localmente em `results/`, `reports/` e `dist/` e
  compartilhados pelo `.zip` gerado por `tinylm report --latest --zip`.
- Escopo v2: o Uno R4 é a placa de testes em hardware; o Uno R3 é apenas análise
  de orçamento por compilação (gravação exige `--enable-r3-hardware`).

## Licença

MIT — veja [`LICENSE`](LICENSE).
