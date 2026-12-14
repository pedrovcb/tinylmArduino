**Português (Brasil)** | [English](README.md)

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
tinylm detect                                     # varredura de placas (somente leitura)
tinylm run --board uno_r4_minima --suite smoke --confirm
tinylm report --latest                            # relatório Markdown + figuras
```

O `setup.sh` instala tudo localmente (`.venv`, `.tools/arduino`), com versões
fixadas por sha256, e nunca usa `sudo` nem mexe na Arduino IDE.

## A escada de modelos

| Modelo | Placa | Tipo | Parâmetros | val | test | ood | Cabe? |
|---|---|---|---|---|---|---|---|
| `mlp-r3-8b-d16` | Uno R3 | MLP bag-of-words | 14,7 K | 0.989 | 0.946 | 0.918 | flash sim, **SRAM não** |
| `lm-r3-8b-d16-l1` | Uno R3 | LM causal de 1 camada | 10,5 K | 0.891 | 0.924 | 0.876 | flash sim, **SRAM não** |
| `lm-r4-8b-d48-l2` | Uno R4 | LM causal de 2 camadas | 77,4 K | 0.946 | 0.913 | 0.856 | sim |
| `lm-r4-8b-d64-l3` | Uno R4 | LM causal de 3 camadas | 177,2 K | 1.000 | 0.978 | 0.897 | sim |
| `lm-r4-4b-d48-l2` | Uno R4 | ablação em 4 bits | 77,4 K | 0.696 | 0.511 | 0.557 | sim |

As acurácias são exact match do comando completo, medidas com a **referência
inteira** (`tinylm.infer_int`), que é o que o dispositivo executa. As linhas do R3
são resultados negativos honestos: a flash cabe, mas o conjunto de trabalho estático
em SRAM não cabe no orçamento de 1 KB de modelo de um chip com 2 KB de SRAM em
`ctx=12`. Veja `docs/hardware_notes.md` e `artifacts/README.md`.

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

## Como a correção é garantida

- **Um único contrato inteiro.** O firmware, a referência em NumPy (`infer_int`) e o
  exportador compartilham o mesmo esquema de ponto fixo. O
  `tests/test_golden_host.py` compila o núcleo C real no PC e o compara token a token
  com a referência (0 divergências nas 60 frases golden do artefato publicado).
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
  que construiu esta revisão). Tudo o que exige hardware está marcado como
  `[VERIFICAR]` em `docs/reproducibility.md`.
- Extensão PT-BR: os gabaritos e um vocabulário separado estão no repositório; treinar
  modelos em português e normalizar números por extenso em português são trabalho
  futuro.

## Licença

MIT — veja [`LICENSE`](LICENSE).
