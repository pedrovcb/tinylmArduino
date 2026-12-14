# tinylmArduino — Arquitetura e Funcionamento do Repositório

> Especificação do repositório de testes do artigo CROS 2027
> ("Tiny Language Models for Entry-Level Robotics: Natural-Language Command Parsing on Arduino Uno R3 and R4").
> Este documento descreve **como o repositório funciona e como está organizado**. O repositório será implementado por outra LLM; este arquivo é o contrato. Contexto científico e decisões do artigo estão em `CROS2027-article-plan.md`.

---

## 1. Objetivo

Um pipeline **reprodutível, de ponta a ponta**, que:

1. gera um dataset de comandos de robô em linguagem natural;
2. treina uma "escada" de modelos minúsculos (baselines + LMs autorregressivos);
3. quantiza e exporta cada modelo como código C para Arduino;
4. compila e grava o firmware no **Arduino Uno R3** e no **Uno R4**;
5. mede acurácia, latência e memória **no hardware real**;
6. produz tabelas e figuras direto dos resultados, usadas no artigo;
7. roda em **qualquer máquina** com poucos comandos (setup isolado, sem treino, com simulador para testar sem placa);
8. gera um **relatório completo por dispositivo** (identificação, especificações, ambiente, segurança, resultados);
9. faz tudo isso **sem risco para placas emprestadas**: só toca a área de aplicação, faz backup antes, restaura depois e registra cada escrita (ver §13–§16).

**Princípio central:** todo número do artigo precisa poder ser regenerado com um comando a partir deste repositório. Sem números digitados à mão.

## 2. Requisitos e ferramentas

- **Dependências em três grupos (extras):** `[bench]` (NumPy, pandas, matplotlib, pyserial, Jinja2, PyYAML: **sem PyTorch**), `[train]` (acrescenta PyTorch) e `[report-pdf]` (opcional, para PDF). Quem só vai testar placas instala só `[bench]` e usa os modelos já treinados em `artifacts/` (§13).
- **Treino (PC ou Colab):** Python 3.10+ e extra `[train]`. Fixar versões em `requirements.lock` (com hashes).
- **Firmware:** `arduino-cli` com os cores `arduino:avr` (R3) e `arduino:renesas_uno` (R4). Sem dependência da Arduino IDE.
- **Host de benchmark:** computador com USB e as duas placas (uma por vez ou simultâneas, cada uma em uma porta serial).
- **Sem GPU obrigatória:** os modelos têm dezenas de milhares de parâmetros e treinam em CPU em minutos.
- **Sem nuvem em tempo de execução:** a inferência é 100% no microcontrolador.

## 3. Visão geral do fluxo (pipeline)

```
 [1] gen_dataset ──► data/*.jsonl
        │
 [2] train ───────► runs/<model_id>/model.pt  (float)  + métricas float
        │
 [3] quantize ────► runs/<model_id>/model_q.npz (int8/int4) + métricas quantizadas (referência Python em inteiro)
        │
 [4] export_c ────► firmware/generated/<model_id>/model_data.h (PROGMEM/const) + model_config.h
        │
 [5] build+flash ─► arduino-cli compile/upload (R3 ou R4) + relatório flash/SRAM do compilador
        │
 [6] bench ───────► results/<board>/<model_id>/*.csv  (golden test, acurácia no device, latência, memória)
        │
 [7] report ──────► results/tables/*.tex  e  results/figures/*.pdf  → artigo
```

Cada etapa é um script/CLI independente, com entradas e saídas em arquivos, para poder rodar partes separadamente (por exemplo, treinar no Colab e só exportar/gravar no PC).

**Etapas acrescentadas para execução em hardware emprestado** (detalhes em §13–§16). O comando guiado `tinylm run` encadeia:
`doctor → detect (somente leitura) → preflight de segurança → backup → build → upload → bench → restore → verificação → report`.
O restore roda **sempre**, mesmo se o benchmark falhar ou for interrompido com Ctrl-C.

## 4. Estrutura de pastas

```
tinylmArduino/
├── README.md                    # visão geral e quickstart (curto, aponta para docs/)
├── LICENSE                      # MIT ou Apache-2.0 [DECIDIR]
├── requirements.txt             # dependências Python com versões fixas
├── Makefile                     # atalhos opcionais (no Windows tudo funciona só com o CLI `tinylm`)
├── pyproject.toml               # define o CLI `tinylm` e os extras [bench] / [train] / [report-pdf]
├── requirements.lock            # versões fixas com hashes
├── setup.sh / setup.ps1         # setup isolado em 1 comando (Linux/macOS / Windows)
│
├── docs/
│   ├── architecture.md          # este documento (cópia/versão viva)
│   ├── task_and_grammar.md      # tarefa, intents, gramática de saída, discretização
│   ├── model_ladder.md          # definição dos modelos B0, B1, M-R3, M-R4a, M-R4b, ...
│   ├── hardware_notes.md        # limites R3/R4, orçamento de memória, como medir
│   ├── bench_protocol.md        # protocolo de medição (repetições, aquecimento, serial)
│   └── reproducibility.md       # seeds, versões, como reproduzir cada tabela do artigo
│
├── config/
│   ├── task.yaml                # intents, argumentos permitidos, gramática
│   ├── models/                  # um YAML por modelo da escada (hiperparâmetros, bits, vocab)
│   ├── boards/                  # UM PERFIL POR PLACA: uno_r3.yaml, uno_r4_minima.yaml, uno_r4_wifi.yaml, esp32_devkit.yaml...
│   │                            #   (FQBN, MCU, clock, flash, SRAM, EEPROM/dados, FPU, assinatura esperada, fonte da especificação)
│   ├── toolchain.lock.yaml      # versões e sha256 do arduino-cli, cores, esptool
│   └── safety.yaml              # regras de segurança por família (pinos permitidos, limite de uploads, áreas proibidas)
│
├── data/
│   ├── templates/               # gabaritos de frases (EN; pt-br/ como extensão)
│   ├── generated/               # train/val/test/ood .jsonl (gerados, versionados ou com hash)
│   └── README.md                # formato dos dados e como regenerar
│
├── src/tinylm/                  # pacote Python
│   ├── data/                    # gerador de dataset, paráfrases, ruído, tokenizador (palavras)
│   ├── models/                  # B1 (MLP), LM transformer mínimo, GRU opcional
│   ├── train/                   # loops de treino, QAT/PTQ, avaliação
│   ├── quant/                   # quantização int8/int4, requantização por shifts, LUTs
│   ├── infer_int/               # REFERÊNCIA DE INFERÊNCIA EM INTEIRO (NumPy), bit-exata com o firmware
│   ├── export/                  # geração de model_data.h / model_config.h
│   ├── grammar/                 # máscara gramatical de decodificação restrita
│   ├── bench/                   # cliente serial, coleta, análise
│   ├── device/                  # ADAPTADORES DE PLACA (avr.py, renesas.py, esp32.py, sim.py): detect/identify/backup/upload/restore
│   ├── safety/                  # preflight, guardas, auditoria de escritas, lint de segurança do firmware
│   ├── report/                  # coleta de metadados, templates Jinja2, gráficos, manifest
│   ├── sim/                     # dispositivo virtual (núcleo C compilado no PC) para rodar o fluxo sem placa
│   └── cli.py                   # comando `tinylm` (doctor, detect, run, restore, report, verify, bundle)
│
├── scripts/                     # CLIs finas chamando src/tinylm
│   ├── gen_dataset.py
│   ├── train.py
│   ├── quantize.py
│   ├── export_c.py
│   ├── build_and_flash.py       # compila/grava via arduino-cli e salva relatório de flash/SRAM
│   ├── run_bench.py             # roda o protocolo no device e salva CSVs
│   └── make_report.py           # tabelas LaTeX e figuras para o artigo
│
├── firmware/
│   ├── common/                  # núcleo de inferência em C/C++ (biblioteca Arduino, AVR + ARM)
│   │   ├── library.properties   # faz o arduino-cli compilar e ligar o núcleo
│   │   └── src/
│   │       ├── tinylm_infer.h/.c    # matmul int8, requantização, LUTs, atenção, decodificação gulosa
│   │       ├── grammar_mask.h/.c    # máscara gramatical em C
│   │       ├── tinylm_protocol.h    # protocolo serial compartilhado pelos sketches
│   │       └── tinylm_config.h      # tipos e macros de portabilidade (PROGMEM no AVR, const no ARM)
│   ├── generated/               # saída de export_c.py (NÃO editar à mão; ignorado pelo git ou com hash)
│   ├── sketch_r3/               # sketch Arduino do R3 (inclui common + generated/<model>)
│   ├── sketch_r4/               # sketch Arduino do R4
│   └── baselines/               # B0 (regras) e B1 (MLP) em C
│
├── bench/
│   ├── serial_protocol.md       # protocolo texto/binário host ↔ device
│   └── test_sentences/          # frases usadas no benchmark (subconjuntos fixos do teste e do OOD)
│
├── results/
│   ├── raw/<board>/<model_id>/  # CSVs brutos de cada execução (timestamp, serial, versão do commit)
│   ├── tables/                  # .tex gerados
│   ├── figures/                 # .pdf/.png gerados
│   └── SUMMARY.md               # sumário legível das últimas execuções
│
├── tests/
│   ├── test_dataset.py          # divisões sem vazamento (por gabarito), gramática válida
│   ├── test_quant.py            # erro de quantização limitado
│   ├── test_infer_int.py        # referência inteira vs modelo float (tolerância)
│   ├── test_export.py           # header gerado compila e bate tamanhos
│   └── test_golden_host.py      # compila o núcleo C no PC e compara com infer_int (sem placa)
│
├── artifacts/                   # modelos quantizados, headers gerados e conjuntos de teste JÁ PRONTOS (com sha256): permite testar sem treinar
├── reports/                     # saída: reports/<data>_<placa>_<id-anonimizado>/ (report.md, report.pdf opcional, figures/, data/, manifest.json)
├── backups/                     # backups do firmware original das placas (no .gitignore; nunca publicar)
├── docker/                      # Dockerfile só para etapas SEM hardware (treino, export, golden host, compilação)
└── paper/                       # opcional: fontes LaTeX do artigo (IEEEtran) que incluem results/tables
```

## 5. Componentes principais

### 5.1 Dataset (`src/tinylm/data`, `scripts/gen_dataset.py`)
- Entrada: `config/task.yaml` e `data/templates/`.
- Saída: `data/generated/{train,val,test,ood}.jsonl`, cada linha: `{"text": "...", "target": ["FWD","30"], "template_id": "...", "split": "..."}`.
- Regras: semente fixa; divisão **por `template_id`** (um gabarito nunca aparece em dois splits); conjunto OOD com paráfrases nunca vistas e com comandos fora do escopo (`target = ["UNKNOWN"]`).
- Tokenizador **em nível de palavra** com vocabulário pequeno (alvo ≤ ~128 tokens no R3), `<unk>` para palavras desconhecidas, números normalizados.

### 5.2 Modelos (`src/tinylm/models`, `config/models/*.yaml`)
Cada YAML define: tipo (`mlp`, `transformer`, `gru`), `d_model`, nº de camadas, nº de cabeças, tamanho do vocabulário, comprimento máximo de contexto, bits de peso e de ativação, placa-alvo. Todos expõem a mesma interface (ids de entrada → tokens do comando). Escada e metas: ver `CROS2027-article-plan.md` §5.

### 5.3 Quantização (`src/tinylm/quant`)
- Pesos int8 por padrão; int4 (empacotado em nibbles) como ablação; ternário opcional.
- Requantização somente com inteiros e deslocamentos (shift); LUTs para softmax e funções de ativação.
- **`infer_int` é a verdade de referência:** uma implementação em NumPy puramente inteira, que deve reproduzir exatamente o que o C faz. Métricas "quantizadas" do artigo vêm dela e do device, nunca do modelo float.

### 5.4 Exportação (`src/tinylm/export`)
Gera, por modelo:
- `model_data.h`: pesos em `const` (ARM) ou `PROGMEM` (AVR), com leitura via `pgm_read_*` no R3;
- `model_config.h`: dimensões, escalas/shifts de requantização, tabela de gramática, tamanhos de buffer;
- relatório com o **orçamento estático de memória** previsto (flash de pesos; SRAM de ativações e KV-cache).

### 5.5 Núcleo de inferência em C (`firmware/common`)
- Um único código-fonte **portável** AVR/ARM, sem alocação dinâmica (`malloc` proibido), buffers estáticos dimensionados por `model_config.h`.
- Operações: embedding, matmul int8→int32, requantização, atenção ou GRU conforme o modelo, decodificação gulosa com máscara gramatical.
- Sem `float` no caminho do R3. No R4, float só se um modelo específico da escada o exigir e isso estiver registrado nos resultados.

### 5.6 Sketches (`firmware/sketch_r3`, `sketch_r4`)
Cada sketch implementa o **protocolo serial** (§6): recebe uma frase tokenizada, roda a inferência, devolve o comando e as métricas, e opcionalmente aciona saídas (LED/buzzer/motor) para a demonstração.

### 5.7 Benchmark (`src/tinylm/bench`, `scripts/run_bench.py`)
1. **Golden test:** envia N frases, compara a saída do device com `infer_int`. Qualquer divergência **invalida** as medições daquele modelo/placa até ser corrigida.
2. **Acurácia no device:** roda `test` e `ood` completos (ou subconjunto fixo documentado).
3. **Latência:** por token e fim-a-fim, medida no device com `micros()`; várias repetições; resultado com média e desvio.
4. **Memória:** flash e SRAM estática pelo relatório do compilador (`arduino-cli compile --show-properties`/saída de tamanho) + **pico de pilha** medido no device (stack painting).
5. Grava tudo em `results/raw/<board>/<model_id>/<timestamp>.csv` com: commit git, versão do core Arduino, versão do compilador, seed, modelo, placa.

## 6. Protocolo serial (resumo; detalhes em `bench/serial_protocol.md`)

- 115200 baud (R3) / mesma taxa (R4) — **[DECIDIR]** valores finais.
- Host → device: linha com ids de tokens (ex.: `Q 12 7 33 2\n`).
- Device → host: `A <tokens_saida> | t_us=<total> | tok_us=<media_por_token> | peak_stack=<bytes>\n`.
- Comandos de controle: `PING`, `INFO` (modelo, bits, tamanhos, versão do firmware), `MEM` (memória livre), `RESET`.
- O buffer serial do R3 consome SRAM; dimensionar `Serial` e contar isso no orçamento.

## 7. Orçamento de memória (regras para o R3)

- SRAM total: 2 KB. Reservar para pilha + Serial + variáveis globais + buffers do protocolo. O modelo recebe o que sobrar; meta inicial **≤ ~1 KB** de ativações + KV-cache + buffers de inferência.
- Pesos **sempre** em flash no R3. Flash disponível para pesos: ~28–30 KB após código e bootloader **[VERIFICAR com a saída real do compilador]**.
- O script `export_c.py` deve **falhar com erro claro** se o orçamento previsto estourar a placa-alvo, antes de qualquer tentativa de compilar.
- Se um modelo não couber ou não rodar no R3, registrar o limite com o relatório do compilador/medição. Isso é resultado do artigo, não bug a esconder.

## 8. Reprodutibilidade

- Seeds fixas em todas as etapas; registradas nos CSVs.
- Versões de PyTorch/NumPy/arduino-cli/cores em `requirements.txt` e `docs/reproducibility.md`.
- `make report` reconstrói tabelas e figuras **apenas** de `results/raw`. Nenhum número manual.
- Cada tabela do artigo tem uma linha em `docs/reproducibility.md` dizendo qual comando a gera.
- Commits de resultados incluem o hash do commit do código que os produziu.

## 9. Testes e CI

- `pytest` roda sem placa: dataset, quantização, referência inteira vs float, geração de headers, e **golden host** (núcleo C compilado no PC e comparado com `infer_int`).
- CI opcional (GitHub Actions) para o que não precisa de hardware, incluindo `arduino-cli compile` para R3 e R4 (verifica que compila e coleta flash/SRAM sem gravar).
- Testes com a placa (`run_bench.py`) são manuais ou em runner local, nunca no CI público.

## 10. Convenções

- Nomes de modelo: `<tipo>-<placa>-<bits>b-d<d_model>-l<camadas>` (ex.: `lm-r3-8b-d16-l1`).
- Código Python: tipado, formatado (ruff/black). C: padrão C11/C++11 compatível com avr-gcc e arm-none-eabi-gcc; sem exceções, sem RTTI, sem alocação dinâmica.
- Documentação em português ou inglês coerente por arquivo; **código, comentários e README em inglês** (o repositório será público e o artigo é em inglês).
- **Anonimato:** se a revisão for duplo-cega, **não** colocar o link do repositório nem nomes de autor no PDF submetido; liberar o repositório depois **[VERIFICAR regra do evento]**.

## 11. Roadmap de implementação (ordem sugerida para a LLM construtora)

1. Esqueleto do repositório, `requirements.txt`, `Makefile`, `config/`.
2. `gen_dataset` + testes + baselines B0/B1 em Python (acurácia de referência).
3. Modelo LM mínimo + treino + avaliação float.
4. Quantização + `infer_int` (referência inteira) + testes.
5. Núcleo C portável + `export_c` + **golden host** no PC (sem placa).
5b. **Camada de segurança e de dispositivo antes de qualquer gravação:** `config/boards/*.yaml`, `config/safety.yaml`, adaptadores `device/`, `safety/` (preflight, backup/restore, lint), **simulador `sim`** e `tinylm doctor/detect`. Nenhuma gravação em placa real antes disto passar nos testes.
6. Sketch R4 + protocolo serial + `run_bench` (primeiro hardware), já usando `tinylm run` com backup/restore.
7. Sketch R3 (PROGMEM, orçamento apertado) — iterar até caber/funcionar ou documentar o limite.
8. Escada completa, ablações, `make_report`.
9. Gerador de relatório (§15) completo, `tinylm verify`, `tinylm bundle`, perfil ESP32 (§16).
10. Documentação final e reprodutibilidade (`docs/safety.md`, `docs/reproduce.md`, checklist de empréstimo).

Marco mínimo para o artigo (se o tempo for curto): etapas 1–5 completas (tudo que não precisa da placa) + etapa 6 com o R4. O R3 entra assim que possível; a compilação para R3 (flash/SRAM) já pode ser reportada mesmo sem medições de tempo.

## 12. Itens em aberto

- **[DECIDIR]** Licença do repositório.
- **[DECIDIR]** Modelo principal do R3: transformer mínimo com KV-cache vs. GRU.
- **[DECIDIR]** Softmax: LUT inteira vs. atenção linear.
- **[DECIDIR]** Taxa serial e formato final do protocolo.
- **[DECIDIR]** Gramática final de comandos (ver plano do artigo §4).
- **[VERIFICAR]** Limites exatos de flash/SRAM utilizáveis em cada placa via saída real do compilador.

---

## 13. Reprodução em outra máquina

**Princípio:** clonar → 1 comando de setup → 1 comando de execução guiada. Nada instalado globalmente, nada de treino, nada de editar arquivos à mão.

### 13.1 Fluxo do usuário

```bash
git clone <repo> && cd tinylmArduino
./setup.sh                      # Windows: .\setup.ps1
tinylm doctor                   # diagnostica a máquina e diz exatamente como corrigir cada problema
tinylm run --board sim --suite smoke      # 1º teste SEM placa (dispositivo virtual)
tinylm detect                   # lista placas conectadas (SOMENTE LEITURA)
tinylm run --board auto --suite smoke     # teste guiado na placa real
tinylm report --latest          # (re)gera o relatório da última execução
```

### 13.2 O que o `setup` faz (e o que NÃO faz)
- Cria `.venv` local e instala o extra `[bench]` a partir de `requirements.lock` (sem PyTorch).
- Baixa o `arduino-cli` **na versão fixada**, confere o sha256 de `config/toolchain.lock.yaml` e instala os cores fixados num diretório **local** (`.tools/arduino/`), com configuração isolada. **Não altera** a Arduino IDE nem o `arduino-cli` que a máquina já tenha.
- Para ESP32: instala `esptool` fixado no `.venv`.
- **Não** exige administrador/root. A única exceção é a permissão da porta serial: o `doctor` detecta o problema (ex.: grupo `dialout`/`uucp` no Linux; driver CH340/CP210x no Windows) e **imprime o comando de correção sem executá-lo**.

### 13.3 Testar sem treinar
`artifacts/` contém, versionados e com sha256: modelos quantizados, `model_data.h`/`model_config.h` gerados, frases de teste fixas e as saídas de referência de `infer_int`. Assim, `tinylm run` funciona numa máquina sem PyTorch e sem GPU. O treino só é necessário para quem quer **refazer os modelos** (`pip install .[train]`).

### 13.4 Suítes de teste

| Suíte | Para quê | Uploads por modelo | Conteúdo |
|---|---|---|---|
| `smoke` | primeira conexão, conferir que tudo funciona | 1 | identificação, 1 modelo, golden test (20 frases), latência rápida |
| `standard` | resultados para o artigo | 1 por modelo da escada | golden test completo, acurácia ID/OOD no device, latência (N reps), memória |
| `full` | tudo + ablações | 1 por variante | `standard` + ablações + estatística ampliada |

Tempos estimados devem ser medidos e registrados em `docs/reproduce.md` depois da implementação **[VERIFICAR]**.

### 13.5 O que o `doctor` verifica
Sistema operacional e arquitetura; versão do Python; `.venv` presente; hashes do `requirements.lock`; `arduino-cli` e cores nas versões fixadas; `esptool` (se ESP32); permissões/drivers da porta serial; espaço em disco; relógio do sistema; se há outra aplicação usando a porta serial (IDE, monitor serial). Cada falha vem com a causa provável e o passo de correção.

### 13.6 Determinismo e verificação
- Seeds fixas; hashes (sha256) do dataset, de cada modelo, do `model_data.h`, do firmware compilado (`.hex`/`.bin`) e das configurações.
- Cada execução grava `manifest.json` com todos os hashes, versões e comandos.
- `tinylm verify <run>` recalcula os hashes e confirma que os dados do relatório não foram alterados e correspondem ao código/artefatos do commit registrado.

### 13.7 Contêiner e uso offline
- `docker/` serve **apenas para etapas sem hardware** (treino, exportação, golden host, compilação). Passar USB para contêiner é pouco confiável em macOS/Windows: as etapas com placa rodam sempre **nativamente**.
- `tinylm bundle` gera um `.zip` com ferramentas fixadas, cores e `artifacts/`, para máquinas sem internet.

### 13.8 Simulador (`--board sim`)
Um dispositivo virtual que executa o **mesmo núcleo C** compilado no PC e fala o mesmo protocolo serial (por pipe/pseudo-terminal). Serve para: primeiro teste de quem acabou de clonar o repositório, CI, desenvolvimento do relatório, e validação de toda a lógica de backup/restore em modo simulado. O relatório de uma execução simulada é marcado de forma inequívoca como **SIMULADO** (nunca confundir com hardware).

---

## 14. Segurança dos dispositivos emprestados

**Meta:** ao devolver a placa, ela deve estar **como estava** (mesmo firmware, mesmos dados, mesma configuração), e nada do teste pode colocá-la em risco.
**Ressalva honesta (escrever também em `docs/safety.md`):** nenhum software elimina 100% do risco (cabo USB defeituoso, descarga eletrostática, defeito prévio da placa). O que o repositório garante é que, em uso normal, **só a área de aplicação da flash e a RAM são tocadas, e tudo é reversível e auditado**.

### 14.1 Ameaças consideradas
1. Perder o firmware/sketch original do dono.
2. "Brickar" a placa (bootloader, fuses, tabela de partições).
3. Corromper ou desgastar EEPROM / flash de dados / NVS.
4. Dano elétrico (pinos acionados, curto, sobrecorrente, alimentação externa).
5. Deixar a placa em estado de teste ao final.
6. Desgaste da flash por uploads em excesso.
7. Vazar identificadores (número de série, MAC) em relatórios ou commits.

### 14.2 Regras rígidas (aplicadas pelo código e verificadas por testes)

| # | Regra | Como é imposta |
|---|---|---|
| S1 | **Nunca** alterar bootloader, fuses ou lock bits; **nunca** usar programador ISP/SWD/JTAG nem apagar o chip inteiro. Só upload pelo caminho padrão do bootloader da placa, para a área de aplicação. | adaptadores `device/` não expõem essas operações; lista proibida em `safety.yaml`; teste que varre os comandos gerados |
| S2 | **Nunca** escrever em EEPROM, flash de dados (R4) ou NVS (ESP32). O firmware de teste não pode referenciar essas APIs. | `safety/lint`: falha o build se encontrar `EEPROM.`, `eeprom_write`, `FlashStorage`, `Preferences`, `nvs_`, `esp_flash_write` etc. |
| S3 | **Política de pinos:** o firmware só usa `LED_BUILTIN` e a serial USB. Nenhum outro `pinMode/digitalWrite/analogWrite/tone`. Os demais pinos permanecem no estado de reset (entrada, alta impedância). | lint do firmware; allowlist por placa em `safety.yaml` |
| S4 | **Alimentação só por USB.** Nada em 5V/3V3/VIN; sem fonte externa; sem shields/fios nos pinos durante os testes. | preflight exige confirmação explícita; lembrado no relatório |
| S5 | Sem **watchdog**, sem alterar prescaler/clock, sem overclock, sem modos de sleep que desliguem o USB, sem alterar brown-out. | lint do firmware |
| S6 | **Limite de uploads** por placa e por execução (padrão proposto: `smoke` ≤ 4, `standard` ≤ 20, `full` ≤ 60) com contador persistente por placa. A flash do ATmega328P suporta ~10 000 ciclos de escrita (datasheet); o R4 e o ESP32 devem ter o valor conferido **[VERIFICAR]**. | `safety/` recusa ultrapassar sem `--allow-more-uploads` |
| S7 | **Backup antes da primeira escrita** e **restore ao final**, com verificação por hash. Se o backup for impossível, **parar**, a menos que o usuário passe `--no-backup-original-known` declarando que conhece e tem o firmware original. | ver §14.3 |
| S8 | **Identidade confirmada:** a placa declarada (`--board`) tem de bater com a detectada (VID/PID, assinatura do MCU, nome); porta passada explicitamente ou confirmada; **uma placa por vez**. Divergência → aborta antes de gravar. | `detect` + `preflight` |
| S9 | `--dry-run` imprime **todos** os comandos que seriam executados e não escreve nada. Compilar sem placa é sempre permitido. | adaptadores com modo dry-run |
| S10 | **Interrupção segura:** Ctrl-C/erro dispara o restore; lockfile `RUN_IN_PROGRESS`; na execução seguinte o repositório oferece `tinylm restore`. | `safety/session.py` |
| S11 | **Privacidade:** números de série e MACs aparecem nos relatórios só como hash curto + últimos 4 caracteres (`--no-redact` apenas local). `backups/` fica no `.gitignore`. | `report/` + teste |
| S12 | **Auditoria:** todo comando que escreve no dispositivo é registrado (hora, comando, intervalo de bytes, hash do que foi escrito) em `audit.jsonl` e resumido no relatório. | `safety/audit.py` |

### 14.3 Backup e restore por família (melhor esforço; **[VERIFICAR] cada método com hardware**)
- **AVR (R3):** ler a flash de volta via `avrdude`/bootloader, salvar `.hex` e sha256. Depois do teste, regravar o `.hex` e **reler para comparar**. Se a leitura não for possível, aplicar S7.
- **Renesas (R4 Minima/WiFi):** tentar leitura da flash de aplicação pelo bootloader/`bossac` (**[VERIFICAR]** se a leitura é suportada). No R4 WiFi, o **ESP32-S3 de bordo não é tocado**: só o RA4M1 é alvo.
- **ESP32:** `esptool read_flash` do **chip inteiro** antes de qualquer escrita; restore regrava a imagem completa e compara. **Atenção:** o upload padrão do core Arduino-ESP32 também grava bootloader, tabela de partições e app, então ESP32 é **risco maior**: backup completo é **obrigatório**, e o preflight aborta se detectar **secure boot** ou **flash encryption** (leitura somente via eFuse summary, sem queimar nada), pois o backup não seria restaurável. Nunca `erase_flash`, nunca `espefuse` com escrita.
- **Fallback quando não há backup restaurável:** gravar um sketch neutro (ex.: vazio/Blink), **avisar o dono em letras claras** de que o firmware original precisa ser regravado por ele, e registrar isso no relatório.
- **Recuperação de firmware travado:** como o bootloader não é alterado, a placa continua regravável (R3: reset via DTR; R4: duplo toque no botão de reset **[VERIFICAR procedimento]**; ESP32: segurar BOOT). Esse procedimento entra em `docs/safety.md`.

### 14.4 Checklist de empréstimo (gerado em `docs/safety.md` e mostrado pelo `preflight`)
1. Perguntar ao dono o que a placa executa hoje e se há cópia do sketch/projeto.
2. Fotografar a montagem; **remover** shields, fios, sensores e motores dos pinos.
3. Conectar **somente** o cabo USB (de boa qualidade, direto na máquina, sem hub).
4. Fechar IDE/monitor serial; conferir identidade da placa no `detect`.
5. Rodar `smoke` primeiro. Só depois `standard`/`full`.
6. Ao final: conferir "restore verificado" no relatório; devolver a placa com o relatório de segurança.

### 14.5 Segurança do próprio firmware de teste
- Sem alocação dinâmica; **canário de pilha** e checagem de limites nos buffers; em caso de estouro, o firmware responde `ERR` pela serial e entra em laço ocioso seguro (a placa segue regravável pelo bootloader).
- Entrada serial com limites de tamanho e *timeouts* (nunca bloqueia indefinidamente).
- Demonstração com **robô/motores** é uma build separada (`sketch_*_demo/`), opt-in, com mapa de pinos explícito e **sem** acionar carga direta pelos pinos (somente via driver/ponte H externa). **Nunca** faz parte do benchmark em placas emprestadas.

### 14.6 Testes de segurança (rodam sem hardware)
`tests/test_safety_lint.py` (firmware não usa APIs/pinos proibidos), `tests/test_commands_allowlist.py` (nenhum comando gerado contém operação proibida), `tests/test_backup_restore_sim.py` (backup → escrita → restore verificado no simulador, incluindo interrupção no meio), `tests/test_identity_guard.py` (placa errada aborta), `tests/test_redaction.py` (relatório sem número de série/MAC).

---

## 15. Relatório de execução

**Gerador:** `tinylm report [--run <id> | --latest] [--pdf] [--compare <id1> <id2> ...]`.
**Entrada:** somente arquivos de `results/raw/`, `runs/<id>/` e `manifest.json` (nenhum número digitado à mão).
**Saída:** `reports/<data>_<placa>_<id-anonimizado>/` contendo `report.md` (**sempre**), `report.pdf` (**opcional**: só se `pandoc`/`weasyprint` existirem; senão avisa e segue com o `.md`), `figures/`, `data/` (CSV/JSON brutos), `audit.jsonl` e `manifest.json`.

### 15.1 Conteúdo obrigatório do `report.md`

0. **Resumo executivo:** ID da execução, data/hora, suíte, **tipo de execução (HARDWARE ou SIMULADO)**, veredito por modelo (passou/falhou no golden test), principais números.
1. **Identificação do dispositivo** (duas colunas: *detectado* × *especificação de referência*):
   - nome comercial e família (ex.: Arduino Uno R3, Uno R4 Minima/WiFi, ESP32 DevKit), FQBN usado;
   - MCU (modelo exato, arquitetura), **assinatura do chip** lida, clock, flash total, SRAM, EEPROM/flash de dados, FPU, ADC/DAC e periféricos relevantes, tensão de operação;
   - USB: VID:PID, textos do descritor, conversor serial (ATmega16U2, CH340, CP210x...) e número de série (**redigido**, S11);
   - bootloader detectado (e versão, quando legível); no ESP32: revisão do chip, recursos (WiFi/BT), tamanho de flash, PSRAM, MAC (**redigido**), estado de segurança dos eFuses (somente leitura);
   - **coluna de conformidade:** destaca divergências entre o detectado e o perfil de referência (ex.: possível clone/placa falsificada, MCU diferente do esperado);
   - **fonte** de cada especificação de referência (documentação do fabricante) e data de consulta.
2. **Ambiente de teste:** SO, arquitetura, Python, versões de `arduino-cli`, cores, compilador (`avr-gcc`/`arm-none-eabi-gcc`/xtensa), `esptool`; commit do repositório + flag de árvore suja; hashes de dataset, modelos, headers e firmware; seeds; comandos executados.
3. **Segurança e restauração:** checklist de preflight respondido; backup (arquivo, tamanho, sha256) ou justificativa; **lista de todas as escritas** no dispositivo (do `audit.jsonl`); contador de uploads (desta execução e acumulado da placa); resultado do restore (**verificado: sim/não**, hash antes × depois); estado final da placa; resultado do lint de segurança.
4. **Metodologia:** protocolo de medição (aquecimento, repetições, como latência e memória foram medidas), definição de cada métrica.
5. **Resultados por modelo** (tabela e gráficos): memória de compilação (flash/SRAM estática e % do orçamento), **pico de pilha**/RAM livre medidos, golden test (nº de frases, divergências), acurácia no device × referência em Python (ID e OOD), taxa de comandos inválidos emitidos, rejeição de fora de escopo, **latência** (média, desvio, mínimo, máximo, p50/p95, N; por token e fim-a-fim), vazão; comparação com os baselines B0/B1.
6. **Análise de erros:** frases com falha (lista limitada), categorias de erro, matriz de confusão por intent.
7. **Comparação entre placas/execuções** (quando `--compare`): tabela e gráficos lado a lado, com a mesma escala.
8. **Anomalias e limitações:** *timeouts*, retransmissões serial, avisos, modelos que não couberam (com a saída do compilador), tudo que impacte a confiança nos números.
9. **Como reproduzir:** bloco com os comandos exatos desta execução e instrução de `tinylm verify`.
10. **Apêndice:** saídas brutas das ferramentas (somente leitura) usadas na identificação, índice dos arquivos de dados, glossário.

### 15.2 Regras do relatório
- **Honestidade:** métrica não medida aparece como `não medido` (nunca omitida nem estimada). Resultado negativo (modelo que não coube/não funcionou) é reportado com a evidência.
- Execução **SIMULADA** carrega marca d'água/rodapé em todas as páginas e **não** pode alimentar tabelas do artigo.
- O relatório é **reproduzível**: apagar `reports/` e rodar `tinylm report` produz o mesmo conteúdo (exceto a hora de geração).
- Relatórios para compartilhar usam redação (S11); o relatório local pode conter detalhes extras.

---

## 16. Suporte a outras placas (ex.: ESP32)

**Interface do adaptador** (`src/tinylm/device/base.py`), implementada por `avr.py`, `renesas.py`, `esp32.py` e `sim.py`:

```
detect()            -> lista de placas candidatas (somente leitura)
identify(port)      -> DeviceInfo (todos os campos de §15.1-1, somente leitura)
safety_checks()     -> lista de verificações de preflight específicas da família
backup(dest)        -> BackupResult (arquivo, sha256, cobertura)
upload(artifact)    -> UploadResult (registrado no audit.jsonl)
restore(backup)     -> RestoreResult (com releitura e comparação de hash)
serial_params()     -> baud, reset por DTR, timeouts
memory_probe()      -> como medir RAM livre/pico de pilha nesta família
```

**Para adicionar uma placa:** (1) criar `config/boards/<id>.yaml` (especificações + fonte + assinatura esperada + FQBN + regras de segurança); (2) criar/usar o adaptador da família; (3) criar `firmware/sketch_<id>/` incluindo `firmware/common`; (4) passar em `tests/test_adapter_contract.py` (contrato do adaptador, com mocks) e nos testes de segurança. Placa **sem** adaptador completo só pode **compilar** (`--dry-run`/compile-only): gravação fica bloqueada.

**ESP32 (opcional, risco maior):** ver §14.3. Além de backup completo obrigatório e checagem de secure boot/flash encryption, o perfil define uma partição de aplicação e **proíbe** tocar NVS/otadata. Resultados de ESP32 entram no artigo apenas como comparação, claramente separados dos de Uno.

---

## 17. Itens em aberto (acrescentados)

- **[VERIFICAR]** Suporte real a leitura de flash de volta no R3 (bootloader instalado na placa emprestada) e no R4; se não houver, aplicar S7 e o fallback.
- **[VERIFICAR]** Procedimento exato de recuperação por bootloader no R4 e FQBN corretos (R4 Minima × WiFi; ESP32 do dono).
- **[VERIFICAR]** Endurance de flash do RA4M1 e do ESP32 para calibrar S6.
- **[DECIDIR]** Limites finais de uploads por suíte (S6).
- **[DECIDIR]** Gerar PDF por padrão ou só sob `--pdf` (depende de dependências instaladas na máquina do avaliador).
- **[DECIDIR]** Perfil ESP32 entra na primeira versão ou depois do R3/R4.
- Perguntar ao dono das placas: R4 é Minima ou WiFi? Há algo conectado/gravado que não pode ser perdido? Qual o ESP32 exato (se for usado)?
