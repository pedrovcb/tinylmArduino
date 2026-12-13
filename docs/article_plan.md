# CROS 2027 — Plano do Artigo

> Documento de contexto para continuar o desenvolvimento do artigo com outra LLM.
> Gerado em 13/12/2026. Leia tudo antes de agir. Itens marcados **[DECIDIR]** ainda estão em aberto; itens marcados **[VERIFICAR]** não foram confirmados em fonte primária e não devem ser citados sem checagem.

---

## 1. Resumo da situação

- **Autor:** estudante/pesquisador brasileiro, trabalhando pelo celular (sem acesso fácil a computador agora). Tem fisicamente um **Arduino Uno R3** e um **Arduino Uno R4** para testes.
- **Evento:** CROS 2027 — Conference on Robotics (SBRobotica), São Paulo, 27–30/04/2027.
- **Datas oficiais (site sbrobotica.org, conferidas pelo autor):**
  - Submissão do manuscrito: **14/12/2026** (prazo oficial; horário/fuso limite **[VERIFICAR]** no site)
  - Resultado das revisões: 23/02/2027
  - Camera-ready e registro de autor: 07/04/2027
  - Evento: 27–30/04/2027
- **Regras de submissão (do site oficial):** artigo original, **em inglês**, **máximo de 6 páginas incluindo figuras, tabelas, agradecimentos e bibliografia**, PDF, template **IEEE para conference proceedings** (DOC ou LaTeX, `IEEEtran`).
- **Pendências do regulamento [VERIFICAR]:** se a revisão é duplo-cega (anonimizar autores/links/repositório?); se há exigência de PDF/A ou verificação de fontes (IEEE PDF eXpress); se há seção/trilha específica de IA.

## 2. Tema escolhido

**Título de trabalho (EN):**
*Tiny Language Models for Entry-Level Robotics: Natural-Language Command Parsing on Arduino Uno R3 and R4*

**Ideia central:** tornar modelos de linguagem pequenos (SLM/TLM) acessíveis a quem está começando em robótica, rodando **localmente, sem nuvem, em placas Arduino Uno** (as mais usadas por estudantes iniciantes). Um estudante fala/escreve um comando em linguagem natural e o robô o interpreta no próprio microcontrolador.

**Mindset (decisão do autor):** o R3 **não** será só um "baseline negativo". O objetivo é **fazer funcionar também no R3**, para maximizar a acessibilidade. Se o R3 não alcançar certo nível, isso deve ser reportado honestamente como limite empírico, mas a tentativa séria de fazê-lo funcionar é parte da contribuição.

### 2.1 Posicionamento honesto (importante para os revisores)

Não dizer que "rodamos um LLM no Arduino Uno". O que se afirma é mais preciso e defensável:

- Modelos de linguagem **autorregressivos minúsculos** (dezenas de milhares de parâmetros, vocabulário e gramática restritos), treinados para uma tarefa específica de robótica: converter linguagem natural em **comandos estruturados** para um robô simples.
- Inferência **inteira (int8 ou menor)**, com pesos em flash, sem float no R3.
- Uma **escada de modelos** (model ladder) com o mesmo pipeline para R3 e R4, mostrando como acurácia, latência e memória variam com o tamanho do modelo e a largura de bits.

Chamar de "language model" só onde for verdade tecnicamente (geração autorregressiva de tokens). Para a baseline não autorregressiva usar o termo "classifier".

### 2.2 Contribuições que o artigo pode reivindicar (somente se os experimentos sustentarem)

1. Um pipeline aberto e reprodutível (dados → treino → quantização → exportação C → firmware → benchmark) para rodar modelos de linguagem minúsculos em Arduino Uno R3 e R4.
2. Uma **escada de modelos** com resultados medidos em hardware real de acurácia × memória × latência para a tarefa de comando de robô.
3. **Decodificação restrita por gramática** garantindo que o robô nunca receba um comando inválido (relevante para segurança em robótica educacional).
4. Dataset de comandos de robô em linguagem natural (EN; PT-BR como extensão) liberado publicamente.
5. Análise dos gargalos reais (SRAM, KV-cache, flash, ausência de FPU no R3) e do que muda do R3 para o R4.

Se algum item não for sustentado pelos dados, **remova do artigo**; não inflar.

## 3. Hardware e limites reais

| | Uno R3 | Uno R4 (Minima/WiFi) |
|---|---|---|
| MCU | ATmega328P, 8 bits, 16 MHz | Renesas RA4M1, Cortex-M4, 48 MHz |
| SRAM | 2 KB | 32 KB |
| Flash | 32 KB (bootloader ocupa ~0,5 KB) | 256 KB |
| FPU | não | sim (precisão simples) |
| Observações | sem multiplicador de 16×16 eficiente; só `mul` 8×8; tudo em inteiro | R4 WiFi tem também um ESP32-S3 como coprocessador (opcional, fora do escopo principal) |

**[VERIFICAR]** os números acima na datasheet/documentação oficial antes de colocar no paper.

**Consequências de projeto:**
- No **R3**, pesos obrigatoriamente em **PROGMEM (flash)**; ativações e KV-cache em SRAM, que é ~2 KB no total (incluindo pilha, buffers de Serial, variáveis globais). Orçamento realista para o modelo: **≤ ~1 KB de SRAM** de trabalho. Isso favorece: vocabulário em nível de palavra (não de caractere), contexto curto (≤ ~12 tokens), 1 camada, `d_model` 16–32, ou alternativas recorrentes (GRU/RNN mínima) que não precisam de KV-cache.
- No **R4**, dá para ir mais longe: algumas dezenas até ~150–200 K parâmetros int8 em flash, contexto maior, 2 camadas, possivelmente ativações em float.
- Decodificação **gulosa (argmax)** dispensa softmax em hardware; atenção ainda precisa de softmax aproximado (LUT em inteiro) ou de uma variante de atenção linear/sem softmax **[DECIDIR]**.

## 4. Tarefa e dados

**Tarefa:** dado um comando em linguagem natural, gerar uma sequência curta de tokens que representa um comando estruturado para um robô diferencial de 2 rodas (o mais comum em kits educacionais).

Exemplos (EN):
- "go forward thirty centimeters" → `FWD 30`
- "turn right ninety degrees" → `TURN_R 90`
- "stop" → `STOP`
- "set speed to half" → `SPEED 50`
- "beep twice" → `BEEP 2`

**Gramática de saída (proposta, [DECIDIR] o conjunto final):** ~10 intents (`FWD, BACK, TURN_L, TURN_R, STOP, SPEED, BEEP, LED_ON, LED_OFF, WAIT`) × argumento numérico discretizado (ex.: 10, 20, 30, 45, 90, 180, 50…). Saída de ≤ 3 tokens.

**Dataset:**
- Gerado **por gabarito (templates) + paráfrases + ruído** (sinônimos, números por extenso/algarismos, ordem de palavras, erros de digitação leves), com divisão treino/val/teste **por gabarito** para medir generalização de verdade (não só decorar frases).
- Conjunto **fora de distribuição** (OOD): paráfrases nunca vistas, comandos fora do escopo (devem resultar em `UNKNOWN`/rejeição).
- **PT-BR** como extensão (alto valor para a conferência brasileira e para acessibilidade): mesmo pipeline com vocabulário PT. Se o tempo não permitir, listar como trabalho futuro.
- Tudo gerado por script com semente fixa, para reprodutibilidade; sem dados de terceiros → sem problemas de licença.

## 5. Modelos (escada de modelos)

Todos com a **mesma interface** (entrada: ids de tokens; saída: tokens do comando) para comparação justa.

| ID | Tipo | Alvo | Ideia |
|---|---|---|---|
| B0 | Regras/palavras-chave (regex) | R3, R4 | baseline "sem IA" (precisa existir; revisores vão perguntar) |
| B1 | Classificador bag-of-words/MLP mínimo | R3, R4 | baseline "IA não-generativa" |
| M-R3 | LM autorregressivo mínimo (1 camada, d=16–32, vocabulário por palavras, ~10–25 K params, pesos int8/int4) | R3 | meta: caber em 32 KB de flash e ≤ ~1 KB de SRAM de trabalho |
| M-R4a | Transformer pequeno (1–2 camadas, d=32–64, ~50–100 K params) | R4 | |
| M-R4b | Maior modelo que couber (~150–200 K params) | R4 | teto do R4 |
| (opc.) GRU | recorrente mínimo | R3, R4 | sem KV-cache, pode ganhar no R3 |

**Treino:** PyTorch no PC/Colab do autor, com **quantização consciente (QAT)** ou PTQ int8; avaliar também 4 bits e (opcional) ternário **[DECIDIR]** conforme tempo.
**Inferência no dispositivo:** inteira, requantização com deslocamentos (shift), tabelas (LUT) para softmax/ativações, decodificação gulosa com **máscara gramatical** (só tokens válidos a cada passo).
**Teste de correção:** a saída do firmware deve ser **idêntica bit a bit** à de uma referência em Python em inteiro (golden test) antes de qualquer medição de desempenho.

## 6. Experimentos e métricas

Medir **em hardware real** (não estimar):

1. **Acurácia** (exact-match do comando completo) em teste in-distribution e OOD; taxa de comandos inválidos emitidos (esperada 0% com gramática restrita) e taxa de rejeição correta de comandos fora de escopo.
2. **Latência:** tempo por token e fim-a-fim por comando (`micros()`), média e desvio em N repetições.
3. **Memória:** flash usada (saída do compilador), SRAM estática e **pico de pilha** (técnica de "stack painting" ou medição de heap livre).
4. **Escala:** curva acurácia × nº de parâmetros × bits × latência para cada placa.
5. **(Opcional) Energia:** só se houver multímetro/INA219 disponível; senão não reportar.
6. **Ablação:** largura de bits (8/4), `d_model`, nº de camadas, tamanho do vocabulário, com/sem máscara gramatical.
7. **Demonstração (opcional):** robô real simples (2 motores + ponte H) ou, no mínimo, LEDs/serial simulando o robô. Se não houver robô, usar LEDs e dizer isso claramente.

## 7. Estrutura do artigo (6 páginas, IEEEtran, dois colunas)

Distribuição aproximada (referências ocupam ~0,5 pg):

1. **Abstract** (~150 palavras) + palavras-chave
2. **Introduction** (0,6 pg): barreira de acesso à IA em robótica educacional; Arduino Uno como plataforma de entrada; pergunta de pesquisa; contribuições
3. **Related Work** (0,6 pg): TinyML; LLM/SLM em microcontroladores (ESP32 e similares); quantização; interfaces de linguagem natural para robôs
4. **System and Task Design** (0,8 pg): tarefa, gramática, dataset, arquitetura geral; figura do pipeline
5. **Models and On-Device Inference** (1,2 pg): escada de modelos, quantização, inferência inteira, orçamento de memória no R3 vs R4, decodificação restrita
6. **Experimental Setup** (0,5 pg): hardware, toolchain, protocolo de medição, golden test
7. **Results and Discussion** (1,5 pg): tabela principal (modelo × placa: acurácia, flash, SRAM, ms/token), gráfico acurácia × tamanho, o que o R3 consegue e o que não consegue, ablações
8. **Limitations and Future Work** (0,3 pg): tarefa restrita, não é um chatbot, PT-BR, robô físico, comparação com ESP32
9. **Conclusion** (0,2 pg)
10. **References** (~15–25 itens)

**Figuras/tabelas sugeridas (máx. 4–5 no total):** (1) diagrama do pipeline; (2) tabela de hardware/limites; (3) tabela principal de resultados; (4) gráfico Pareto acurácia × memória × latência; (5) tabela da ablação.

## 8. Revisão de literatura — o que procurar

Pontos a cobrir (a LLM deve **buscar e verificar cada referência**; nunca inventar citações, DOIs ou números):

- TinyML em geral e frameworks: TensorFlow Lite for Microcontrollers, Edge Impulse, MCUNet/MCUNetV2 **[VERIFICAR]**
- Modelos de linguagem pequenos: TinyStories (Eldan & Li, 2023), `llama2.c` (Karpathy) **[VERIFICAR]**
- Quantização extrema: BitNet / b1.58 (Ma et al., 2024), quantização int8/int4 em geral **[VERIFICAR]**
- Projetos recentes de LM em ESP32 (há trabalhos/relatos de modelo de ~28,9 M parâmetros no ESP32-S3 usando flash para a maior parte dos pesos, em 2026; o próprio texto da imprensa admite que o modelo só gera histórias curtas) **[VERIFICAR e citar a fonte primária, repositório do desenvolvedor, não a notícia]**
- Blog da Arduino sobre LLMs locais na placa UNO Q (jun/2026): abordagem de usar o modelo para interpretar linguagem e mapear para um conjunto fechado de comandos válidos **[VERIFICAR]**
- Interfaces de linguagem natural para robôs e uso de LLMs em robótica (SayCan, Code as Policies, etc.) **[VERIFICAR]**
- Robótica educacional com Arduino

**Lacuna a explorar:** praticamente todo trabalho existente usa ESP32/RP2040/Linux embarcado; há pouca ou nenhuma avaliação sistemática no **Uno R3/R4**, a placa mais comum entre iniciantes. **[VERIFICAR com busca antes de afirmar que "ninguém fez"; usar formulação cautelosa como "to the best of our knowledge".]**

## 9. Cronograma (ajustar à realidade)

**Realidade:** prazo oficial é **amanhã (14/12/2026)** e o autor está só no celular. Dois cenários:

- **Cenário A (submeter amanhã):** um artigo de 6 páginas com a tarefa, o pipeline e resultados **que realmente existirem** até lá. Mínimo aceitável: pipeline + modelos treinados + resultados de acurácia + medidas de flash/SRAM por compilação + pelo menos algumas medições de latência reais no R4. Tudo que não for medido deve ficar claramente como "work in progress / future work". Nunca preencher números sem medir.
- **Cenário B (prazo flexível):** em 2026 a edição anterior teve prorrogação. Vale perguntar à organização se há extensão. Não contar com isso.

**Ordem recomendada (ambos os cenários):**
1. Congelar tarefa, gramática e dataset (script gerador).
2. Treinar B0/B1 e M-R4a no PC/Colab → acurácia.
3. Exportar para C e compilar para R4 e R3 → obter flash/SRAM do compilador (não exige a placa).
4. Gravar nas placas e medir latência/golden test (exige computador + cabo USB).
5. Escrever o artigo em paralelo com o item 4, deixando as tabelas de resultado com os números reais assim que saírem.
6. Revisão final: limite de 6 páginas, template IEEE, referências verificadas, checagem de PDF.

**Pós-submissão (se aceito):** ampliar experimentos, PT-BR, robô físico, ablações, antes do camera-ready de 07/04/2027.

## 10. Regras para a LLM que continuar este trabalho

- **Honestidade acima de tudo:** não inventar resultados, medições, referências, DOIs ou nomes de autores. Se um dado não existe, escrever "a medir" ou omitir.
- Todo número no artigo deve vir de um arquivo em `results/` do repositório (ver `tinylm-arduino-repo-architecture.md`).
- Preferir afirmações pequenas e verdadeiras a grandes e frágeis. O pitch de "acessibilidade" deve ser sustentado por custo da placa, ausência de nuvem/internet, facilidade de reprodução e uso por iniciantes, **não** por exagero de capacidade.
- Manter o artigo em **inglês** (exigência do evento) e este plano em português.
- Verificar o template IEEEtran e o limite de 6 páginas **compilando o PDF** a cada versão.
- Ao citar notícias ou blogs, buscar a fonte primária (repositório, artigo, datasheet).

## 11. Itens em aberto

- **[DECIDIR]** Gramática final de comandos e discretização de argumentos.
- **[DECIDIR]** Atenção com softmax em LUT inteira vs. atenção linear vs. GRU como modelo principal do R3.
- **[DECIDIR]** Quantização: só int8, ou também int4/ternário.
- **[DECIDIR]** Com ou sem robô físico na demonstração.
- **[DECIDIR]** Incluir PT-BR agora ou deixar como trabalho futuro.
- **[VERIFICAR]** Revisão duplo-cega? Horário-limite exato? Exigências de PDF?
- **[VERIFICAR]** Todos os números de hardware e todas as referências da seção 8.
- Autor deve fornecer: nome(s) e afiliação para o cabeçalho; qual computador/ambiente de treino (PC com GPU, Colab?) estará disponível; se tem robô/motores/ponte H ou só as placas.
