# Guia do professor — Arduino Uno R4 WiFi no Windows

Este guia leva você do **zero** (clonar o repositório) ao **resultado final**
(um `.zip` com o relatório completo para compartilhar). Todos os comandos são
para o **PowerShell** do Windows 10/11 e podem ser copiados e colados.

> **Importante:** os resultados dos testes **não ficam no repositório**. Eles são
> gerados localmente na sua máquina, em `results/`, `reports/` e `dist/`, que são
> ignorados pelo git. Você compartilha apenas o `.zip` final.

---

## 1. O que será feito na placa

- O firmware de teste é gravado **somente na área de aplicação** do RA4M1, pelo
  bootloader padrão (USB), usando o `arduino-cli` fixado pelo projeto.
- **Bootloader, fuses, lock bits, EEPROM/flash de dados e o ESP32-S3 do WiFi
  nunca são tocados.** O firmware só usa `LED_BUILTIN` e a serial USB.
- Antes de gravar, o `tinylm` tenta fazer backup do firmware original e o
  restaura ao final — inclusive se algo falhar ou você interromper com `Ctrl-C`.
  Toda escrita fica registrada em `audit.jsonl`.
- A placa deve ficar ligada **somente pelo cabo USB** (sem pilha, fonte externa,
  shields, fios, sensores ou motores conectados aos pinos).
- Se a leitura do firmware original não for suportada pelo bootloader do R4, o
  próprio fluxo pergunta se você tem o sketch original e explica como regravar.
  O R4 continua regravável pelo botão de reset (toque duplo) — o bootloader não
  é alterado.

---

## 2. Pré-requisitos

No Windows 10/11 você precisa de:

1. **Git** — verifique com `git --version`. Se não tiver: https://git-scm.com/download/win
2. **Python 3.10 ou superior** — verifique com `python --version` ou `py --version`.
   Se não tiver: https://www.python.org/downloads/ (marque **“Add python.exe to PATH”**).
   Alternativa por linha de comando: `winget install Python.Python.3.12`.
3. Um **cabo USB de dados** (não serve cabo só de carga) e uma porta USB direta
   no computador (evite hubs).
4. Internet apenas nesta etapa de setup (ele baixa o `arduino-cli` e o core
   `arduino:renesas_uno` em versões fixadas com verificação sha256).
5. A **Arduino IDE e qualquer monitor serial fechados** durante os testes.
6. A placa **Arduino Uno R4 WiFi** (o R4 Minima também funciona; o R3 é apenas
   análise de compilação neste escopo).

Não é necessário instalar nada globalmente nem executar como administrador. O
setup não altera a Arduino IDE nem um `arduino-cli` já instalado na máquina.

---

## 3. Passo 1 — Clonar o repositório

```powershell
git clone https://github.com/pedrovcb/tinylmArduino
cd tinylmArduino
```

Se a política de execução do PowerShell bloquear scripts, use sempre a forma
indicada no próximo passo (`powershell -ExecutionPolicy Bypass -File ...`).

---

## 4. Passo 2 — Configuração em um comando

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

O script cria:

- `.venv\` — ambiente Python isolado com só o necessário para testar (sem PyTorch);
- `.tools\arduino\` — `arduino-cli` fixado com sha256 e os cores Arduino;

e ao final imprime os próximos comandos. Pode levar alguns minutos na primeira
vez. Para rodar de novo depois, é seguro (idempotente).

> Dica: a partir daqui use `.\tinylm.cmd` — ele chama o CLI dentro do `.venv`
> sem precisar ativar o ambiente.

O `requirements.lock` tem hashes da combinação Linux/Python 3.12. Em outras
combinações (como Windows com Python 3.14), o script detecta sozinho e instala as
versões compatíveis a partir de `requirements.txt`; não é preciso fazer nada.

Para conferir a instalação sem placa, rode os testes automatizados:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 5. Passo 3 — Diagnóstico da máquina

```powershell
.\tinylm.cmd doctor
```

Ele verifica Python, `.venv`, dependências, `arduino-cli`, cores, permissões da
porta serial, espaço em disco e relógio. Cada falha vem com a causa provável e o
comando de correção. Se tudo estiver ok, prossiga.

---

## 6. Passo 4 — Conectar e detectar a placa (somente leitura)

Conecte o Arduino Uno R4 WiFi por USB e rode:

```powershell
.\tinylm.cmd detect
```

Saída esperada (a porta COM pode variar):

```
uno_r4_wifi      Arduino Uno R4 WiFi        port=COM5 fqbn=arduino:renesas_uno:unor4wifi ...
```

O `detect` é **somente leitura**: não grava nada. Confira se o FQBN é
`arduino:renesas_uno:unor4wifi`. O R4 usa USB nativo (CDC) e não precisa de
driver no Windows 10/11.

**Teste opcional sem placa** (recomendado antes de conectar):

```powershell
.\tinylm.cmd run --board sim --suite smoke
```

Isso exercita todo o pipeline em um dispositivo virtual e marca o resultado como
`SIMULATED`.

---

## 7. Passo 5 — Rodar os testes na placa

Primeiro o teste rápido (1 modelo, poucas frases):

```powershell
.\tinylm.cmd run --board auto --suite standard --all-models --confirm
```

O que acontece, em ordem, para cada modelo compatível com a placa:

1. detecção e conferência de identidade (placa/porta/FQBN);
2. checklist de segurança e confirmação USB-only (`--confirm`);
3. backup do firmware original (ou confirmação explícita do fallback);
4. compilação do sketch e gravação via bootloader;
5. **golden test** primeiro: se o firmware divergir da referência inteira, a
   execução daquele modelo é invalidada;
6. acurácia no dispositivo (teste e OOD), latência com `micros()` e memória;
7. **restore do firmware original** e registro de tudo em `audit.jsonl`;
8. geração do relatório consolidado dos modelos.

Se quiser só um modelo específico, use `--model <id>` (ex.:
`--model lm-r4-8b-d48-l2`). O comando `--suite smoke` faz uma verificação mais
curta com apenas o modelo padrão.

**O que responder se o backup não for possível:** o R4 normalmente não expõe
leitura completa do firmware pelo bootloader DFU. O fluxo então explica e pede
confirmação de que você conhece/tem o sketch original (você pode passar
`--no-backup-original-known` para declarar isso de antemão). O firmware de teste
é reversível: regrave seu sketch normalmente pela Arduino IDE ou use o duplo
toque no botão de reset para entrar em modo de recuperação.

**Recuperação em caso de upload interrompido:** dê **dois toques rápidos** no
botão de reset do R4 WiFi para voltar ao modo bootloader e rode novamente o
comando (ou `.\tinylm.cmd restore`).

---

## 8. Passo 6 — Gerar e verificar o relatório/pacote

```powershell
.\tinylm.cmd report --latest --zip
```

Isso gera:

- `reports\<data>_<placa>_<run>\report.md` — relatório completo (abra em
  qualquer editor Markdown ou no VS Code/Word);
- `dist\tinylm-<placa>-<run>.zip` — **o arquivo para compartilhar**;
- figuras, dados brutos CSV/JSON, `audit.jsonl`, `manifest.json` e hashes.

Verifique a integridade do pacote antes de enviar:

```powershell
.\tinylm.cmd verify --package .\dist\tinylm-uno_r4_wifi-*.zip
```

Deve aparecer `package ok: every hash matches` e um `fingerprint`. Envie o `.zip`
por e-mail/Drive/WhatsApp; se quiser, mande também o `fingerprint` por outro
canal.

**Conteúdo do `.zip`:** `report/report.md`, `report/figures/`, `report/data/`
(CSVs e `run.json` de cada modelo), `report/audit.jsonl`, `audit.jsonl`,
`report/manifest.json`, `PACKAGE.json`, `LEIA-ME.txt` e `SHA256SUMS`.

O relatório inclui resumo executivo, identificação do dispositivo, ambiente,
segurança/restore, metodologia, resultados por modelo (golden, acurácia, latência,
memória, erros), custo do idioma, orçamento estático do R3 (compilação apenas) e
comandos para reproduzir. Nenhum número é digitado à mão.

---

## 9. Passo 7 — Compartilhar

Envie **apenas** `dist\tinylm-uno_r4_wifi-*.zip`. Ele é autocontido, legível e
verificável. Dados sensíveis como número de série e MAC já aparecem redigidos
(hash curto + últimos caracteres).

---

## 10. Solução de problemas (Windows)

| Problema | Causa provável | Correção |
|---|---|---|
| “execução de scripts foi desabilitada” | ExecutionPolicy do PowerShell | rode `powershell -ExecutionPolicy Bypass -File .\setup.ps1` |
| `python` não encontrado | Python fora do PATH | reinstale marcando “Add to PATH” ou use `py`; o `setup.ps1` detecta ambos |
| placa não aparece no `detect` | IDE/monitor serial aberto ou cabo só de carga | feche a Arduino IDE, troque o cabo, use USB direto; confira a COM no Gerenciador de Dispositivos |
| FQBN diferente de `arduino:renesas_uno:unor4wifi` | placa Minima/clone/outra | se for R4 Minima use `--board uno_r4_minima`; se não for R4, não grave |
| upload falha / porta some | R4 reinicia o USB após gravar | aguarde a reconexão; se persistir, duplo toque no reset e tente de novo |
| `preflight failed: identity` | placa/porta não confere com o perfil | rode `.\tinylm.cmd detect` e use `--port COMx` explícito |
| erro de permissão/antivírus | script/executável bloqueado | libere a pasta do projeto no antivírus; nada precisa de administrador |
| sem internet no setup | `setup.ps1` baixa ferramentas fixadas | execute o setup uma vez com internet ou use `tinylm bundle` em outra máquina |

---

## 11. Checklist final

- [ ] `.\tinylm.cmd doctor` sem falhas críticas
- [ ] `.\tinylm.cmd detect` mostrou `uno_r4_wifi` e `arduino:renesas_uno:unor4wifi`
- [ ] executou `run --board auto --suite standard --all-models --confirm`
- [ ] golden test sem divergências em todos os modelos
- [ ] restore verificado aparece no relatório
- [ ] `report --latest --zip` gerou o `.zip`
- [ ] `verify --package` retornou `package ok`
- [ ] enviou o `.zip` de `dist\`
