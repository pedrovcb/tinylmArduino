> **Guia principal atualizado:** siga [`../GUIA_R4_WIFI_WINDOWS.md`](../GUIA_R4_WIFI_WINDOWS.md) (do clone ao `.zip` para compartilhar). Este arquivo permanece como notas técnicas de apoio.

# Windows + Arduino Uno R4 WiFi — passo a passo

Guia curto para rodar o benchmark numa máquina Windows com o **Uno R4 WiFi** e
devolver o resultado em um único arquivo. Tudo é instalado dentro da pasta do
repositório; nada global, sem administrador, sem mexer na Arduino IDE.

## 1. O que precisa estar na máquina

- Windows 10 ou 11, com o cabo USB da placa.
- **Python 3.10+** de <https://python.org> — na instalação, marque
  **"Add python.exe to PATH"**.
- **Git** (<https://git-scm.com>) para clonar.
- A placa ligada **só pelo cabo USB**, sem shield, fio ou fonte externa.

## 2. Instalar e preparar (uma vez)

Abra o **PowerShell** na pasta onde quer o projeto e rode:

```powershell
git clone https://github.com/pedrovcb/tinylmArduino
cd tinylmArduino
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\tinylm doctor
```

O `setup.ps1` cria o `.venv`, instala as dependências e baixa o `arduino-cli`
**na versão fixada** (conferindo o sha256) para `.tools\arduino`, junto com os
cores necessários. Se o `doctor` reclamar de alguma coisa, ele imprime o comando
de correção.

> A primeira execução baixa ~400 MB de toolchain. É uma vez só.

## 3. Conferir a placa

```powershell
.\.venv\Scripts\tinylm detect
```

Deve aparecer algo como:

```
uno_r4_wifi     Arduino Uno R4 WiFi     port=COM5 vid=0x2341 pid=0x1002
```

Se não aparecer: feche a Arduino IDE e qualquer monitor serial, troque o cabo
(alguns cabos só carregam) e confira o COM no Gerenciador de Dispositivos. O R4
usa USB nativo e **não precisa instalar driver** no Windows 10/11.

## 4. Rodar os testes

```powershell
.\.venv\Scripts\tinylm run --board uno_r4_wifi --suite standard
```

O comando vai:

1. perguntar três coisas antes de gravar (só USB, nada nos pinos, IDE fechada);
2. avisar que **este modelo não permite backup do firmware original** e pedir
   confirmação de que você tem o sketch original;
3. compilar e gravar o firmware no R4 WiFi;
4. rodar o **golden test** (o firmware tem que reproduzir exatamente a referência
   em Python inteiro — qualquer divergência invalida a execução);
5. medir acurácia (teste e OOD), latência e memória;
6. gerar o resultado em `results\raw\uno_r4_wifi\...`.

Se quiser só um teste rápido de 1 minuto antes: `--suite smoke`.

## 5. Gerar o arquivo para enviar

```powershell
.\.venv\Scripts\tinylm report --latest --zip
```

Saída:

```
package : ...\dist\tinylm-uno_r4_wifi-lm-r4-8b-d48-l2-20261214T1530.zip
sha256  : 3f9c...
resumo  : lm-r4-8b-d48-l2 @ uno_r4_wifi | test 91.3% | ood 85.6% | 412 us/token | golden 0 div
```

**Envie pelo WhatsApp:** o `.zip` e, no texto, copie a linha `resumo` e o
`sha256`. O zip tem ~100 KB.

## 6. Onde ficam os resultados

```
results\raw\uno_r4_wifi\<modelo>\<run_id>\
    run.json        tudo: ambiente, hashes, board, golden, acurácia, latência
    accuracy.csv    frase por frase (esperado × previsto)
    latency.csv     cada repetição, tempo por token
reports\<data>_uno_r4_wifi_<run_id>\
    report.md       relatório legível + figuras
    data\           cópia dos CSVs e do run.json
dist\tinylm-uno_r4_wifi-...zip   pacote para enviar
```

O `zip` já contém tudo (relatório, figuras, CSVs, `run.json`, `audit.jsonl` e um
`SHA256SUMS`). Quem receber pode conferir com:

```powershell
.\.venv\Scripts\tinylm verify --package dist\tinylm-uno_r4_wifi-...zip
```

## 7. Se algo der errado

| Sintoma | O que fazer |
|---|---|
| `Python was not found` | reinstale o Python marcando "Add python.exe to PATH" |
| `setup.ps1 não pode ser carregado` | use `powershell -ExecutionPolicy Bypass -File .\setup.ps1` |
| placa não aparece no `detect` | feche IDE/monitor serial; troque o cabo; veja o COM no Gerenciador de Dispositivos |
| `acesso negado` na porta | feche qualquer programa que use a COM (IDE, PuTTY, monitor) |
| `preflight needs --confirm` | você rodou sem terminal interativo; adicione `--confirm` |
| o run parou no backup | é esperado no R4: responda que tem o sketch original, ou use `--no-backup-original-known` |
| quer refazer | rode de novo; cada execução cria uma pasta nova, nada é sobrescrito |
| `verify` acusa hash de **todos** os arquivos | clone antigo com CRLF: clone de novo, ou rode `git rm --cached -r .` e `git reset --hard` (o `.gitattributes` força LF) |

## 8. O que é medido na placa (e o que não é)

Na placa: latência (`micros()`), acurácia no dispositivo, golden test e memória
reportada pelo firmware. Sem placa: acurácia de referência (NumPy inteiro),
tamanhos de flash/SRAM (compilador) e o próprio golden host. O relatório marca
cada número com a origem — `SIMULATED` nunca entra em tabela do artigo.

Detalhes técnicos: [`run_on_board.md`](run_on_board.md) (inglês) e
[`hardware_notes.md`](hardware_notes.md).
