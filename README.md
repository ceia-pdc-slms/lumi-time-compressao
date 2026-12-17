# Lumi-4B: compressão, qualidade por idioma e velocidade de serviço

Avaliação independente do [CEIA Lumi-4B](https://huggingface.co/ceia-research/lumi-4b) comprimido de 3 a 16 bits.
O Lumi é um NemotronH híbrido (Mamba2 + atenção) que passou por CPT, KD e SFT em PT-BR a partir do
Nemotron-3-Nano-4B. O Nemotron base entra como controle em todos os experimentos.

Relatório completo: [`relatorios/resultados_lumi4B_comprimido.pdf`](relatorios/resultados_lumi4B_comprimido.pdf).

## Principais resultados

| | Resultado |
|---|---|
| **Calibração em 3 bits** | No Lumi com GPTQ W3, calibrar em PT em vez de EN dá **+4,4 pp** de acurácia em PT (média de 4 sementes, de 1,5 a 9,1). Em 4 bits a diferença some. No Nemotron base é só 0,4 pp: o efeito vem do treino em português. |
| **Velocidade (H100, vLLM)** | BF16: 289 tok/s com 1 usuário, 8,3 mil tok/s sob carga. FP8: 381 e **9,0 mil**. W4A16: **435** com 1 usuário (1,51× o BF16), mas satura em 6,7 mil e só cumpre o SLO B até 64 usuários. |
| **Tamanho dos pesos** | BF16 7,1 GB · FP8 4,0 GB · W4A16 2,5 GB. |
| **Onde está o ganho em PT (E4)** | Lumi supera o Nemotron em +3,0 pp no pool PT. Somar ao Nemotron a diferença de pesos truncada no posto 256 recupera só +0,4 pp (IC inclui zero): o ganho não cabe num adaptador de posto baixo. |
| **llama.cpp** | O conversor oficial não converte o Lumi; [`patches/`](patches/) tem a correção (sobre o commit `9fba51d`). |

## Arquitetura (o que importa para comprimir)

42 camadas: 21 Mamba2, 17 MLP ReLU² e só 4 de atenção GQA (8 cabeças KV). 3,15 B dos 3,97 B parâmetros
estão nas 92 `Linear` das camadas. Por isso o KV cache é pequeno (16 KiB/token em BF16, contra 144 KiB/token
do Qwen3-4B) e o estado do Mamba é fixo por sequência (~41 MB): a memória por usuário quase não cresce com o
contexto.

## Experimentos

| | Pergunta | Script |
|---|---|---|
| E1 | A quantização apaga primeiro o português aprendido no CPT? | [`scripts/e1.sbatch`](scripts/e1.sbatch) |
| E2 | Qualidade e velocidade em formatos reais (vLLM e GGUF) | [`scripts/e2.sbatch`](scripts/e2.sbatch), [`scripts/e2_gguf.sh`](scripts/e2_gguf.sh) |
| E3 | Precisão mista: atenção em BF16 e o resto quantizado; variância entre sementes | [`scripts/e3*.sbatch`](scripts/) |
| E4 | Onde o treino em PT mudou os pesos e se cabe num adaptador de posto baixo | [`scripts/e4.sbatch`](scripts/e4.sbatch) |
| E5 | Lumi Q8_0 em CPU, nas mesmas condições do Qwen3-4B Q8_0 | [`scripts/e5_lumi_q8_cpu.sbatch`](scripts/e5_lumi_q8_cpu.sbatch) |
| D1–D4, T, R, P | Sinais de abstenção e custo de decisão do Lumi congelado | [`decisao/`](decisao/README.md) |

## Pré-registro (15/11/2026)

Escrito antes de qualquer resultado com pesos comprimidos (só o BF16 do Lumi tinha sido avaliado). O texto
abaixo é o registrado; os resultados estão no relatório.

### E1

Lumi e Nemotron base, cada um em BF16 e em 9 compressões simuladas (pesos desquantizados em BF16, mesmo
pipeline do GLOD): RTN W4/W3 g128; GPTQ W4/W3 g128 com calibração em inglês (C4) ou português
(FineWeb-2 por_Latn); e RTN W3 aplicado só aos blocos Mamba, só às MLP ou só à atenção.

Medidas:
* acurácia de múltipla escolha, thinking desligado, letra de maior probabilidade no 1º token:
  MMLU (EN) e MMMLU (PT), os mesmos 14 042 itens nos dois idiomas; ENEM, BLUEX e OAB;
* TV, KL e taxa de troca do argmax por token contra o pai BF16 (estilo GLOD), em texto web PT/EN e nos
  prompts do MMLU PT/EN.

Hipóteses (bootstrap pareado por item, 10 000 reamostragens, IC 95%):
* **H1 (fragilidade do CPT).** O ganho do Lumi sobre o Nemotron em PT (MMMLU + provas) encolhe com a
  quantização mais do que o ganho em EN. Critério: em W3 (RTN e GPTQ), a queda do ganho em PT é maior que
  a do ganho em EN, com IC que exclui zero em pelo menos 2 das 3 configurações W3.
* **H2 (idioma, dentro do Lumi).** Nos itens pareados do MMLU, o Lumi perde mais acurácia em PT do que em
  EN ao ser quantizado. Critério: diferença das quedas (PT − EN) > 0 com IC que exclui zero em W3.
* **H3 (calibração).** GPTQ calibrado em PT reduz a perda em PT em relação ao calibrado em EN, no Lumi.
  Critério: queda em PT com cal-pt < com cal-en em W3, IC que exclui zero.
* **H4 (GLOD).** A TV por token em PT ordena as perdas de acurácia em PT entre as configurações
  (Spearman ≥ 0,7 por modelo).
* Exploratório, sem direção pré-registrada: qual tipo de bloco (Mamba, MLP, atenção) concentra a
  sensibilidade, normalizado por número de parâmetros.

### E2

O mesmo modelo com kernels reais:
* vLLM: BF16, FP8 W8A8 dinâmico, FP8 + KV FP8, W4A16 GPTQ (llm-compressor, Marlin) calibrado em PT e em EN;
* llama.cpp: GGUF BF16, Q8_0, Q4_K_M sem imatrix, com imatrix EN e com imatrix PT.

Qualidade: mesma avaliação do E1, mais KLD do llama.cpp contra o BF16 em texto PT e EN. Velocidade: protocolo
da sparkbench (512 → 256 tokens, `ignore_eos`, carga fechada de 1 a 128 usuários): tok/s com 1 usuário, vazão
máxima, TTFT P99 c=16, TPOT P50 c=64, capacidade no SLO B, tok/J e fração do teto de banda.

Expectativa (não é hipótese testada): o W4A16 deve ser o melhor formato com 1 usuário (lê ~3,5× menos bytes)
e o FP8 o melhor sob carga na H100; a imatrix em PT deve reduzir a KLD em PT do Q4_K_M.

## Como rodar

Os scripts rodam no cluster com Slurm (partição `h100n3`) e esperam esta pasta em `~/neuroips/lumi`:
[`env.sh`](env.sh) herda o `env.sh` do neuroips e guarda pesos e dados em `/raid/$USER`.

```bash
source env.sh
python scripts/get_data.py          # dados de avaliação e texto web PT/EN
sbatch scripts/e1.sbatch            # cada pipeline é idempotente: pula o que já existe
sbatch scripts/e2.sbatch
python scripts/analyze.py           # tabelas e testes do E1 -> results/e1/
python scripts/analyze_e2.py        # tabelas do E2 -> results/e2/
```

O W4A16 real ([`scripts/make_w4a16.py`](scripts/make_w4a16.py)) usa um venv próprio do llm-compressor em
`/raid/$USER/lumi_tools`. Os experimentos de [`decisao/`](decisao/README.md) rodam a partir do clone do
`lumi-decision` do grupo, que não faz parte deste repositório.

## Estrutura

```
env.sh               ambiente (caminhos de pesos, dados e resultados)
scripts/             quantização, avaliação, bancada de serviço, análise e relatório (E1 a E5)
decisao/             protocolos, código e resultados dos experimentos de abstenção (D1–D4, T, R, P)
results/e1           acurácia e TV por configuração (parquet), testes e resumo
results/e2           bancada vLLM e GGUF: json por nível de carga, logs do servidor, tabelas
results/e4           mudança de pesos por camada e testes do adaptador
patches/             correção do conversor do llama.cpp para o Lumi
relatorios/          relatório em PDF
explore_vllm.ipynb   exploração de probabilidades por opção via API (precisa de OPENAI_API_KEY no ambiente)
```

Protocolo de velocidade e de relatório: bancada sparkbench das RTX 3090 e 3060 (Rafael Alencar Delfino).
