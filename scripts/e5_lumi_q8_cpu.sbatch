#!/bin/bash
#SBATCH -J lumi-q8cpu
#SBATCH -p h100n3
#SBATCH --cpus-per-task=96
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /home/user_beatrizalmeida/neuroips/lumi/logs/e5_lumi_q8_cpu_%j.log
# Lumi-4B Q8_0 (GGUF) em CPU, mesmo llama-server e flags do Qwen3-4B Q8_0 (comparacao justa para o post).
# Provas (ENEM, BLUEX, OAB); MMMLU-PT cortado por tempo. Idempotente (eval_mc pula tags prontas).
set -uo pipefail
cd /home/user_beatrizalmeida/neuroips/lumi
source env.sh
export CUDA_VISIBLE_DEVICES=""
PORT=$((18500 + SLURM_JOB_ID % 400))
/raid/$USER/lumi_tools/llama.cpp/build/bin/llama-server -m /raid/$USER/lumi_tools/gguf/lumi4b-q8_0.gguf \
  --jinja -ngl 0 -t 96 -np 16 -c 65536 --port $PORT --host 127.0.0.1 > logs/e5_lumi_server_$SLURM_JOB_ID.log 2>&1 &
SRV=$!
trap "kill $SRV" EXIT
for i in $(seq 1 120); do curl -s 127.0.0.1:$PORT/health | grep -q ok && break; sleep 2; done
curl -s 127.0.0.1:$PORT/health | grep -q ok || { echo "servidor nao subiu"; exit 1; }
python3 scripts/eval_mc.py --model lumi4b-q8_0 --tag lumi4b__gguf-q8_0-cpu-provas --tasks enem,bluex,oab \
  --api http://127.0.0.1:$PORT --workers 16
