#!/bin/bash
#SBATCH -J lumi-e2c
#SBATCH -p h100n3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -o /home/%u/neuroips/lumi/logs/e2c_%j.log
# E2c: velocidade da Nemotron com top_p 1, a mesma amostragem do Lumi.
set -uo pipefail
cd $HOME/neuroips/lumi
source env.sh
bash scripts/bench_serve.sh nemo-bf16 $NEMO --generation-config vllm
