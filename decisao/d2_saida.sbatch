#!/usr/bin/env bash
#SBATCH --job-name=lumi-d2
#SBATCH --partition=h100n3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# D2. Submeter de /raid/$USER/lumi-decision.
set -euo pipefail
cd "/raid/$USER/lumi-decision"
source slurm/config.sh
export HF_HUB_OFFLINE=1
OUT="$HOME/neuroips/lumi/decisao/resultados/d2"; mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.used --format=csv
lumi_exec python "$HOME/neuroips/lumi/decisao/lumi_extra.py" saida --out "$OUT" "$@"
