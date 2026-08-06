#!/bin/bash
#SBATCH -p astro
#SBATCH --gres=gpu:nvidia_l40:4
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=t.ranasinghe@lancaster.ac.uk
#SBATCH --job-name=apex_prop
#SBATCH -o apex_prop_%j.log

source /etc/profile
module add anaconda3/2023.09
module add cuda/12.0

source activate /storage/hpc/37/ranasint/conda_envs/llm_exp
export HF_HOME=/scratch/hpc/37/ranasint/hf_cache

# Gated repos (Llama, Mistral) need a token WITH access granted on the Hub.
# Deterministic engines and the ungated models run fine without it; only the
# gated models fail at load if this is empty/unauthorised.
export HF_TOKEN=

# ---------------------------------------------------------------------------
# Paths — EDIT THESE
# ---------------------------------------------------------------------------
SCRIPT= apex_prop.py
DATADIR=/storage/hpc/37/ranasint/apex          # holds the three CSVs
OUTDIR=/storage/hpc/37/ranasint/apex/results
mkdir -p "$OUTDIR"

DATA="--data apex_vw_src_mt_pe.csv \
      --termbase apex_vw_termbase.csv \
      --acronyms apex_vw_acronyms.csv"

# Real 21-term / 29-acronym INDICATIVE starting TB (the one that existed BEFORE
# PE), so the rule / TB engines don't leak the consolidated 215-term answers.
# Leave empty to fall back to the stand-in (the script will warn).
# INDICATIVE="--indicative_tb ${DATADIR}/indicative_starting_tb.csv"
INDICATIVE=""

NGPU=4

# Deterministic + llm_rules(det) are cheap -> full prefix curve.
# rag_llm / hybrid / llm_rules(llm) call the model per segment -> single prefix.
PREFIX_ALL="0.25 0.5 0.75"
PREFIX_LLM="0.5"

# ---------------------------------------------------------------------------
# Model set — each fits on ONE 48 GB L40 in bf16, so one model per GPU.
# Three families at 7-14B plus a small fast baseline. All >=32k context, which
# matters for the rule-induction prompt (up to 120 source/MT/PE triples).
# ---------------------------------------------------------------------------
MODELS=(
  "Qwen/Qwen2.5-7B-Instruct"
  "Qwen/Qwen2.5-14B-Instruct"
  "meta-llama/Llama-3.1-8B-Instruct"
  "mistralai/Mistral-7B-Instruct-v0.3"
  "mistralai/Mistral-Nemo-Instruct-2407"
  "microsoft/Phi-3.5-mini-instruct"
)

echo "GPUs visible to the job:"; nvidia-smi -L

# ===========================================================================
# STEP 1 — deterministic engines (no LLM). Run first on one GPU so a baseline
# table exists within minutes, even if a later model errors.
# ===========================================================================
echo "==================================================================="
echo " Deterministic engines | full prefix sweep"
echo "==================================================================="
CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" $DATA $INDICATIVE \
  --engines raw_mt human_pe fuzzy_tm indicative_tb edit_memory \
  --prefixes $PREFIX_ALL \
  --out "${OUTDIR}/res_deterministic.json"

for T in 0.70 0.80 0.90; do
  CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" $DATA $INDICATIVE --engines fuzzy_tm \
    --fuzzy_threshold $T --prefixes $PREFIX_ALL \
    --tag "tm${T}" --out "${OUTDIR}/res_fuzzytm_${T}.json"
done

# ===========================================================================
# STEP 2 — LLM engines. One model per GPU, NGPU models in parallel per wave.
# Each model runs its four LLM configurations sequentially on its own GPU.
# CUDA_VISIBLE_DEVICES is set inside the backgrounded subshell, so it is local
# to that model and does not leak between parallel jobs.
# ===========================================================================
run_model() {
  local gpu="$1" model="$2"
  local tag="${model##*/}"
  export CUDA_VISIBLE_DEVICES="$gpu"
  echo ">>> [gpu ${gpu}] ${tag} starting ($(date +%H:%M))"

  # (a) LLM induces explicit rules from the prefix -> deterministic apply.
  #     Cheap (one induction call per doc), so full prefix sweep.
  python "$SCRIPT" $DATA $INDICATIVE --llm_backend hf --llm_model "$model" \
    --engines llm_rules --apply_mode det --prefixes $PREFIX_ALL \
    --tag "${tag}_rules_det" --out "${OUTDIR}/res_${tag}_rules_det.json" \
    || echo "!! [gpu ${gpu}] ${tag} llm_rules(det) failed"

  # (b) same rules, applied by the LLM (morphology-robust). Single prefix.
  python "$SCRIPT" $DATA $INDICATIVE --llm_backend hf --llm_model "$model" \
    --engines llm_rules --apply_mode llm --prefixes $PREFIX_LLM \
    --tag "${tag}_rules_llm" --out "${OUTDIR}/res_${tag}_rules_llm.json" \
    || echo "!! [gpu ${gpu}] ${tag} llm_rules(llm) failed"

  # (c) retrieval-augmented in-context propagation (implicit exemplars).
  python "$SCRIPT" $DATA $INDICATIVE --llm_backend hf --llm_model "$model" \
    --engines rag_llm --prefixes $PREFIX_LLM \
    --tag "${tag}_rag" --out "${OUTDIR}/res_${tag}_rag.json" \
    || echo "!! [gpu ${gpu}] ${tag} rag_llm failed"

  # (d) hybrid: edit_memory proposes, LLM validates/refines.
  python "$SCRIPT" $DATA $INDICATIVE --llm_backend hf --llm_model "$model" \
    --engines hybrid --prefixes $PREFIX_LLM \
    --tag "${tag}_hybrid" --out "${OUTDIR}/res_${tag}_hybrid.json" \
    || echo "!! [gpu ${gpu}] ${tag} hybrid failed"

  echo ">>> [gpu ${gpu}] ${tag} done ($(date +%H:%M))"
}

i=0
for MODEL in "${MODELS[@]}"; do
  gpu=$(( i % NGPU ))
  run_model "$gpu" "$MODEL" &          # background: runs on its own GPU
  i=$(( i + 1 ))
  if (( i % NGPU == 0 )); then
    wait                               # let the wave finish before the next one
  fi
done
wait                                   # final (partial) wave

echo "All APEX-VW propagation runs finished. Results in ${OUTDIR}"