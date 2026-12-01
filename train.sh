#!/usr/bin/env bash
# Training commands in one place. Every step keeps past results (old outputs go to archive/).
#
#   bash train.sh check                     # GPU, packages and the files each step needs
#   bash train.sh data                      # stages 1-8: download ... counts (CPU machine)
#   bash train.sh a                         # Regime A pretraining from scratch (days on an A100)
#   bash train.sh b                         # Regime B fine-tune from ckpt/symmcd_A.pt
#   bash train.sh enrich                    # continue Regime A on stable crystals -> ckpt/symmcd_A_enriched.pt
#   bash train.sh b-enriched                # Regime B from the enriched Regime A
#   bash train.sh tune                      # guidance x temperature on validation requests
#   bash train.sh eval-small                # quick evaluation (5 requests/ion, 500 samples)
#   bash train.sh eval                      # full evaluation (defaults: 50 requests/ion, 1,000 samples)
#   bash train.sh generate Li 3.6 150       # top-5 CIFs for one request
#   bash train.sh all                       # a -> b -> eval-small
#
# Settings (environment variables):
#   GPU=80|40|12        memory preset (default 80 = the config defaults)
#   CKPT=path           checkpoint for tune / eval / generate (default ckpt/symmcd_B.pt)
#   EXTRA="k=v ..."     extra overrides for every command, e.g. EXTRA="train.b.ion_weights.Li=2.0"
#   SMOKE=1             run on the tiny in-repo fixtures (CPU, seconds) to test the wiring
#
# Notes
# * Interrupted training resumes: rerun the same command (state in ckpt/<name>.resume.pt).
# * Regime B / enrichment rebuild the model from the Regime A checkpoint, so its size (8 x 1024)
#   can't change there; only batch size and steps differ between presets.
# * Overrides must come BEFORE --only (it takes several stage names).
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate
elif [[ -f .venv/Scripts/activate ]]; then source .venv/Scripts/activate; fi

CMD="${1:-help}"; shift || true
GPU="${GPU:-80}"; EXTRA="${EXTRA:-}"; CKPT="${CKPT:-}"
mkdir -p reports
LOG="reports/train_sh.log"
exec > >(tee -a "$LOG") 2>&1

if [[ "${SMOKE:-0}" == "1" ]]; then
  PF="--smoke"; GPU="smoke"
else
  PF=""
fi

# memory presets (batch sizes; Regime A from scratch also uses activation checkpointing below 80 GB)
case "$GPU" in
  80)    A_SET="";                                              B_SET="";
         E_SET="" ;;
  40)    A_SET="train.a.batch_size=32 model.grad_checkpoint=true"; B_SET="train.b.batch_size=16";
         E_SET="train.enrich.batch_size=16 train.enrich.max_steps=80000" ;;
  12)    A_SET="train.a.batch_size=8 model.grad_checkpoint=true";  B_SET="train.b.batch_size=16 train.b.max_steps=40000";
         E_SET="train.enrich.batch_size=16 train.enrich.max_steps=80000" ;;
  smoke) A_SET=""; B_SET=""; E_SET="" ;;
  *) echo "GPU must be 80, 40 or 12"; exit 1 ;;
esac
# Regime B: stop when validation stops improving (it overfits the ~19k cathode rows quickly)
B_LOOP="train.loop.early_stop_patience=5"
CKPT_SET=""; [[ -n "$CKPT" ]] && CKPT_SET="infer.ckpt=$CKPT"

say() { echo; echo "=== [$(date '+%F %T')] $* ==="; }
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "missing: $f  (run the earlier step first)"; exit 1; }; done; }
root() { if [[ -n "$PF" ]]; then echo "runs/smoke"; else echo "."; fi; }

# shellcheck disable=SC2086
case "$CMD" in
  check)
    say "environment"
    python - <<'EOF'
import importlib, torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU",
      "|", f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB" if torch.cuda.is_available() else "")
for m in ["pymatgen", "spglib", "ase", "smact", "mace", "orb_models", "fairchem"]:
    try:
        importlib.import_module(m); print(f"  {m:12s} ok")
    except Exception as e:
        print(f"  {m:12s} missing ({type(e).__name__})")
EOF
    R="$(root)"
    for f in "$R/data/processed/master.parquet" "$R/data/processed/symm_features.pkl" "$R/ckpt/symmcd_A.pt" \
             "$R/ckpt/symmcd_A_enriched.pt" "$R/ckpt/symmcd_B.pt" "$R/ckpt/symmcd_B_best.pt" "$R/reports/energy_check.json"; do
      if [[ -e "$f" ]]; then echo "  [x] $f"; else echo "  [ ] $f"; fi
    done
    python run_pipeline.py $PF $EXTRA --dry-run | grep -E "^ ?[0-9]+\. " ;;
  data)
    say "data preparation (stages 1-8)"
    python run_pipeline.py $PF data.num_workers="$(nproc 2>/dev/null || echo 8)" $EXTRA --from download --to counts ;;
  a)
    say "Regime A pretraining (GPU preset $GPU)"
    need "$(root)/data/processed/master.parquet"
    python run_pipeline.py $PF $A_SET $EXTRA --only train_a ;;
  b)
    say "Regime B fine-tune from ckpt/symmcd_A.pt (GPU preset $GPU)"
    need "$(root)/ckpt/symmcd_A.pt" "$(root)/data/processed/symm_features.pkl"
    python run_pipeline.py $PF $B_SET $B_LOOP $EXTRA --only train_b --force train_b ;;
  enrich)
    say "enrich Regime A -> ckpt/symmcd_A_enriched.pt (GPU preset $GPU)"
    need "$(root)/ckpt/symmcd_A.pt" "$(root)/data/processed/symm_features.pkl"
    python enrich_regime_a.py $PF $E_SET $EXTRA ;;
  b-enriched)
    say "Regime B fine-tune from ckpt/symmcd_A_enriched.pt (GPU preset $GPU)"
    need "$(root)/ckpt/symmcd_A_enriched.pt" "$(root)/data/processed/symm_features.pkl"
    python run_pipeline.py $PF train.b.init_ckpt=ckpt/symmcd_A_enriched.pt $B_SET $B_LOOP $EXTRA \
      --only train_b --force train_b ;;
  tune)
    say "tune guidance and temperature on validation requests"
    need "$(root)/ckpt/symmcd_B.pt"
    python tune_inference.py $PF $CKPT_SET $EXTRA ;;
  eval-small)
    say "quick evaluation"
    need "$(root)/ckpt/symmcd_A.pt" "$(root)/ckpt/symmcd_B.pt"
    python run_pipeline.py $PF eval.max_requests_per_ion=5 eval.n_samples_per_request=500 $CKPT_SET $EXTRA \
      --only evaluate --force evaluate ;;
  eval)
    say "full evaluation"
    need "$(root)/ckpt/symmcd_A.pt" "$(root)/ckpt/symmcd_B.pt"
    python run_pipeline.py $PF $CKPT_SET $EXTRA --only evaluate --force evaluate ;;
  generate)
    ION="${1:-Li}"; V="${2:-3.6}"; Q="${3:-150}"
    say "generate ion=$ION voltage=$V capacity=$Q"
    G_CKPT=""; [[ -n "$CKPT" ]] && G_CKPT="--ckpt $CKPT"
    python generate.py --ion "$ION" --voltage "$V" --capacity "$Q" $G_CKPT $PF $EXTRA ;;
  all)
    bash "$0" a && bash "$0" b && bash "$0" eval-small ;;
  help|*)
    sed -n '2,26p' "$0" ;;
esac
say "done: $CMD (log: $LOG)"
