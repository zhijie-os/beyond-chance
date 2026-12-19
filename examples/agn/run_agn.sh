#!/usr/bin/env bash
# AGN on Dr. GRPO, PPO or DAPO (Algorithms 1 to 3 of "Beyond Chance"), with the settings of the paper's runs.
# See examples/agn/README.md. Run from anywhere; paths may be relative to the current folder.
#
#   Dr. GRPO + AGN, PPO + AGN and DAPO + AGN: two stages in the same OUT folder:
#     MODEL=/models/Qwen3-0.6B-Base TRAIN=train.parquet VAL=val.parquet OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=base \
#       bash examples/agn/run_agn.sh                                       # the base algorithm until the detector fires
#     ... OUT=runs/drgrpo_s0 ALGO=drgrpo STAGE=agn bash examples/agn/run_agn.sh   # resumes there, AGN from the next step
#   The unchanged run:
#     ... OUT=runs/ppo_plain_s0 ALGO=ppo STAGE=plain bash examples/agn/run_agn.sh   # in a new folder: the base algorithm alone
#     In a copy of a folder whose base stage has stopped, STAGE=plain continues the base algorithm unchanged from the step
#     after the fire step (the paper's comparison: AGN and the unchanged run from the same switch step).
#   The matched cut (Algorithm 4, the paper's reference), in another copy, once the AGN run in AGN_OUT has finished:
#     ... OUT=runs/drgrpo_matched_s0 AGN_OUT=runs/drgrpo_s0 ALGO=drgrpo STAGE=matched bash examples/agn/run_agn.sh
#     the base algorithm from the step after the fire step, its learning rate at step t multiplied by sqrt(b_t), b_t the
#     ratio S^AGN / S^base that the AGN run logged at step t (examples/agn/matched_cut.py builds the schedule from its log).
#   VIP, the allocation baseline (verl/trainer/ppo/vip.py), from step 1 in a new folder, on Dr. GRPO only:
#     ... OUT=runs/drgrpo_vip_s0 ALGO=drgrpo STAGE=vip VIP_EMBED=train_embed.npz bash examples/agn/run_agn.sh
#     G answers per prompt for the first 20 updates (the warm-up, while the predictor learns), then VIP's allocation of the
#     same budget, 4 to 16 answers per prompt. The predictor's kernel width is 0.27, that of the authors' trainer (vip.py).
#     VIP_EMBED is the training prompts' embeddings (examples/agn/vip_embed.py). No detector, no second-moment correction:
#     AdamW as the base algorithm's. VIP_WARMUP (tests only) shortens the warm-up.
#   SAMPLER=two_round (the default) runs AGN as Algorithms 1 to 3 state it: after the switch every prompt gets s = 4 answers,
#   and each undecided prompt then gets G_q - 4 more from the same weights. SAMPLER=emulated draws 32 answers per prompt in one
#   round and trains on the ones the two-round sampler would draw (verl/trainer/ppo/agn.py).
#
# Variables: MODEL (a Hugging Face model folder; a folder name starting with "Llama" selects the Llama settings of
# grpo_v1_overrides.sh), TRAIN and VAL (verl parquet files), OUT (the run's folder: checkpoints, the detector's state, the
# factor file, train.log), ALGO (drgrpo, ppo or dapo), STAGE (base, agn, plain, matched or vip), AGN_OUT (STAGE=matched: the OUT
# of the AGN run that continued the same base stage), SAMPLER (two_round or emulated; default two_round), SEED (default
# 0), NGPU (GPUs on this node, default 1), STEPS (default 300), LR (default 3e-6), BATCH (prompts per update, default 64),
# TEST_FREQ (validation every this many steps, default 20; 0 turns it off), TRIGGER_FORCE (tests only: the detector fires at
# this step whatever the entropy, e.g. STEPS=5 TRIGGER_FORCE=2), TRIGGER_HALF (1, the default on this branch: the window
# test and the half-window test must hold at the same step, verl/trainer/ppo/agn.py; 0: the window test alone, the detector
# of the paper's first version; a folder keeps its detector, written in OUT/detector). OUT must not contain spaces, commas or
# braces (it is passed inside a Hydra value). PYTHON is the interpreter of the environment verl is installed in (default
# python3). EXTRA_OVERRIDES (optional): Hydra overrides, separated by spaces, placed after all of the settings below, e.g.
# memory settings for other GPUs; unset, the settings are the paper's.
# A run that stops early continues from its last save when the same line is run again.
set -euo pipefail

: "${MODEL:?set MODEL to a Hugging Face model folder}"
: "${TRAIN:?set TRAIN to the training parquet}"
: "${VAL:?set VAL to the validation parquet}"
: "${OUT:?set OUT to the run folder}"
ALGO=${ALGO:?set ALGO to drgrpo, ppo or dapo}
SEED=${SEED:-0}
NGPU=${NGPU:-1}
STEPS=${STEPS:-300}
LR=${LR:-3e-6}
BATCH=${BATCH:-64}
TEST_FREQ=${TEST_FREQ:-20}
G=8                      # answers per prompt of the base algorithm
N_AGN=32                 # answers sampled per prompt when AGN's sampler is emulated
if [ "${STAGE:-}" = vip ]; then   # VIP has its own sampler: the answers per prompt come from its predictor
  case "${SAMPLER:-vip}" in vip) SAMPLER=vip ;; *) echo "STAGE=vip has its own sampler; leave SAMPLER unset"; exit 1 ;; esac
  [ -n "${VIP_EMBED:-}" ] || { echo "STAGE=vip needs VIP_EMBED, the embeddings of the training prompts (examples/agn/vip_embed.py)"; exit 1; }
  [ -f "$VIP_EMBED" ] || { echo "ERROR: no $VIP_EMBED"; exit 1; }
  VIP_EMBED=$(realpath "$VIP_EMBED")
  VIP_WARMUP=${VIP_WARMUP:-20}
  [[ "$VIP_WARMUP" =~ ^[0-9]+$ ]] || { echo "VIP_WARMUP must be a whole number of updates"; exit 1; }
else
  SAMPLER=${SAMPLER:-two_round}
  case "$SAMPLER" in two_round|emulated) ;; *) echo "SAMPLER must be two_round or emulated"; exit 1 ;; esac
fi
TRIGGER_HALF=${TRIGGER_HALF:-1}
case "$TRIGGER_HALF" in 0|1) ;; *) echo "TRIGGER_HALF must be 0 or 1"; exit 1 ;; esac
case "$ALGO" in
  drgrpo|ppo|dapo) STAGE=${STAGE:?ALGO=$ALGO needs STAGE=base, then STAGE=agn (or STAGE=plain for the unchanged run)} ;;
  *) echo "ALGO must be drgrpo, ppo or dapo"; exit 1 ;;
esac
case "$STAGE" in base|agn|plain|matched|vip) ;; *) echo "STAGE must be base, agn, plain, matched or vip"; exit 1 ;; esac
[ "$STAGE" != vip ] || [ "$ALGO" = drgrpo ] || { echo "STAGE=vip runs on Dr. GRPO only (ALGO=drgrpo)"; exit 1; }
if [ "$STAGE" = matched ]; then
  : "${AGN_OUT:?STAGE=matched needs AGN_OUT, the folder of the AGN run that continued the same base stage}"
  [ -d "$AGN_OUT" ] || { echo "ERROR: no folder $AGN_OUT"; exit 1; }
  AGN_OUT=$(realpath "$AGN_OUT")
fi
for f in "$MODEL/config.json" "$TRAIN" "$VAL"; do [ -e "$f" ] || { echo "ERROR: no $f"; exit 1; }; done
MODEL=$(realpath "$MODEL"); TRAIN=$(realpath "$TRAIN"); VAL=$(realpath "$VAL"); OUT=$(realpath -m "$OUT")
case "$OUT" in *" "*|*,*|*"{"*|*"}"*) echo "ERROR: OUT must not contain spaces, commas or braces: $OUT"; exit 1 ;; esac
CK=$OUT/ckpt
mkdir -p "$CK" "$OUT/val"
cd "$(dirname "$(realpath "$0")")/../.."           # the repository root: the checker's path is relative to it

# the stage this folder is at. A folder holds one run: a base stage that stopped at its fire step continues with AGN
# (STAGE=agn), unchanged (STAGE=plain, written "base+plain") or as the matched cut (STAGE=matched, written "base+matched");
# every algorithm's AGN stage needs its base stage first
MARK=$OUT/stage
AFTER_BASE=0
if [ -f "$MARK" ]; then
  prev=$(cat "$MARK")
  case "$prev:$ALGO:$STAGE" in
    "$ALGO:$STAGE:$ALGO:$STAGE") ;;                                  # the same line again: continue from the last save
    "$ALGO:base:$ALGO:agn") AFTER_BASE=1 ;;                          # AGN after the base stage
    "$ALGO:base:$ALGO:plain"|"$ALGO:base+plain:$ALGO:plain") AFTER_BASE=1 ;;   # unchanged after the base stage
    "$ALGO:base:$ALGO:matched"|"$ALGO:base+matched:$ALGO:matched") AFTER_BASE=1 ;;   # the matched cut after the base stage
    *) echo "ERROR: $OUT holds a run of '$prev'; it cannot continue as '$ALGO:$STAGE'"; exit 1 ;;
  esac
elif [ "$STAGE" = matched ] || [ "$STAGE" = agn ]; then
  echo "ERROR: $OUT has no base stage; run STAGE=base first"; exit 1
fi
# the folder's sampler. A folder keeps one, except where a stage continues a base stage that has just stopped: the base stage
# is the base algorithm under both samplers, and the trainer converts the EMAs of the factor file to the next stage's units.
# A folder of an earlier release, which had only the emulated sampler, has a stage file and no sampler file.
SMARK=$OUT/sampler
PREV_SAMPLER=$(cat "$SMARK" 2>/dev/null || true)
[ -n "$PREV_SAMPLER" ] || [ ! -f "$MARK" ] || PREV_SAMPLER=emulated
if [ -n "$PREV_SAMPLER" ] && [ "$PREV_SAMPLER" != "$SAMPLER" ]; then
  if [ "$AFTER_BASE" = 1 ] && [ "$(cat "$MARK")" = "$ALGO:base" ]; then
    echo "=== $OUT: its base stage ran with the $PREV_SAMPLER sampler; this stage runs with the $SAMPLER sampler"
  else
    echo "ERROR: $OUT holds a run of the $PREV_SAMPLER sampler; it cannot continue with SAMPLER=$SAMPLER"; exit 1
  fi
fi
# the folder's detector: a run keeps it. A folder of an earlier release has a stage file and no detector file: the window
# test alone
DMARK=$OUT/detector
PREV_DETECTOR=$(cat "$DMARK" 2>/dev/null || true)
[ -n "$PREV_DETECTOR" ] || [ ! -f "$MARK" ] || PREV_DETECTOR=half=0
if [ -n "$PREV_DETECTOR" ] && [ "$PREV_DETECTOR" != "half=$TRIGGER_HALF" ]; then
  echo "ERROR: $OUT holds a run whose detector is $PREV_DETECTOR; it cannot continue with TRIGGER_HALF=$TRIGGER_HALF"; exit 1
fi
fired_step() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['fired_step'] if d['fired_step'] is not None else '')" "${1:-$CK}/ag_trigger.json" 2>/dev/null || true; }
if [ "$AFTER_BASE" = 1 ] && [ "$(cat "$MARK")" = "$ALGO:base" ]; then
  T=$(fired_step); latest=$(cat "$CK/latest_checkpointed_iteration.txt" 2>/dev/null || echo "")
  [ -n "$T" ] || { echo "ERROR: the detector of $OUT has not fired (latest save: ${latest:-none}); the base stage must stop at its fire step"; exit 1; }
  [ "$latest" = "$T" ] || { echo "ERROR: the base stage fired at step $T but its latest save is step ${latest:-none}; run STAGE=base again to finish it"; exit 1; }
  set -- $(cat "$CK/lr_mult.txt" 2>/dev/null)
  [ "${1:-}" = "$T" ] && [ "${5:-}" = ema ] || { echo "ERROR: $CK/lr_mult.txt does not hold the EMAs of step $T"; exit 1; }
  case "$STAGE" in agn) WHAT=AGN ;; plain) WHAT="the base algorithm, unchanged," ;; *) WHAT="the matched cut" ;; esac
  echo "=== $OUT: the base stage stopped at its fire step $T; $WHAT runs from step $((T + 1)) to $STEPS"
fi
if [ "$STAGE" = matched ]; then
  # the matched cut's schedule, sqrt(b_t) for t = T + 1 to STEPS, from the log of the AGN run that continued this base stage.
  # Both logs hold the base stage's line of step T, which records the run's own timings: equal lines, the same base stage
  T=$(fired_step); TA=$(fired_step "$AGN_OUT/ckpt")
  [ "$(cat "$AGN_OUT/stage" 2>/dev/null)" = "$ALGO:agn" ] || { echo "ERROR: $AGN_OUT holds no AGN run of $ALGO (its stage file)"; exit 1; }
  [ -n "$T" ] && [ "$TA" = "$T" ] || { echo "ERROR: the base stage of $OUT fired at step ${T:-none}, the AGN run in $AGN_OUT at step ${TA:-none}"; exit 1; }
  line_T() { grep -E "(^| )step:$T " "$1/train.log" 2>/dev/null | tail -1 || true; }
  [ -n "$(line_T "$OUT")" ] && [ "$(line_T "$OUT")" = "$(line_T "$AGN_OUT")" ] || {
    echo "ERROR: the logs of $OUT and $AGN_OUT differ at the fire step $T: AGN_OUT must be the AGN run that continued this folder's base stage"; exit 1; }
  python3 examples/agn/matched_cut.py build --agn-log "$AGN_OUT/train.log" --first $((T + 1)) --last "$STEPS" \
    --out "$CK/lr_schedule.txt" || { echo "ERROR: no schedule for the matched cut (has the AGN run in $AGN_OUT reached step $STEPS?)"; exit 1; }
fi
if [ "$AFTER_BASE" = 1 ] && [ "$STAGE" != agn ]; then echo "$ALGO:base+$STAGE" > "$MARK"; else echo "$ALGO:$STAGE" > "$MARK"; fi
echo "$SAMPLER" > "$SMARK"
echo "half=$TRIGGER_HALF" > "$DMARK"

TRIG="entropy:frac=0.05,window=20,ema=0.1,warm=3${TRIGGER_FORCE:+,force=$TRIGGER_FORCE},half=$TRIGGER_HALF"
SPEC="screen=4,budget=$((BATCH * G)),ref_g=$G"
unset GRPO_ADAPTIVE_G GRPO_AG_TRIGGER GRPO_AG_TRIGGER_FILE GRPO_AG_TRIGGER_STOP GRPO_AG_LR_MULT_FILE GRPO_AG_LR_MULT_FEED \
      GRPO_AG_LR_MULT_BETA2 GRPO_MATCHED_CUT_SCHEDULE GRPO_VIP GRPO_VIP_EMBED GRPO_VIP_STATE_DIR
case "$ALGO" in dapo) AGN_SPEC="$SPEC,std=1,ref_ds=1" ;; *) AGN_SPEC=$SPEC ;; esac
if [ "$SAMPLER" = two_round ]; then
  AGN_SPEC="$AGN_SPEC,two_round=1"; N_STAGE=$G; FEED="1,two_round=1"   # the algorithms' units; rollout.n stays G
  SECOND_MOMENT=",second_moment:True"                                 # the algorithms' step: AdamW with v_t E^base / E^AGN
else
  N_STAGE=$N_AGN; FEED=$((N_AGN / G)); SECOND_MOMENT=""
fi
N=$G
OPT=()
if [ "$STAGE" != vip ] && { [ "$STAGE" != plain ] || [ "$AFTER_BASE" = 1 ]; }; then
  export GRPO_AG_TRIGGER=$TRIG GRPO_AG_TRIGGER_FILE=$CK/ag_trigger.json GRPO_AG_LR_MULT_FILE=$CK/lr_mult.txt
  [ "$STAGE" = agn ] || SECOND_MOMENT=""
  OPT=(actor_rollout_ref.actor.optim.optimizer_impl=verl.trainer.ppo.refnorm_adamw actor_rollout_ref.actor.optim.optimizer=LrMultAdamW
       "actor_rollout_ref.actor.optim.override_optimizer_config={lr_mult_file:$CK/lr_mult.txt$SECOND_MOMENT}")
  case "$STAGE:$ALGO" in
    base:*)      export GRPO_AG_TRIGGER_STOP=1 GRPO_AG_LR_MULT_FEED=$FEED ;;   # the base algorithm, its own G answers
    agn:*)       N=$N_STAGE
                 export GRPO_ADAPTIVE_G=$AGN_SPEC ;;
    plain:*)     export GRPO_AG_LR_MULT_FEED=$FEED ;;   # after the base stage: factor 1, the EMAs kept going
    # the matched cut: as plain, with the schedule's factor in place of 1 from the step after the fire step
    matched:*)   export GRPO_AG_LR_MULT_FEED=$FEED GRPO_MATCHED_CUT_SCHEDULE=$CK/lr_schedule.txt ;;
  esac
fi
if [ "$STAGE" = vip ]; then   # VIP from step 1: its options, the embeddings, and the predictor's state in the folder
  export GRPO_VIP="budget=$((BATCH * G)),ref_g=$G,lower=4,upper=16,warmup=$VIP_WARMUP,bandwidth=0.27" \
         GRPO_VIP_EMBED=$VIP_EMBED GRPO_VIP_STATE_DIR=$CK/vip
fi
export VLLM_USE_FLASHINFER_SAMPLER=0
export TQ_DATA_UPDATE_RESPONSE_TIMEOUT=${TQ_DATA_UPDATE_RESPONSE_TIMEOUT:-600} TQ_STORAGE_HANDSHAKE_TIMEOUT=${TQ_STORAGE_HANDSHAKE_TIMEOUT:-300}

KL_COEF=0
source examples/agn/grpo_v1_overrides.sh
EXTRA=(actor_rollout_ref.rollout.n=$N ${OPT[@]+"${OPT[@]}"})
case "$ALGO" in
  ppo)
    EXTRA+=(algorithm.adv_estimator=gae algorithm.gamma=1.0 algorithm.lam=1.0
            critic.model.path=$MODEL critic.optim.lr=1e-5 critic.ppo_micro_batch_size_per_gpu=8
            critic.model.enable_gradient_checkpointing=True trainer.critic_warmup=0 trainer.max_critic_ckpt_to_keep=1
            actor_rollout_ref.rollout.gpu_memory_utilization=0.4) ;;
  dapo)
    # dynamic sampling in the base algorithm; after the switch AGN's reallocation replaces it
    EXTRA+=(algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=True
            algorithm.filter_groups.enable=$([ "$STAGE" = agn ] && echo False || echo True) algorithm.filter_groups.metric=reward
            algorithm.filter_groups.max_num_gen_batches=10 data.gen_batch_size=1
            actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 actor_rollout_ref.actor.clip_ratio_c=10.0
            actor_rollout_ref.actor.loss_agg_mode=token-mean
            actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0
            reward.reward_manager.name=dapo
            +reward.reward_kwargs.overlong_buffer_cfg.enable=True +reward.reward_kwargs.overlong_buffer_cfg.len=512
            +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0 +reward.reward_kwargs.overlong_buffer_cfg.log=False
            +reward.reward_kwargs.max_resp_len=$MAX_RESPONSE_LEN) ;;
esac

VAL_BEFORE=True
[ -f "$CK/latest_checkpointed_iteration.txt" ] && VAL_BEFORE=False
RUN=$(basename "$OUT")
if [ "$STAGE" = agn ] && [ "$SAMPLER" = two_round ]; then
  ANSWERS="4 answers per prompt, then G_q - 4 more per undecided prompt (the two-round sampler)"
elif [ "$STAGE" = vip ]; then
  ANSWERS="$N answers per prompt for $VIP_WARMUP updates, then VIP's allocation of $((BATCH * G)) answers (4 to 16 per prompt)"
else
  ANSWERS="$N answers per prompt"
fi
echo "=== $RUN: $ALGO, stage $STAGE, $ANSWERS, sampler $SAMPLER, seed $SEED, lr $LR, $BATCH prompts per update, $STEPS steps"
env | grep -E '^GRPO_' | sort | sed 's/^/    /' || true
read -r -a USER_OVERRIDES <<< "${EXTRA_OVERRIDES:-}"
[ ${#USER_OVERRIDES[@]} -eq 0 ] || echo "    EXTRA_OVERRIDES: ${USER_OVERRIDES[*]}"
"${PYTHON:-python3}" -m verl.trainer.main_ppo \
    data.train_files="$TRAIN" \
    data.val_files="$VAL" \
    data.train_batch_size=$BATCH \
    data.max_prompt_length=1024 \
    data.seed=$SEED \
    data.validation_shuffle=False \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.data_loader_seed=$SEED \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.seed=$SEED \
    actor_rollout_ref.rollout.val_kwargs.n=32 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    trainer.n_gpus_per_node=$NGPU \
    trainer.nnodes=1 \
    trainer.total_epochs=100 \
    trainer.total_training_steps=$STEPS \
    trainer.val_before_train=$VAL_BEFORE \
    trainer.test_freq=$TEST_FREQ \
    trainer.save_freq=20 \
    trainer.max_actor_ckpt_to_keep=2 \
    "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]" \
    trainer.resume_mode=auto \
    trainer.default_local_dir="$CK" \
    trainer.validation_data_dir="$OUT/val" \
    trainer.logger='["console"]' \
    trainer.project_name=agn \
    trainer.experiment_name="$RUN" \
    "${GRPO_V1_OVERRIDES[@]}" \
    "${EXTRA[@]}" \
    ${USER_OVERRIDES[@]+"${USER_OVERRIDES[@]}"} \
  2>&1 | tee -a "$OUT/train.log"

latest=$(cat "$CK/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
case "$STAGE" in
  base) T=$(fired_step)
        if [ -n "$T" ] && [ "$latest" = "$T" ]; then
          echo "=== base stage done: the detector fired at step $T; next: the same line with STAGE=agn (AGN from step $((T + 1)))"
        elif [ "$latest" -ge "$STEPS" ]; then
          echo "=== base stage reached step $STEPS without the detector firing: there is no AGN stage for this run"
        else
          echo "ERROR: the base stage stopped at step $latest; run the same line again to continue"; exit 1
        fi ;;
  *) [ "$latest" -ge "$STEPS" ] || { echo "ERROR: $RUN stopped at step $latest of $STEPS; run the same line again to continue"; exit 1; } ;;
esac
if [ "$STAGE" = matched ]; then
  # the factor the trainer applied at every step of the schedule (continual/trigger_lr_mult) against the schedule
  python3 examples/agn/matched_cut.py check --schedule "$CK/lr_schedule.txt" --log "$OUT/train.log" || exit 1
fi
