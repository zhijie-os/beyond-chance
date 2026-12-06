#!/usr/bin/env bash
# Dr. GRPO's settings and the answer checker, the same for every run of the paper.
# Source this file and append "${GRPO_V1_OVERRIDES[@]}" to the python -m verl.trainer.main_ppo command (run_agn.sh does).
# PPO and DAPO change some of these settings with overrides placed after them (run_agn.sh).
#
# 1. Dr. GRPO's length fix: the token losses of an answer are summed and divided by a constant (the maximum answer
#    length), not by the answer's own length.
#    verl: loss_agg_mode=seq-mean-token-sum-norm with loss_scale_factor = the maximum answer length.
# 2. Dr. GRPO's difficulty fix: the advantage is not divided by the standard deviation of the group's rewards.
#    verl: algorithm.norm_adv_by_std_in_grpo=False
# 3. Groups whose rewards are all equal stay in the batch with zero advantage (no dynamic sampling).
#    verl: algorithm.filter_groups.enable=False
# 4. The answer checker, examples/agn/score.py: \boxed{} first, then '####', then 'the answer is', then the last number;
#    math_verify for MATH answers. The reward is 1 for a right final answer and 0 otherwise.
# 5. The prompt is the raw text stored in the data file, with no chat template. Llama models get their BOS token in front
#    (verl tokenizes the rendered template without special tokens; Qwen's base models have no BOS token).
# 6. The KL term to the reference model, low_var_kl, at coefficient KL_COEF. The paper's runs use 0.
# 7. Stop strings. For Llama models the training answers stop at "\nQuestion:" or "\n\n\n" (VERL_ROLLOUT_STOP_V1, read by
#    verl/trainer/ppo/v1/agent_loop_tq.py). Qwen models generate to their EOS token or the length limit.
#
# Change MAX_RESPONSE_LEN together with data.max_response_length; they must match.

MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-2048}
case "$(basename "${MODEL:-}")" in
  Llama*) RAW_TEMPLATE='{{ bos_token }}{{ messages[0].content }}'
          export VERL_ROLLOUT_STOP_V1='["\nQuestion:", "\n\n\n"]' ;;
  *)      RAW_TEMPLATE='{{ messages[0].content }}'
          unset VERL_ROLLOUT_STOP_V1 ;;
esac

GRPO_V1_OVERRIDES=(
  algorithm.adv_estimator=grpo
  algorithm.norm_adv_by_std_in_grpo=False
  algorithm.filter_groups.enable=False
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm
  actor_rollout_ref.actor.loss_scale_factor=${MAX_RESPONSE_LEN}
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.rollout.n=8
  data.max_response_length=${MAX_RESPONSE_LEN}
  reward.custom_reward_function.path=examples/agn/score.py
  reward.custom_reward_function.name=compute_score
  "actor_rollout_ref.model.custom_chat_template='${RAW_TEMPLATE}'"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=${KL_COEF:-0}
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
)
