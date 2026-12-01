# AGN: the adaptive group number after the plateau

This repository is [verl](https://github.com/volcengine/verl) at commit
[`0ed63af`](https://github.com/volcengine/verl/commit/0ed63af8a1e1a36e9cccbb47323c2e4d15cda7f6) with one commit on top. That
commit adds AGN, Algorithms 1 to 3 of *Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR*: AGN on Dr. GRPO,
on PPO and on DAPO. Everything else is verl as it was at `0ed63af`.

## What the commit adds

| File | What it holds |
|---|---|
| `verl/trainer/ppo/agn.py` | The method: the plateau detector, the answer reallocation and the two sums of the second-moment correction (numpy only) |
| `verl/trainer/ppo/refnorm_adamw.py` | `LrMultAdamW`: AdamW with the correction's factor applied to each step |
| `verl/trainer/ppo/v1/trainer_base.py` | Changed: runs AGN on every update (`PPOTrainer._agn`), trains PPO's critic on AGN's answers, and can stop at the detector's fire step |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | Changed: optional stop strings for training answers (used for Llama models) |
| `examples/agn/grpo_v1_overrides.sh` | Dr. GRPO's settings and the answer checker, the same for every run |
| `examples/agn/score.py` | The answer checker, which gives the reward |
| `examples/agn/run_agn.sh` | The launcher, with the settings of the paper's runs |
| `tests/trainer/ppo/test_agn_on_cpu.py` | Tests of `agn.py` |
| `README.md` | Changed: a note at the top that points here |

Nothing changes unless AGN's environment variables are set (the launcher sets them).

## The method

AGN changes the base algorithm (Dr. GRPO, PPO or DAPO) in three places, and only after the plateau. G = 8 is the number of
answers the base algorithm samples per prompt, P = 64 the prompts per update and B = PG = 512 the answers per update.

1. **The plateau detector** sets the switch step τ. H_t is the per-token entropy of the update's batch and h_t its EMA with
   weight 0.1. h_0 is the mean of the first three values of H_t. τ is the first step t > 20 with
   h_{t-20} - h_t < 0.05 (h_0 - h_t): the last 20 steps used less than 5 % of the entropy used so far. The base algorithm runs
   unchanged up to and including τ, and AGN acts from τ + 1.
2. **The answer reallocation.** A prompt's first s = 4 answers are its screen. A prompt whose screen answers are all right or
   all wrong is decided and gets no more answers. The undecided prompts share the rest of the budget B evenly, so an
   undecided prompt q has G_q answers.
   - Dr. GRPO and DAPO: q's advantages are computed over its G_q answers and multiplied by (G - 1)/(G_q - 1). A decided
     prompt's advantages are 0. DAPO keeps its per-group standard-deviation normalization, clip-higher, its token-level loss
     and its overlong penalty. The reallocation replaces its dynamic sampling, and a screen answer counts as right when its
     reward is positive.
   - PPO: the critic's per-token advantages are kept. q's are multiplied by G/G_q, and a decided prompt's answers leave the
     actor's loss. The critic trains on the answers AGN draws: the screens of the decided prompts and the G_q answers of the
     undecided ones, B per update.
3. **The second-moment correction.** AdamW divides its step by the square root of its second-moment estimate, which follows
   the noise of the gradient. AGN lowers that noise, so without a correction the step would grow. On every batch the trainer
   computes S^AGN, the sum of squared advantages of AGN's update, and S^base, the same sum for the update of the base
   algorithm. It multiplies the step's learning rate by sqrt(EMA(S^AGN) / EMA(S^base)), with EMAs of AdamW's β2 (0.999).
   Under PPO each row's sum runs over its tokens. Under DAPO, S^base is the sum of the batch DAPO itself trains on, P groups
   that all have mixed rewards. Before the switch both EMAs take the base algorithm's sum, so the factor is 1.

## How the runs emulate AGN's sampler

A sampler that stops a decided prompt at its screen needs a second round of generation within a step. The runs emulate it:

- After the switch every prompt has 32 answers sampled (`rollout.n=32`), and the update uses only the answers AGN would have
  drawn. A prompt's answers are taken in a random order drawn from the step and the prompt. Its first 4 are its screen, and
  an undecided prompt keeps its first G_q. A prompt's answers are independent draws, so the update has the same distribution
  as with a sampler that stops at the screen.
- The loss averages over all 32 answers per prompt, so every weight above is multiplied by 32/8. This gives each prompt the
  weight it has in the base algorithm. It is exact for Dr. GRPO's and PPO's loss, which divide by the number of answers, and
  holds on average for DAPO's token-mean loss, which divides by the number of tokens.
- G_q is at most 32, the answers a prompt has.
- Under Dr. GRPO the base algorithm before the switch is emulated the same way: 32 answers are sampled and the first 8 are
  trained, at weight 32/8. The detector's entropy is then measured on all 32 answers.
- Under PPO and DAPO the base algorithm runs with its own 8 answers per prompt until the detector fires. That run saves a
  checkpoint at τ and stops, and AGN resumes from it with 32 answers per prompt (the two stages below). Under PPO the
  advantages are normalized over all sampled answers of the batch before AGN's weights apply.

## Running

Install verl as its README says (the runs use vLLM), and `pip install math-verify` for the checker.

**Data.** verl parquet files whose prompt is the raw question text (no chat template is applied) and whose
`reward_model.ground_truth` is the answer. The checker compares MATH answers when `data_source` contains `math`. The paper's
files come from `examples/data_preprocess/math_dataset.py` (MATH-lighteval, each question followed by "Let's think step by
step and output the final answer within \boxed{}."). For Qwen3-0.6B-Base the training file keeps Levels 1 to 3 of the training
split without repeated questions or questions of the validation file, and the validation file holds 500 test questions of
Levels 1 to 3 drawn at random.

**Commands.** `MODEL` is a Hugging Face model folder, `TRAIN` and `VAL` the parquet files, `OUT` the run's folder.

```bash
# Dr. GRPO + AGN (Algorithm 1): one run
MODEL=/models/Qwen3-0.6B-Base TRAIN=train.parquet VAL=val.parquet OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 \
  bash examples/agn/run_agn.sh

# PPO + AGN (Algorithm 2) and DAPO + AGN (Algorithm 3): two stages in the same folder
MODEL=... TRAIN=... VAL=... OUT=runs/ppo_s0 ALGO=ppo SEED=0 NGPU=2 STAGE=base bash examples/agn/run_agn.sh  # stops at τ
MODEL=... TRAIN=... VAL=... OUT=runs/ppo_s0 ALGO=ppo SEED=0 NGPU=2 STAGE=agn  bash examples/agn/run_agn.sh  # τ + 1 to 300
```

`STAGE=base` stops at the detector's fire step τ for every algorithm (for Dr. GRPO it is optional). The paper compares AGN
with the unchanged run from the same switch step. For that comparison, copy the folder after the base stage and continue the
copy with `STAGE=plain`: the base algorithm runs on unchanged from τ + 1 with its own 8 answers per prompt. In a new folder,
`STAGE=plain` runs the base algorithm alone from step 1.

The runs use a learning rate of 3e-6 (PPO's critic 1e-5), 64 prompts per update, one optimizer step per update, 300 steps,
answers of at most 2,048 tokens and no KL term. Validation samples 32 answers per question every 20 steps (`TEST_FREQ`). A run
that stops early continues from its last checkpoint when the same line is run again.

**A quick test.** `STEPS=5 TRIGGER_FORCE=2 TEST_FREQ=0` makes the detector fire at step 2 whatever the entropy, so the base
stage stops at step 2 and the AGN stage runs steps 3 to 5. Use a new `OUT` for it.

**What to look for in the log.** Lines starting with `[agn]` report the detector (`GRPO_AG_TRIGGER fired at step ...`), the
first AGN update (decided and undecided prompts, G_q, answers used) and the factor. Metrics are logged under `continual/`:
`ag_trigger_step`, `ag_decided`, `ag_live`, `ag_g_live_mean`, `ag_budget_used`, `ag_lr_mult` (the factor),
`ag_noise_var_ratio` (S^AGN / S^base of the update) and, under PPO, `ag_critic_rows`.

## Notes

- The detector has no further conditions. The paper's runs also required t ≥ 40 and a fall of the entropy of at least
  0.2 h_0 before it could fire. Without them it fires at the same step in every run, so this code leaves them out.
- `tests/trainer/ppo/test_agn_on_cpu.py` tests `agn.py` (pytest, or `python tests/trainer/ppo/test_agn_on_cpu.py`).

## Citation

```bibtex
@article{agn2026beyondchance,
  title  = {Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR},
  note   = {arXiv identifier to be added},
  year   = {2026}
}
```

## License

Apache 2.0, as verl. The changed verl files say so at their top.
