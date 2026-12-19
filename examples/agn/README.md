# AGN: the adaptive group number after the plateau

This repository is [verl](https://github.com/volcengine/verl) at commit
[`0ed63af`](https://github.com/volcengine/verl/commit/0ed63af8a1e1a36e9cccbb47323c2e4d15cda7f6) with AGN added on top: Algorithms 1
to 3 of *Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR*, AGN on Dr. GRPO, on PPO and on DAPO. It
also runs the matched cut (Algorithm 4), the learning-rate cut the paper compares AGN with (see [The matched cut](#the-matched-cut)).
Everything else is verl as it was at `0ed63af`.

## What is added

| File | What it holds |
|---|---|
| `verl/trainer/ppo/agn.py` | The method: the plateau detector, the answer reallocation and the two sums of the second-moment correction (numpy only). Also the reader of the matched cut's schedule |
| `verl/trainer/ppo/refnorm_adamw.py` | `LrMultAdamW`: AdamW with the correction applied to each step |
| `verl/trainer/ppo/v1/trainer_base.py` | Changed: runs AGN on every update (`PPOTrainer._agn`), draws the two rounds of AGN's sampler, trains PPO's critic on AGN's answers, and can stop at the detector's fire step. In the matched cut it applies the schedule's factor |
| `verl/trainer/ppo/v1/agent_loop_tq.py` | Changed: optional stop strings for training answers (used for Llama models), and the first session number of a prompt (the second round's answers follow the first round's) |
| `examples/agn/grpo_v1_overrides.sh` | Dr. GRPO's settings and the answer checker, the same for every run |
| `examples/agn/score.py` | The answer checker, which gives the reward |
| `examples/agn/run_agn.sh` | The launcher, with the settings of the paper's runs |
| `examples/agn/matched_cut.py` | The matched cut's schedule: builds it from the AGN run's log, and checks the factors the run applied |
| `tests/trainer/ppo/test_agn_on_cpu.py` | Tests of `agn.py` |
| `tests/trainer/ppo/test_matched_cut_on_cpu.py` | Tests of the matched cut's schedule (`agn.py` and `matched_cut.py`) |
| `tests/trainer/ppo/test_agn_two_round_on_cpu.py` | Tests of the two-round sampler's plan, update and units (`agn.py`) |
| `tests/trainer/ppo/test_refnorm_adamw_on_cpu.py` | Tests of `LrMultAdamW` (needs torch) |
| `README.md` | Changed: a note at the top that points here |

Nothing changes unless AGN's environment variables are set (the launcher sets them).

## The method

AGN changes the base algorithm (Dr. GRPO, PPO or DAPO) in three places, and only after the plateau. G = 8 is the number of
answers the base algorithm samples per prompt, P = 64 the prompts per update and B = PG = 512 the answers per update.

1. **The plateau detector** sets the switch step τ. H_t is the per-token entropy of the update's batch and h_t its EMA with
   weight 0.1. h_0 is the mean of the first three values of H_t. τ is the first step t > 20 with
   h_{t-20} - h_t < 0.05 (h_0 - h_t) and h_{⌊t/2⌋} - h_t < ζ (h_0 - h_t), ζ = √0.05 / (1 + √0.05) ≈ 0.183: the last 20 steps
   used less than 5 % of the entropy used so far, and the last half of the steps less than ζ of it. The base algorithm runs
   unchanged up to and including τ, and AGN acts from τ + 1. With `TRIGGER_HALF=0` the detector is the first test alone, as
   in the paper's first version (`verl/trainer/ppo/agn.py` gives the reason for ζ).
2. **The answer reallocation.** A prompt's first s = 4 answers are its screen. A prompt whose screen answers are all right or
   all wrong is decided and gets no more answers. The undecided prompts share the rest of the budget B evenly, so an
   undecided prompt q has G_q = G + ⌊(G - s)|D|/|U|⌋ answers, with D and U the decided and undecided prompts
   (Equation (10) of the paper, Σ_q G_q ≤ B).
   - Dr. GRPO and DAPO: q's advantages are computed over its G_q answers and multiplied by (G - 1)/(G_q - 1). A decided
     prompt's advantages are 0. DAPO keeps its per-group standard-deviation normalization, clip-higher, its token-level loss
     and its overlong penalty. The reallocation replaces its dynamic sampling, and a screen answer counts as right when its
     reward is positive.
   - PPO: the critic's per-token advantages are kept. q's are multiplied by G/G_q, and a decided prompt's answers leave the
     actor's loss. The critic trains on the answers AGN draws: the screens of the decided prompts and the G_q answers of the
     undecided ones, B per update.
3. **The second-moment correction.** AdamW divides its step by the square root of its second-moment estimate, which follows
   the noise of the gradient. AGN lowers that noise, so without a correction the step would grow. On every batch the trainer
   computes S^AGN, the sum of squared advantages of AGN's update, and S^base, the same sum for the update the base
   algorithm would make on the same prompts. Their EMAs E^AGN and E^base use AdamW's β2 (0.999). AdamW's step then uses the
   second moment v̂ E^base / E^AGN in place of v̂, with AdamW's ε and weight decay as in the base algorithm (the step of the
   paper's algorithms; the emulated sampler multiplies the learning rate by sqrt(E^AGN / E^base) instead, see below).
   AGN draws only the screen of a decided prompt, so S^base is estimated from the screen answers,
   which every prompt has. Under Dr. GRPO it is (G - 1)/(s - 1) times the screens' sum of squared centred rewards: s answers
   of a prompt with pass rate p have an expected sum of (s - 1) p (1 - p), and the base algorithm's G answers
   (G - 1) p (1 - p). Under PPO, whose advantages have no group mean, it is G/s times the screens' sum, each row's sum running
   over its tokens. Under DAPO it is the sum of the batch DAPO itself trains on, P groups with mixed rewards of G - 1 each, a
   constant. Before the switch both EMAs take the base algorithm's own sum, and the step is the base algorithm's. (Under
   DAPO with the two-round sampler, E^base takes the constant before the switch too, as Algorithm 3 states.)

## The two-round sampler (the default, `SAMPLER=two_round`)

From the step after the switch, each update draws its answers in two rounds from the same weights, as Algorithms 1 to 3 of
the paper state.

- **First round.** Every prompt of the update gets s = 4 answers (sessions 0 to 3). The rewards are computed during
  generation, and the screen judges each prompt by them.
- **Second round.** Each undecided prompt gets G_q - 4 more answers (sessions 4 to G_q - 1). The vLLM servers sleep only
  after the second round, so both rounds use the weights of the same update.
- **The batch** holds the answers of both rounds and nothing else, at most B = 512 per update (verl pads it to 512 rows
  with empty rows, which carry no loss). `rollout.n` stays 8, so the actor's loss divides by PG = 512 under
  Dr. GRPO and PPO. PPO's critic trains on every answer drawn, in one mini-batch, and its loss divides by their number.
  DAPO's token-mean loss divides by G/s times the screens' tokens.
- **PPO's advantages** are whitened with the mean and the variance of the screens' tokens.
- **The sums** are the algorithms' own. The factor file says `units=1`. A base stage of the emulated sampler (or of an
  earlier release) can be continued with the two-round sampler: the trainer converts its EMAs, which are (32/8)² = 16 times
  larger, when it reads them.
- **Requirements**, checked at every update: verl's sync trainer with one optimizer step per update
  (`ppo_mini_batch_size` = `train_batch_size` for the actor and PPO's critic, and `ppo_epochs=1`), rewards computed
  during generation (a rule-based reward), and no group filtering after the switch (`run_agn.sh` turns DAPO's off there).

The log line `[agn] two-round sampler, step ...` reports the first update's rounds, and `continual/ag_second_round`,
`continual/ag_answers`, `continual/ag_failed` and `continual/ag_short` count the second round's answers, the answers of the
update, the prompts whose first round failed and the undecided prompts that got fewer answers than G_q because a generation
failed. A prompt whose first round failed gets no second round and no gradient.

## The emulated sampler (`SAMPLER=emulated`)

The earlier releases and the paper's runs emulated the two-round sampler with one round of generation:

- After the switch every prompt has 32 answers sampled (`rollout.n=32`), and the update uses only the answers AGN would have
  drawn. A prompt's answers are taken in a random order drawn from the step and the prompt. Its first 4 are its screen, and
  an undecided prompt keeps its first G_q. A prompt's answers are independent draws, so the update has the same distribution
  as with a sampler that stops at the screen.
- The loss averages over all 32 answers per prompt, so every weight above is multiplied by 32/8. This gives each prompt the
  weight it has in the base algorithm under Dr. GRPO's and PPO's loss, which divide by the number of answers.
- DAPO's token-mean loss divides by the number of tokens instead. The trainer rescales the kept answers' advantages so that
  the loss divides by G/s times the screens' tokens, the estimate from the screens of the tokens of G answers of every prompt
  (the logged factor `ag_token_divisor_scale`, about 1).
- PPO whitens its advantages over its batch (verl's GAE), here all 32 answers of every prompt. The trainer whitens them again
  with the mean and the variance of the screens' tokens, which have the same mix of prompts as the base algorithm's batch
  (logged: `ag_whiten_mean`, `ag_whiten_std`, and `ag_whiten_std_over_all`, its ratio to the standard deviation over all 32).
  Each row's energy for the two sums runs over the row's own tokens.
- G_q is at most 32, the answers a prompt has.
- The r = (G - s)|D| mod |U| answers that the floor of G_q leaves go one each to the first r undecided prompts in batch
  order, so Σ_q G_q = B. The two-round sampler leaves them unused, as Equation (10) states.
- The step multiplies AdamW's learning rate by f = sqrt(E^AGN / E^base). This is the algorithms' step with ε replaced by
  ε/f and the weight decay multiplied by f. Without ε and the decay the two steps are the same.
- The sums carry the factor (32/8)² of the weights. A factor file without `units=` holds sums in these units.
- AGN's update and the second-moment correction use only answers that a sampler stopping at the screen would draw. (The
  logged diagnostics `ag_a_live` and `ag_false_stops` look at the first 8 answers of the decided prompts too.)
- Before the switch every algorithm runs with its own 8 answers per prompt until the detector fires, so the detector reads
  the entropy of the answers the update trains on. That run saves a checkpoint at τ and stops, and AGN resumes from it with
  32 answers per prompt (the two stages below).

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
# Dr. GRPO + AGN (Algorithm 1): two stages in the same folder
MODEL=/models/Qwen3-0.6B-Base TRAIN=train.parquet VAL=val.parquet OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=base \
  bash examples/agn/run_agn.sh                                                                         # stops at τ
MODEL=... TRAIN=... VAL=... OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=agn bash examples/agn/run_agn.sh   # τ + 1 to 300

# PPO + AGN (Algorithm 2) and DAPO + AGN (Algorithm 3): the same two stages
MODEL=... TRAIN=... VAL=... OUT=runs/ppo_s0 ALGO=ppo SEED=0 NGPU=2 STAGE=base bash examples/agn/run_agn.sh  # stops at τ
MODEL=... TRAIN=... VAL=... OUT=runs/ppo_s0 ALGO=ppo SEED=0 NGPU=2 STAGE=agn  bash examples/agn/run_agn.sh  # τ + 1 to 300
```

`STAGE=base` stops at the detector's fire step τ for every algorithm. AGN runs with the two-round sampler. Add
`SAMPLER=emulated` to every line for the emulated sampler. A folder keeps its sampler, except that the stage after a base
stage may use the other one: the base stage is the base algorithm under both, and the file `sampler` in the folder records
the choice. The paper compares AGN with the unchanged run from the same switch step. For that comparison, copy the folder
after the base stage and continue the copy with `STAGE=plain`: the base algorithm runs on unchanged from τ + 1 with its own
8 answers per prompt. In a new folder, `STAGE=plain` runs the base algorithm alone from step 1.

The runs use a learning rate of 3e-6 (PPO's critic 1e-5), 64 prompts per update, one optimizer step per update, 300 steps,
answers of at most 2,048 tokens and no KL term. Validation samples 32 answers per question every 20 steps (`TEST_FREQ`). A run
that stops early continues from its last checkpoint when the same line is run again.

**A quick test.** `STEPS=5 TRIGGER_FORCE=2 TEST_FREQ=0` makes the detector fire at step 2 whatever the entropy, so the base
stage stops at step 2 and the AGN stage runs steps 3 to 5. Use a new `OUT` for it. The matched cut can be tested the same
way, on a copy made after the base stage.

**What to look for in the log.** Lines starting with `[agn]` report the detector (`GRPO_AG_TRIGGER fired at step ...`), the
first AGN update (decided and undecided prompts, G_q, answers used), the two rounds of the first update (`two-round
sampler`) and the factor. Metrics are logged under `continual/`: `ag_trigger_step`, `ag_decided`, `ag_live`,
`ag_g_live_mean`, `ag_budget_used`, `ag_lr_mult` (the factor sqrt(E^AGN / E^base)), `ag_noise_var_ratio`
(S^AGN / S^base of the update), `ag_second_round` and `ag_answers` (the two-round sampler) and, under PPO,
`ag_critic_rows`.

## The matched cut

The paper compares AGN with the matched cut (Section 5.3 and Algorithm 4). The matched cut is the base algorithm with a
smaller learning rate after the switch. At update t > τ its learning rate is η sqrt(b_t). Here b_t = S^AGN / S^base is the
ratio that the AGN run of the same seed logged at update t (`ag_noise_var_ratio`). A learning rate of η sqrt(b_t) multiplies
the noise variance of the update by b_t, so at every update the matched cut has the noise variance of AGN's update. Unlike
AGN, it also multiplies the expected update by sqrt(b_t).

The matched cut is idealized because it requires AGN's run to finish first. In this work it serves as a reference. It could
be used as a method only if b_t were known in advance. The paper ran it under Dr. GRPO only. The launcher also accepts
`ALGO=ppo` and `ALGO=dapo`.

**Running it.** The matched cut starts from the checkpoint at τ that AGN starts from. Copy the folder right after the base
stage, before AGN runs in it, so that the copy holds the base stage as it stopped at τ. Run AGN to the end. Then continue
the copy with `STAGE=matched` and `AGN_OUT` set to AGN's folder:

```bash
MODEL=... TRAIN=... VAL=... OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=base bash examples/agn/run_agn.sh   # stops at τ
cp -r runs/drgrpo_s0 runs/drgrpo_plain_s0           # for the unchanged run (STAGE=plain)
cp -r runs/drgrpo_s0 runs/drgrpo_matched_s0         # for the matched cut
MODEL=... TRAIN=... VAL=... OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=agn bash examples/agn/run_agn.sh    # τ + 1 to 300
MODEL=... TRAIN=... VAL=... OUT=runs/drgrpo_matched_s0 AGN_OUT=runs/drgrpo_s0 ALGO=drgrpo SEED=0 STAGE=matched \
  bash examples/agn/run_agn.sh                                                         # τ + 1 to 300, after AGN has finished
```

Before the matched cut starts, the launcher checks that `AGN_OUT` holds the AGN run that continued the same base stage: the
same fire step, and the same logged line for step τ. It then writes the schedule `ckpt/lr_schedule.txt`, one line
`<step> <factor>` for each step from τ + 1 to `STEPS`, with the factor sqrt(b_t) from AGN's log
(`examples/agn/matched_cut.py build`). It stops if a step is missing from AGN's log. The trainer applies the factor of each
step through `LrMultAdamW`, as it applies AGN's correction, and logs it as `trigger_lr_mult`. A step that the schedule does
not hold stops the run. After the run the launcher compares the logged factors with the schedule (`matched_cut.py check`).
In the log, the line `[agn] GRPO_MATCHED_CUT_SCHEDULE=...` reports the schedule and the first factor.

## VIP, the allocation baseline (`STAGE=vip`)

VIP (Nguyen et al., "Adaptive Rollout Allocation for Online Reinforcement Learning with Verifiable Rewards", ICLR 2026) splits
the same budget of answers over the prompts of each update to minimise the variance of the gradient, with pass rates predicted
by a Gaussian process on the prompts' embeddings. `verl/trainer/ppo/vip.py` is our implementation, written from the paper
(Theorem 5.1, Algorithms 1 and 2). Its docstring lists what the paper leaves open and what the file does. On Dr. GRPO only:

```bash
python examples/agn/vip_embed.py --train train.parquet --model /models/all-MiniLM-L6-v2 --out train_embed.npz
MODEL=/models/Qwen3-0.6B-Base TRAIN=train.parquet VAL=val.parquet OUT=runs/drgrpo_vip_s0 ALGO=drgrpo SEED=0 STAGE=vip \
  VIP_EMBED=train_embed.npz bash examples/agn/run_agn.sh
```

- From step 1, in a new folder: G = 8 answers per prompt for 20 updates while the predictor learns, then VIP's allocation
  of the same 512 answers, 4 to 16 per prompt. No detector, no second-moment correction: AdamW as the base algorithm's.
- The predictor's state after each update and each update's plan are written to `OUT/ckpt/vip/`. A resumed run continues the
  state of its last step.
- `tests/trainer/ppo/test_vip_on_cpu.py` tests `vip.py`, the trainer's VIP methods (with a stand-in for torch), the launcher's
  `STAGE=vip` and the embedding script's text part.

## Notes
- `tests/trainer/ppo/test_agn_on_cpu.py` tests `agn.py` (pytest, or `python tests/trainer/ppo/test_agn_on_cpu.py`).
  `tests/trainer/ppo/test_matched_cut_on_cpu.py` tests the matched cut's schedule in the same way, and
  `tests/trainer/ppo/test_agn_two_round_on_cpu.py` the two-round sampler's functions.
  `tests/trainer/ppo/test_refnorm_adamw_on_cpu.py` tests `LrMultAdamW` against torch's AdamW.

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
