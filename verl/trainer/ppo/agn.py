# Copyright 2026 The AGN authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""AGN, the adaptive group number after the plateau: Algorithms 1 to 3 of "Beyond Chance: Measuring and Reducing
Within-Task Forgetting in RLVR".

The trainer (verl/trainer/ppo/v1/trainer_base.py, PPOTrainer._agn) calls these functions once per update. They use numpy
only. G is the number of answers the base algorithm samples per prompt (ref_g), P the prompts per update and B = P G the
budget of answers per update.

1. The plateau detector (EntropyTrigger). H_t is the per-token entropy of the update's batch and h_t its EMA (weight `ema`).
   h_0 is the mean of the first `warm` values of H_t. The detector fires at the first step t that has `window` steps before
   it and at which h_{t - window} - h_t < frac (h_0 - h_t): the last window used less than `frac` of the entropy used so
   far. It stays fired. The base algorithm runs unchanged up to and including the fire step, and AGN acts from the next step.

   The half-window test (option half=1; examples/agn/run_agn.sh sets it on this branch). The detector then fires at the
   first step t with `window` steps before it at which h_{t - window} - h_t < frac (h_0 - h_t) and also
   h_{floor(t/2)} - h_t < zeta (h_0 - h_t) hold: the last half of the steps so far used less than zeta of the entropy used so
   far. zeta = sqrt(frac) / (1 + sqrt(frac)), 0.1827 for frac = 0.05, follows from frac and is not an option. On an
   exponential fall h_t = h_inf + (h_0 - h_inf) e^{-t/tau}, (h_{t/2} - h_t) / (h_0 - h_t) = x / (1 + x) with
   x = e^{-t/(2 tau)}. This equals zeta when e^{-t/tau} = frac, that is when a share 1 - frac of the fall is done, whatever
   tau. The detector then keeps every step's entropy and EMA, so that a resume from an older checkpoint rolls its state back
   exactly (EntropyTrigger.roll_back). With half=0 (parse_trigger's default) the detector is the window test alone, as before.

   The LR-scaled detector (options lr and ref_lr, with half=1; examples/agn/run_agn.sh TRIGGER_LR_SCALED=1). `window` and
   `ema` are then the values at the learning rate ref_lr. A run at the constant learning rate lr uses s = ref_lr / lr, the
   window round(window s) updates and the weight ema / s (trigger_window_and_weight): the window and the smoothing are
   counted in learning rate spent, not in updates. Only the products window x ref_lr (6e-5 in the launcher) and
   ref_lr / ema (3e-5) enter, and at lr = ref_lr the detector is the one above. The reason: one update moves the weights
   by about lr, so at a third of the rate the entropy takes about three times as many updates for the same fall, and a
   window of 20 updates sees a third of it. frac, zeta and the two tests do not change. The rate must be the optimizer's, on
   a constant schedule without warm-up (check_trigger_rate, which the trainer calls). Without the two options the detector
   is the one above, with the same state file.

2. The answer reallocation. A prompt's first `screen` answers are its screen. A prompt whose screen answers are all right
   or all wrong is decided and stops at `screen` answers. The undecided prompts share the rest of the budget evenly, so an
   undecided prompt q has G_q answers. Under Dr. GRPO and DAPO the advantages of q are computed over its G_q answers and
   multiplied by (G - 1) / (G_q - 1), and a decided prompt's are 0. Under PPO the critic's per-token advantages are kept.
   Those of q are multiplied by G / G_q, and a decided prompt's answers leave the actor's loss. The critic trains on the
   answers AGN draws: the screens of the decided prompts and the G_q answers of the undecided ones.

   The two-round sampler (option two_round=1; two_round_plan, two_round_update) runs this as Algorithms 1 to 3 state it.
   After the switch every prompt gets `screen` answers in a first round (sessions 0 .. s - 1). Every undecided prompt then
   gets G_q - s more answers in a second round from the same weights (sessions s .. G_q - 1), with
   G_q = G + floor((G - s) |D| / |U|) (Equation (10); no cap, and the sum of G_q over the prompts is at most B). The update's
   batch holds exactly these answers, so every sum below is in the algorithms' units and uses only answers the two rounds
   drew. The trainer runs the two rounds (PPOTrainer._agn_two_round_sample) and the update (PPOTrainer._agn_two_round).
   Without the option, the emulation below runs instead (plan).

3. The second-moment correction. AdamW divides its step by the square root of its second-moment estimate, which follows
   the noise of the gradient. AGN lowers that noise, so without a correction the step would grow. The trainer keeps the
   beta_2-EMAs of two sums of squared advantages on each batch: S^AGN, of AGN's update, and S^base, of the update the base
   algorithm would make on the same prompts (agn_update). AGN draws only the screen of a decided prompt, so S^base is
   estimated from the screen answers, which every prompt has (screen_base_sum): under Dr. GRPO, (G - 1) / (s - 1) times
   the screen's sum of squared centred rewards; under PPO, G / s times the screen's sum; under DAPO, the sum of the batch
   DAPO itself would train on, P mixed groups of G - 1 each (a constant). Each has the expected value of the base
   algorithm's sum. The learning rate of the step is multiplied by sqrt(EMA(S^AGN) / EMA(S^base)) (noise_ema; the
   optimizer is verl.trainer.ppo.refnorm_adamw.LrMultAdamW). Before the switch both EMAs take the base algorithm's own
   sum, so the factor is 1. With the two-round sampler the step is the algorithms' instead (line 22 of Algorithm 1, line 23
   of Algorithms 2 and 3): AdamW's step with the second moment v_t EMA(S^base) / EMA(S^AGN) in place of v_t, and AdamW's
   epsilon and weight decay as the base algorithm's (LrMultAdamW's second_moment=True). Under DAPO, S^base is then
   P (G - 1) at every update, before the switch too (Algorithm 3, line 19); the factor before the switch stays 1.

   Units. The EMAs of a run of the two-round sampler are the algorithms' sums, and its factor file says "units=1". Those of
   the emulation are (n / G)^2 times them (n = 32 sampled answers per prompt, G = 8: EMULATION_UNITS = 4), and its factor
   file says nothing. A run continuing another run's file converts the EMAs to its own units (ema_units_factor), so that
   a run of the two-round sampler can continue a base stage of the emulation.

The emulation of AGN's sampler (without two_round=1). A sampler that stops a decided prompt at its screen needs two rounds
of generation. The emulation draws one round instead: after the switch every prompt has n = 32 answers sampled
(rollout.n=32), and the update uses only the answers AGN would have drawn. The answers of a prompt are independent draws, so
this update has the same distribution as that of the two-round sampler. It differs from the two-round sampler here:
  * each prompt's answers are taken in a random order, drawn from the step and the prompt, before the screen looks at them,
    because verl hands the batch to the trainer sorted by length;
  * the loss averages over all n answers of the batch, so each weight above is multiplied by n / G, which gives every prompt
    the weight it has in the base algorithm under Dr. GRPO's and PPO's loss (it divides by the number of answers). DAPO's
    token-mean loss divides by the number of tokens instead: the trainer rescales the kept rows' advantages so that it
    divides by G / s times the screens' tokens, the two-round sampler's estimate of the tokens of G answers of every prompt
    (token_divisor_scale);
  * PPO whitens its advantages over its batch. The trainer whitens them again with the mean and the variance of the
    screens' tokens, which have the same mix of prompts as the base algorithm's batch (screen_whiten_stats);
  * G_q is at most n, the answers a prompt has, and the r answers that the floor of Equation (10) leaves go one each to the
    first r undecided prompts in batch order, so that the update uses the whole budget (plan);
  * the learning rate of the step is multiplied by the factor, and AdamW's epsilon and weight decay are left as they are.
AGN's update and the second-moment correction use no answer that the two-round sampler would not draw. (plan's
diagnostics a_live and false_stops look at the first G answers of the decided prompts too; they are only logged.)
Before the switch every algorithm runs its base stage: the base algorithm itself, with its own G answers per prompt, up to
the fire step, so the detector reads the entropy of the answers the update trains on. AGN resumes from that checkpoint,
with n = 32 under the emulation (examples/agn/run_agn.sh STAGE=base, then STAGE=agn).

The matched cut (Algorithm 4 of the paper, examples/agn/run_agn.sh STAGE=matched) is not part of AGN. It is the run the paper
compares AGN with: the base algorithm whose learning rate at update t > tau is multiplied by sqrt(b_t), b_t = S^AGN / S^base
of update t of the AGN run that continued the same base stage (logged as continual/ag_noise_var_ratio). It starts from the
checkpoint at tau. It needs AGN's run first, so it serves as a reference. read_lr_schedule reads its schedule, which
examples/agn/matched_cut.py builds from the AGN run's log, and matched_cut_factor gives the factor of a step.
"""

import json
import zlib

import numpy as np

# The options of GRPO_ADAPTIVE_G. std=1 keeps DAPO's per-group standard-deviation normalisation of the advantages, and
# ref_ds=1 takes S^base from the batch DAPO itself trains on. Both are for DAPO only. two_round=1 runs the two-round
# sampler (Algorithms 1 to 3 as stated) in place of the emulation.
SPEC_DEFAULTS = {"screen": 4, "budget": 512, "ref_g": 8, "std": 0, "ref_ds": 0, "two_round": 0}


def parse_spec(spec, defaults=None):
    """'screen=4,budget=512,ref_g=8' -> dict over `defaults` (SPEC_DEFAULTS if None; ints). An unknown key is refused."""
    out = dict(SPEC_DEFAULTS if defaults is None else defaults)
    for part in (spec or "").replace(" ", "").split(","):
        if not part:
            continue
        k, sep, v = part.partition("=")
        if not sep or k not in out:
            raise ValueError(f"AGN option must be one of {sorted(out)} as k=v, got {part!r}")
        out[k] = int(v)
    if (out["screen"] < 1 or out["ref_g"] < 2 or out["budget"] < 1 or out["std"] not in (0, 1) or out["ref_ds"] not in (0, 1)
            or out.get("two_round", 0) not in (0, 1)):
        raise ValueError(f"bad AGN options {out}")
    if out.get("two_round", 0):
        if not 2 <= out["screen"] < out["ref_g"] or out["budget"] % out["ref_g"]:
            raise ValueError(f"AGN two_round=1 needs 2 <= screen < ref_g and a budget of P x ref_g answers, got {out}")
    if out["ref_ds"] and not out["std"]:
        raise ValueError("AGN: ref_ds=1 is DAPO's reference and needs std=1")
    if out["std"] and not out["ref_ds"]:
        # a std-normalised group adds (G - 1) m^2 if its G answers are mixed, and no screen of s < G answers estimates that
        raise ValueError("AGN: std=1 needs ref_ds=1, DAPO's base sum (the screen gives no estimate of a std-normalised sum)")
    return out


def _groups_in_order(uids, ok):
    """uid -> row indices (in batch order) of the ok rows."""
    rows = {}
    for i, (u, o) in enumerate(zip(uids, ok)):
        if o:
            rows.setdefault(u, []).append(i)
    return rows


def plan(uids, correct, ok, screen=4, budget=512, ref_g=8, reward=None, mode="grpo", seed=None, std=False, std_eps=1e-6):
    """AGN's update on one batch that holds n sampled answers per prompt (the emulation, see the module's docstring).

    uids: the prompt (group) of each row. correct: per row, right (> 0.5) or not; the screen judges a prompt by it. ok: False
    for padding rows, which are ignored. reward: per row, the reward the advantages are centred on (None: `correct` as 0 / 1).
    Under DAPO it is the shaped reward with the overlong penalty and `correct` is reward > 0. seed: the trainer step; each
    group's rows are taken in a random order drawn from (seed, uid). None keeps the batch order.

    The rule. A group with fewer rows than the screen is skipped (short). A group whose first `screen` rows are all right or
    all wrong is decided: every row gets 0 and the group is charged `screen` answers. The other groups are undecided. They
    share budget - screen x (number decided) evenly, the first r in batch order one more, and each keeps its first G_q rows,
    G_q = min(its share, its rows), at least 2.

    mode "grpo" (Dr. GRPO and DAPO): a kept row's advantage is (r_i - mean of the kept r) x n (ref_g - 1) / (ref_g (G_q - 1)),
    n the group's rows. With std, the centred rewards are first divided by their standard deviation over the kept rows plus
    std_eps, as verl's GRPO advantage does (ddof 1); a group whose kept rewards are all equal gets 0.
    mode "ppo": adv holds a multiplier per row for PPO's own advantages, n / G_q on the kept rows of an undecided group and
    0 on every other row (a decided group's rows leave the actor's loss).

    Returns (adv, keep, info). adv is float64 per row (0 where not kept), keep is bool per row. info holds the counts: groups,
    decided (= decided_right + decided_wrong), decided_right and decided_wrong (all right or all wrong at the screen), live
    (undecided groups), a_live (groups whose first ref_g rows are mixed, the ones the base algorithm learns from),
    false_stops (decided groups among those), short, g_live (the list of G_q), budget_used, rows_kept, and generated: per
    row, whether the two-round sampler would have drawn it (each decided group's screen, each undecided group's G_q rows,
    every row of a short group), and screens: per group (in batch order of the
    groups), its screen rows (its first `screen` rows in the seeded order, all of them in a short group) and its number of
    rows, for screen_base_sum. a_live and false_stops look at a decided group's first ref_g rows, which the two-round sampler
    does not draw: they are diagnostics of the emulation and are only logged.
    """
    if mode not in ("grpo", "ppo"):
        raise ValueError(f"plan: mode must be 'grpo' or 'ppo', got {mode!r}")
    if std and mode == "ppo":
        raise ValueError("plan: std is for the grpo mode (PPO's advantages are the critic's)")
    uids, ok = list(uids), np.asarray(ok, dtype=bool)
    correct = np.asarray(correct, dtype=float) > 0.5
    reward = correct.astype(np.float64) if reward is None else np.asarray(reward, dtype=np.float64)
    groups = _groups_in_order(uids, ok)
    if seed is not None:
        for u in groups:
            rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(str(u).encode())])
            rows = groups[u]
            groups[u] = [rows[i] for i in rng.permutation(len(rows))]
    adv = np.zeros(len(uids), dtype=np.float64)
    keep = np.zeros(len(uids), dtype=bool)
    gen = np.zeros(len(uids), dtype=bool)
    info = {"groups": len(groups), "decided": 0, "decided_right": 0, "decided_wrong": 0, "live": 0, "a_live": 0,
            "false_stops": 0, "short": 0, "g_live": [], "budget_used": 0, "rows_kept": 0,
            "screens": [(list(rows_q[:screen]), len(rows_q)) for rows_q in groups.values()]}

    def write(rows_q, n_gen):
        g_q = len(rows_q)
        if mode == "ppo":
            adv[rows_q] = n_gen / g_q
        else:
            r = reward[rows_q]
            m = n_gen * (ref_g - 1) / (ref_g * (g_q - 1)) if g_q > 1 else 0.0
            c = r - r.mean()
            if std and g_q > 1:
                c = c / (float(r.std(ddof=1)) + std_eps)
            adv[rows_q] = c * m
        keep[rows_q] = True
        info["rows_kept"] += g_q

    live = []
    for rows_q in groups.values():
        if len(rows_q) < screen:
            info["short"] += 1
            gen[rows_q] = True
            continue
        sc = correct[rows_q[:screen]]
        first = correct[rows_q[:ref_g]]
        mixed_a = 0 < first.sum() < len(first)
        info["a_live"] += int(mixed_a)
        if sc.all() or not sc.any():
            info["decided"] += 1
            info["decided_right" if sc.all() else "decided_wrong"] += 1
            info["budget_used"] += screen
            info["false_stops"] += int(mixed_a)
            gen[rows_q[:screen]] = True
        else:
            live.append(rows_q)
    info["live"] = len(live)
    if live:
        left = max(budget - info["budget_used"], 0)
        base, extra = divmod(left, len(live))
        for j, rows_q in enumerate(live):
            share = base + (1 if j < extra else 0)
            g_q = min(max(min(share, len(rows_q)), 2), len(rows_q))
            info["g_live"].append(g_q)
            info["budget_used"] += g_q
            write(rows_q[:g_q], len(rows_q))
            gen[rows_q[:g_q]] = True
    info["generated"] = gen
    return adv, keep, info


def screen_base_sum(screens, reward, ref_g, mode="grpo", row_energy=None):
    """S^base from the screen answers alone, which the two-round sampler draws for every prompt: an estimate, with the same
    expected value, of the sum of squared advantages of the update the base algorithm would make on the same prompts.

    screens: plan's info["screens"], per group its screen rows and its number of rows n. Under Dr. GRPO ("grpo") a group with
    k screen rows adds (n / G)^2 (G - 1) / (k - 1) sum_{i<=k} (r_i - mean_k r)^2: k independent answers of a prompt with pass
    rate p have E sum (r_i - mean r)^2 = (k - 1) p (1 - p), and the base algorithm's G answers have (G - 1) p (1 - p). Under
    PPO ("ppo"), whose advantages have no group mean, it adds (n / G)^2 (G / k) sum_{i<=k} e_i, e the row's energy
    (row_energy: the sum over its tokens of the squared advantage, before the multipliers). (n / G)^2 puts the sum in the
    units of AGN's update, whose loss averages over all n
    rows of a prompt (the weights' factor n / G). A group adds 0 when it has fewer than 2 rows (grpo) or none (ppo).
    reward: per row, the reward the advantages are centred on."""
    if mode not in ("grpo", "ppo"):
        raise ValueError(f"screen_base_sum: mode must be 'grpo' or 'ppo', got {mode!r}")
    r_all = np.asarray(reward, dtype=np.float64)
    e_all = None
    if mode == "ppo":
        if row_energy is None:
            raise ValueError("screen_base_sum: PPO needs row_energy")
        e_all = np.asarray(row_energy, dtype=np.float64)
    total = 0.0
    for rows, n in screens:
        k = len(rows)
        w = (float(n) / ref_g) ** 2
        if mode == "ppo":
            if k:
                total += w * ref_g / k * float(e_all[rows].sum())
        elif k > 1:
            r = r_all[rows]
            total += w * (ref_g - 1) / (k - 1) * float(((r - r.mean()) ** 2).sum())
    return total


def agn_update(uids, score, ok, opts, seed, mode, n_gen, row_energy=None):
    """One update after the switch: AGN's advantages (or PPO multipliers) and the two sums of the second-moment correction.

    score: per row, the sequence reward (a row is right when it is > 0). opts: parse_spec's dict. seed: the trainer step.
    mode: "grpo" or "ppo". n_gen: rollout.n, for DAPO's S^base. row_energy (PPO only): per row, the sum over its tokens of the
    squared advantage, before the multipliers.

    S^base: from the screens (screen_base_sum), or under DAPO (ref_ds) the sum of the batch DAPO would train on,
    n_groups (n / G)^2 (G - 1). Returns (adv, info, s_agn, s_base), info as plan's."""
    score = np.asarray(score, dtype=np.float64)
    adv, _, info = plan(uids, score > 0, ok, opts["screen"], opts["budget"], opts["ref_g"], reward=score, mode=mode, seed=seed,
                        std=bool(opts["std"]))
    if mode == "ppo":
        e = np.asarray(row_energy, dtype=np.float64)
        s_agn = float((np.asarray(adv, dtype=np.float64) ** 2 * e).sum())
        s_base = screen_base_sum(info["screens"], score, opts["ref_g"], "ppo", row_energy=e)
    else:
        s_agn = float((np.asarray(adv, dtype=np.float64) ** 2).sum())
        if opts["ref_ds"]:
            s_base = info["groups"] * (float(n_gen) / opts["ref_g"]) ** 2 * (opts["ref_g"] - 1)
        else:
            s_base = screen_base_sum(info["screens"], score, opts["ref_g"], "grpo")
    return adv, info, s_agn, s_base


def critic_row_subset(generated, multiple, seed=None):
    """The rows PPO's critic trains on: the indices of the generated rows (plan's info["generated"]) in batch order, cut to a
    multiple of `multiple` (mini-batches x the data-parallel size, x the micro-batch size with fixed micro-batches), since
    the workers split a batch into equal parts. The rows cut are drawn at random from `seed` (the trainer step; None: the
    last ones). Returns (indices, dropped). The count is the budget at every update where no group was limited by its
    sampled answers, so nothing is dropped there."""
    idx = np.flatnonzero(np.asarray(generated, dtype=bool))
    m = int(multiple)
    if m < 1:
        raise ValueError(f"critic_row_subset: multiple must be >= 1, got {multiple}")
    cut = len(idx) % m
    if cut and seed is None:
        idx = idx[:len(idx) - cut]
    elif cut:
        out = np.random.default_rng([int(seed) & 0xFFFFFFFF, 1130]).choice(len(idx), size=cut, replace=False)
        idx = np.delete(idx, out)
    if len(idx) == 0:
        raise ValueError(f"critic_row_subset: no generated rows left (of {len(np.flatnonzero(generated))}, multiple {m})")
    return idx, cut


def _seeded_groups(uids, ok, seed=None):
    """uid -> row indices of the ok rows, each prompt's rows in the order plan takes them (drawn from (seed, uid))."""
    groups = _groups_in_order(list(uids), np.asarray(ok, dtype=bool))
    if seed is not None:
        for u in groups:
            rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(str(u).encode())])
            rows = groups[u]
            groups[u] = [rows[i] for i in rng.permutation(len(rows))]
    return groups


def screen_rows(uids, ok, screen, seed=None):
    """The screen rows, as plan takes them: each prompt's first `screen` rows in the order drawn from (seed, uid), or all its
    rows when it has fewer. These are the answers the two-round sampler draws for every prompt. Padding rows (ok False) are
    left out. Returns the row indices, sorted."""
    rows = [i for rows_q in _seeded_groups(uids, ok, seed).values() for i in rows_q[:screen]]
    return np.asarray(sorted(rows), dtype=np.int64)


def screen_whiten_stats(raw, mask, rows):
    """The mean and the variance with which PPO's advantages are whitened. PPO whitens them over its batch (verl's GAE:
    masked_whiten over the response tokens). The base algorithm's batch holds G answers of every prompt, and the two-round
    sampler has the screen answers of every prompt, the same mix of prompts, so the two are taken over the screens' tokens.
    raw: per row and token, the advantage before whitening (the returns minus the values); mask: the response mask; rows:
    screen_rows. Returns (mean, variance) as verl's masked_mean and masked_var (unbiased) compute them."""
    a = np.asarray(raw, dtype=np.float64)
    m = np.zeros_like(a)
    idx = np.asarray(rows, dtype=np.int64)
    m[idx] = np.asarray(mask, dtype=np.float64)[idx]
    n = float(m.sum())
    if n < 2:
        raise ValueError(f"screen_whiten_stats: {n:.0f} screen tokens; at least 2 are needed")
    mean = float((a * m).sum() / (n + 1e-8))
    var = float(((a - mean) ** 2 * m).sum() / (n + 1e-8)) * n / (n - 1.0)
    return mean, var


def token_divisor_scale(lengths, uids, ok, screen, ref_g, seed=None):
    """A token-mean loss (DAPO's) divides by the tokens of the batch. Here the batch holds all n sampled answers of every prompt
    and plan's weights carry n / G, so the divisor would in effect be G / n times the tokens of all n answers. The divisor of
    the base algorithm is the tokens of G answers of every prompt. The two-round sampler estimates that from the screens,
    G / k times the tokens of each prompt's k screen answers. Returns, per row, the factor on plan's advantage (or PPO
    multiplier) that makes the loss
    divide by this estimate: (G / n_q) x N_all / N_screens, with n_q the rows of the row's prompt, N_all the tokens of every
    row of the batch as the loss counts them (lengths: per row, padding rows included) and N_screens the estimate. Its mean
    is about 1. Padding rows get 0."""
    lens = np.asarray(lengths, dtype=np.float64)
    groups = _seeded_groups(uids, ok, seed)
    n_scr = sum(ref_g / len(rows_q[:screen]) * float(lens[rows_q[:screen]].sum()) for rows_q in groups.values() if rows_q)
    if n_scr <= 0.0:
        raise ValueError("token_divisor_scale: the screens have no tokens")
    n_all = float(lens.sum())
    out = np.zeros(len(lens), dtype=np.float64)
    for rows_q in groups.values():
        out[rows_q] = ref_g / len(rows_q) * n_all / n_scr
    return out


# ---- The two-round sampler: Algorithms 1 to 3 as stated (option two_round=1) ---------------------------------------------


def key_fields(key):
    """verl's v1 trainer names an answer '{uid}_{session}_{index}': (uid, session, index)."""
    uid, session, index = str(key).rsplit("_", 2)
    return uid, int(session), int(index)


def two_round_plan(prompt_uids, keys, scores, screen=4, ref_g=8):
    """Lines 8 and 9 of Algorithms 1 and 2 (9 and 10 of Algorithm 3), on the first round's answers: the decided prompts D, the
    undecided ones U and their G_q.

    prompt_uids: the update's P prompts, in the order drawn. keys, scores: the first round's answers ('{uid}_{session}_{index}'
    with sessions 0 .. screen - 1 and one output per session, index 0) and their scores, the sum of the answer's rewards (under
    DAPO the shaped score R + R_len). An answer is right when its score is > 0. A prompt is decided when its `screen` answers
    are all right or all wrong, and undecided otherwise. Every undecided prompt gets G_q = ref_g + floor((ref_g - screen) |D| /
    |U|) (Equation (10)): no cap, and the sum of G_q over the prompts is at most P ref_g. A prompt whose screen lacks a session
    (a generation that failed) is neither decided nor undecided: it is listed under "failed" and gets no update.

    Returns a dict: prompts (the uids), decided_right, decided_wrong, undecided and failed (lists of uids, in the order of
    prompt_uids), g ({uid: G_q} of the undecided prompts), right ({uid: [is answer i of the screen right, i = 0 .. screen - 1]}
    of the judged prompts), screen and ref_g."""
    screen, ref_g = int(screen), int(ref_g)
    if not 2 <= screen < ref_g:
        raise ValueError(f"two_round_plan: needs 2 <= screen < ref_g, got screen {screen}, ref_g {ref_g}")
    prompts = [str(u) for u in prompt_uids]
    if len(set(prompts)) != len(prompts):
        raise ValueError("two_round_plan: a prompt uid is listed twice")
    keys, scores = list(keys), list(scores)
    if len(keys) != len(scores):
        raise ValueError(f"two_round_plan: {len(keys)} keys and {len(scores)} scores")
    got = {u: {} for u in prompts}
    for key, sc in zip(keys, scores):
        uid, session, index = key_fields(key)
        if uid not in got:
            raise ValueError(f"two_round_plan: answer {key} belongs to no prompt of this update")
        if index != 0:
            raise ValueError(f"two_round_plan: answer {key} is output {index} of its session; one output per answer is "
                             f"expected")
        if not 0 <= session < screen:
            raise ValueError(f"two_round_plan: the first round has sessions 0 to {screen - 1}, got {key}")
        if session in got[uid]:
            raise ValueError(f"two_round_plan: session {session} of prompt {uid} is listed twice")
        got[uid][session] = float(sc)
    out = {"prompts": prompts, "decided_right": [], "decided_wrong": [], "undecided": [], "failed": [], "g": {}, "right": {},
           "screen": screen, "ref_g": ref_g}
    for u in prompts:
        if len(got[u]) != screen:
            out["failed"].append(u)
            continue
        right = [got[u][i] > 0.0 for i in range(screen)]
        out["right"][u] = right
        if all(right):
            out["decided_right"].append(u)
        elif not any(right):
            out["decided_wrong"].append(u)
        else:
            out["undecided"].append(u)
    n_decided = len(out["decided_right"]) + len(out["decided_wrong"])
    if out["undecided"]:
        g_q = ref_g + ((ref_g - screen) * n_decided) // len(out["undecided"])
        out["g"] = {u: g_q for u in out["undecided"]}
    return out


def two_round_rows(keys, ok):
    """Per row of a batch: (uid, session) from its key. Rows with ok False (verl's no-op padding rows) get uid None and
    session -1. Returns (uids: object array, sessions: int array). A row that is not output 0 of its session is refused."""
    ok = np.asarray(ok, dtype=bool)
    keys = list(keys)
    if len(keys) != len(ok):
        raise ValueError(f"two_round_rows: {len(keys)} keys and {len(ok)} rows")
    uids = np.empty(len(keys), dtype=object)
    sessions = np.full(len(keys), -1, dtype=np.int64)
    for i in np.flatnonzero(ok):
        uid, session, index = key_fields(keys[i])
        if index != 0:
            raise ValueError(f"two_round_rows: row {i} ({keys[i]}) is output {index} of its session; one output per answer is "
                             f"expected")
        uids[i], sessions[i] = uid, session
    return uids, sessions


def _two_round_groups(uids, sessions, ok, plan):
    """uid -> the rows of the prompt, by session. Checks that the batch holds the answers the two rounds drew for the plan: each
    row belongs to a prompt of the plan and each (prompt, session) is in it once; a decided prompt has its screen (sessions 0 ..
    s - 1); an undecided prompt has its screen and second-round sessions below G_q (all of them unless a generation failed); a
    failed prompt has no second-round answer."""
    s = plan["screen"]
    groups = {u: [] for u in plan["prompts"]}
    seen = set()
    for i in np.flatnonzero(np.asarray(ok, dtype=bool)):
        u, sess = uids[i], int(sessions[i])
        if u not in groups:
            raise ValueError(f"two_round_update: row {i} belongs to prompt {u}, which is not one of this update's")
        if (u, sess) in seen:
            raise ValueError(f"two_round_update: session {sess} of prompt {u} is in the batch twice")
        seen.add((u, sess))
        groups[u].append(int(i))
    decided = set(plan["decided_right"]) | set(plan["decided_wrong"])
    for u, rows in groups.items():
        rows.sort(key=lambda i: int(sessions[i]))
        have = {int(sessions[i]) for i in rows}
        if u in decided and have != set(range(s)):
            raise ValueError(f"two_round_update: decided prompt {u} has sessions {sorted(have)}, not its screen 0 to {s - 1}")
        if u in plan["g"] and not set(range(s)) <= have <= set(range(plan["g"][u])):
            raise ValueError(f"two_round_update: undecided prompt {u} has sessions {sorted(have)}; expected its screen and "
                             f"sessions below G_q = {plan['g'][u]}")
        if u in plan["failed"] and not have <= set(range(s)):
            raise ValueError(f"two_round_update: prompt {u}, whose screen failed, has second-round sessions {sorted(have)}")
    return groups


def two_round_screen_rows(uids, sessions, ok, plan):
    """The rows of the screens (sessions 0 .. s - 1) of the prompts the screen judged, decided or undecided: the first round's
    answers. PPO's whitening after the switch (Algorithm 2) and DAPO's token count (Algorithm 3) are taken over them. Sorted."""
    groups = _two_round_groups(uids, sessions, ok, plan)
    s = plan["screen"]
    rows = [i for u in plan["right"] for i in groups[u] if sessions[i] < s]
    return np.asarray(sorted(rows), dtype=np.int64)


def two_round_update(uids, sessions, score, ok, plan, mode="grpo", std=False, std_eps=1e-6, row_energy=None):
    """One update of AGN with the two-round sampler, on a batch that holds exactly the answers the two rounds drew for `plan`
    (two_round_plan of the first round; checked): the advantages and the two sums of Algorithms 1 to 3.

    uids, sessions: two_round_rows of the batch's keys. score: per row, the sum of the answer's rewards (under DAPO the shaped
    score). ok: False for verl's padding rows. mode: "grpo" (Dr. GRPO; DAPO with std) or "ppo". row_energy (PPO only): per
    row, the sum over its tokens of the squared advantage after PPO's whitening over the screens, before AGN's weight.

    The screen of the batch must judge as the plan did (the same rewards). An undecided prompt q with n_q answers (G_q unless a
    generation failed) gets, under Dr. GRPO, the advantages (G - 1) / (n_q - 1) (R_i - mean of its R) (Algorithm 1, line 12);
    under DAPO (std) the centred rewards are first divided by their standard deviation (ddof 1) plus std_eps, as verl's GRPO
    advantage (Algorithm 3, line 13); under PPO its rows get the multiplier G / n_q on PPO's own advantages (Algorithm 2,
    line 13). Every other row gets 0.

    Returns (adv, info, s_agn, s_base). adv: per row, the advantage (grpo) or the multiplier (ppo). s_agn: the sum of AGN's
    squared advantages (PPO: multiplier^2 x the row's energy). s_base: Dr. GRPO, (G - 1) / (s - 1) sum_q sum_{i <= s}
    (R_qi - mean of q's screen)^2 over the judged prompts' screens (Algorithm 1, line 18); PPO, G / s times the screens'
    energies (Algorithm 2, line 19); DAPO, P (G - 1), P the prompts of the update (Algorithm 3, line 19). info: groups (P),
    decided, decided_right, decided_wrong, live (|U|), failed, short (undecided prompts with fewer answers than G_q), g_live
    (the G_q), answers (the batch's answers), budget_used (the sum of G_q over the judged prompts) and rows_kept (rows with a
    gradient)."""
    if mode not in ("grpo", "ppo"):
        raise ValueError(f"two_round_update: mode must be 'grpo' or 'ppo', got {mode!r}")
    if std and mode == "ppo":
        raise ValueError("two_round_update: std is for the grpo mode (DAPO)")
    s, G = int(plan["screen"]), int(plan["ref_g"])
    score = np.asarray(score, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    groups = _two_round_groups(uids, sessions, ok, plan)
    for u, right in plan["right"].items():
        got = [bool(score[i] > 0.0) for i in groups[u] if sessions[i] < s]
        if got != list(right):
            raise ValueError(f"two_round_update: the screen of prompt {u} in the batch ({got}) is not the one sampled "
                             f"({right})")
    adv = np.zeros(len(score), dtype=np.float64)
    info = {"groups": len(plan["prompts"]), "decided_right": len(plan["decided_right"]),
            "decided_wrong": len(plan["decided_wrong"]), "live": len(plan["undecided"]), "failed": len(plan["failed"]),
            "short": 0, "g_live": [plan["g"][u] for u in plan["undecided"]], "answers": int(ok.sum()), "rows_kept": 0}
    info["decided"] = info["decided_right"] + info["decided_wrong"]
    info["budget_used"] = s * info["decided"] + sum(info["g_live"])
    for u in plan["undecided"]:
        rows = groups[u]
        n = len(rows)
        if n < plan["g"][u]:
            info["short"] += 1
        if n < 2:
            continue
        if mode == "ppo":
            adv[rows] = G / n
        else:
            r = score[rows]
            c = r - r.mean()
            if std:
                c = c / (float(r.std(ddof=1)) + std_eps)
            adv[rows] = (G - 1) / (n - 1) * c
        info["rows_kept"] += n
    judged = [groups[u] for u in plan["right"]]
    if mode == "ppo":
        if row_energy is None:
            raise ValueError("two_round_update: PPO needs row_energy")
        e = np.asarray(row_energy, dtype=np.float64)
        s_agn = float((adv ** 2 * e).sum())
        s_base = float(sum(G / s * e[[i for i in rows if sessions[i] < s]].sum() for rows in judged))
    else:
        s_agn = float((adv ** 2).sum())
        if std:
            s_base = float(len(plan["prompts"]) * (G - 1))
        else:
            s_base = 0.0
            for rows in judged:
                r = score[[i for i in rows if sessions[i] < s]]
                s_base += (G - 1) / (s - 1) * float(((r - r.mean()) ** 2).sum())
    return adv, info, s_agn, s_base


def two_round_token_scale(lengths, ok, screen_rows, screen, ref_g):
    """DAPO's token-mean loss divides by the batch's response tokens, N_batch. Algorithm 3 divides by N_tok = G / s times the
    screens' tokens (line 14 and its note). Returns N_batch / N_tok: the trainer multiplies the advantages by it, so that the
    loss divides by N_tok (a positive factor on the advantage scales the clipped objective by the same factor). lengths: per
    row, the response tokens as the loss counts them; ok: False for verl's padding rows (which have none); screen_rows:
    two_round_screen_rows."""
    lens = np.asarray(lengths, dtype=np.float64)
    n_batch = float(lens[np.asarray(ok, dtype=bool)].sum())
    n_tok = float(ref_g) / float(screen) * float(lens[np.asarray(screen_rows, dtype=np.int64)].sum())
    if n_tok <= 0.0:
        raise ValueError("two_round_token_scale: the screens have no tokens")
    return n_batch / n_tok


def parse_feed_opts(text):
    """GRPO_AG_LR_MULT_FEED: '<n / G>' or '1,two_round=1' -> {"scale", "two_round"}. two_round=1: a run before (or beside) an
    AGN stage of the two-round sampler. Its sums are the algorithms' own (scale 1), and under DAPO the base sum is P (G - 1)
    (Algorithm 3, line 19)."""
    form = "'<n / G>' or '1,two_round=1'"
    head, _, rest = (text or "").replace(" ", "").partition(",")
    try:
        scale = float(head)
    except ValueError:
        raise ValueError(f"GRPO_AG_LR_MULT_FEED must be {form}, got {text!r}") from None
    if rest not in ("", "two_round=0", "two_round=1") or not (np.isfinite(scale) and scale > 0.0):
        raise ValueError(f"GRPO_AG_LR_MULT_FEED must be {form}, got {text!r}")
    if rest == "two_round=1" and scale != 1.0:
        raise ValueError(f"GRPO_AG_LR_MULT_FEED: the two-round sampler's sums are the algorithms' own (scale 1), got {text!r}")
    return {"scale": scale, "two_round": rest == "two_round=1"}


def parse_feed(text):
    """GRPO_AG_LR_MULT_FEED: '<n / G>' -> the scale n / G (a number > 0). The emulation's form (parse_feed_opts also reads the
    two-round sampler's)."""
    try:
        scale = float((text or "").replace(" ", ""))
    except ValueError:
        raise ValueError(f"GRPO_AG_LR_MULT_FEED must be '<n / G>', a number, got {text!r}") from None
    if not scale > 0.0:
        raise ValueError(f"GRPO_AG_LR_MULT_FEED must be '<n / G>', a number > 0, got {text!r}")
    return scale


def feed_energy(e_row, scale):
    """The base stage's sum for the EMAs (PPO and DAPO). The base stage trains G answers per prompt. The AGN stage samples n per
    prompt and weights the base algorithm's rows by n / G, so in the AGN stage's units the base stage's update has the sum
    (n / G)^2 x the sum of its rows' energies: scale = n / G. e_row: per row, the squared advantage (DAPO: one advantage per
    row) or the sum over its tokens of the squared advantage (PPO). The base stage feeds the same value to both
    EMAs (factor 1), so the AGN stage continues them over the same steps as AdamW's second moment."""
    return float(scale) ** 2 * float(np.asarray(e_row, dtype=np.float64).sum())


def noise_ema(state, s_ag, s_ref, beta2=0.999):
    """The second-moment correction. AdamW's second moment is the beta_2-EMA of the squared gradient, so AGN's over the base
    algorithm's is the ratio of the beta_2-EMAs of the two sums (the per-row gradient energies cancel, and so do the bias
    corrections, both EMAs having run over the same steps). state: (ema_agn, ema_base), or None at the first update. Returns
    ((ema_agn, ema_base), variance ratio, factor = its square root); (..., 1, 1) while the base EMA is 0."""
    e_ag, e_ref = state if state is not None else (0.0, 0.0)
    e_ag = beta2 * e_ag + (1.0 - beta2) * float(s_ag)
    e_ref = beta2 * e_ref + (1.0 - beta2) * float(s_ref)
    if e_ref <= 0.0:
        return (e_ag, e_ref), 1.0, 1.0
    ratio = e_ag / e_ref
    return (e_ag, e_ref), ratio, float(np.sqrt(ratio))


def read_lr_mult_file(path):
    """The trainer's factor file: (step, factor, ema_agn, ema_base), the EMAs None when the file has the form "<step> <factor>";
    None when the file is missing or unreadable. The trainer writes "<step> <factor> <ema_agn> <ema_base> ema" at every update
    (followed by "units=<u>" when its sums are not in EMULATION_UNITS) and a resumed run continues its EMAs from it
    (LrMultAdamW reads the first two fields)."""
    try:
        with open(path) as f:
            parts = f.read().split()
        step, factor = int(parts[0]), float(parts[1])
        if len(parts) >= 4:
            return step, factor, float(parts[2]), float(parts[3])
        return step, factor, None, None
    except (OSError, ValueError, IndexError):
        return None


# The units of the EMAs of the second-moment correction (part 3 of the module's docstring), as n / G: the emulation's sums are
# (n / G)^2 times the algorithms' sums (its weights carry n / G). The release's emulation samples n = 32 answers per prompt
# with G = 8, and a factor file that names no units holds sums in these units. The two-round sampler's units are 1.
EMULATION_UNITS = 4.0


def read_lr_mult_units(path):
    """The units (n / G) of the EMAs in the trainer's factor file: its "units=<u>" field, or EMULATION_UNITS when it has none.
    Raises ValueError on a units field that is not a number > 0 and OSError when the file cannot be read."""
    with open(path) as f:
        parts = f.read().split()
    for part in parts[4:]:
        if part.startswith("units="):
            try:
                units = float(part[len("units="):])
            except ValueError:
                units = 0.0
            if not (np.isfinite(units) and units > 0.0):
                raise ValueError(f"{path}: bad units field {part!r}")
            return units
    return EMULATION_UNITS


def ema_units_factor(file_units, run_units):
    """The factor that converts EMAs of sums in `file_units` to `run_units` (both n / G): (run_units / file_units)^2. A run of
    the two-round sampler (units 1) that continues a base stage of the emulation (units 4) multiplies its EMAs by 1/16."""
    return (float(run_units) / float(file_units)) ** 2


TRIGGER_DEFAULTS = {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0, "half": 0, "lr": 0.0, "ref_lr": 0.0}


def parse_trigger(spec, defaults=None):
    """'entropy' or 'entropy:frac=0.05,window=20,ema=0.1,warm=3' -> dict over `defaults` (TRIGGER_DEFAULTS if None; window,
    warm and force are ints). Another kind or an unknown key is refused. force=N is for tests only: the detector fires at step
    N whatever the entropy, so a short run reaches the switch. half=1 adds the half-window test (the module's docstring); 0,
    the default, leaves the window test alone. lr=<this run's learning rate>,ref_lr=<the rate `window` and `ema` are stated
    for> make the LR-scaled detector (the module's docstring): the two go together and need half=1."""
    kind, _, rest = (spec or "").strip().partition(":")
    if kind != "entropy":
        raise ValueError(f"trigger must be 'entropy[:k=v,...]', got {spec!r}")
    out = dict(TRIGGER_DEFAULTS if defaults is None else defaults)
    for part in rest.replace(" ", "").split(","):
        if not part:
            continue
        k, sep, v = part.partition("=")
        if not sep or k not in out:
            raise ValueError(f"trigger option must be one of {sorted(out)} as k=v, got {part!r}")
        out[k] = float(v)
    for k in ("window", "warm", "force"):
        out[k] = int(out[k])
    if out["half"] not in (0, 1):
        raise ValueError(f"trigger option half must be 0 or 1, got {out['half']!r}")
    out["half"] = int(out["half"])
    if not (0 < out["frac"] < 1 and 0 < out["ema"] <= 1 and out["window"] >= 1 and out["warm"] >= 1 and out["force"] >= 0):
        raise ValueError(f"bad trigger options {out}")
    lr, ref_lr = out.get("lr", 0.0), out.get("ref_lr", 0.0)
    if not (np.isfinite(lr) and np.isfinite(ref_lr) and lr >= 0 and ref_lr >= 0) or (lr > 0) != (ref_lr > 0):
        raise ValueError(f"trigger options lr and ref_lr go together, each a learning rate > 0, got lr={lr!r}, "
                         f"ref_lr={ref_lr!r}")
    if ref_lr > 0:
        if out["half"] != 1:
            raise ValueError("the LR-scaled detector (trigger options lr and ref_lr) is the window test and the half-window "
                             "test at the same step: it needs half=1")
        trigger_window_and_weight(out)          # refuses a rate at which the window or the weight leaves its range
    return out


def trigger_window_and_weight(opts):
    """The detector's window (in updates) and the weight of its EMA. Without ref_lr: the options' `window` and `ema`. With
    ref_lr > 0 (the LR-scaled detector, the module's docstring): s = ref_lr / lr, the window round(window s) and the weight
    ema / s, so that both are counted in learning rate spent. Raises ValueError when the window falls below 1 update or the
    weight above 1 (a learning rate above ref_lr / ema)."""
    window, weight = int(opts["window"]), float(opts["ema"])
    ref_lr = float(opts.get("ref_lr", 0.0) or 0.0)
    if ref_lr <= 0.0:
        return window, weight
    lr = float(opts.get("lr", 0.0) or 0.0)
    if lr <= 0.0:
        raise ValueError("the LR-scaled detector (ref_lr) needs lr, the run's learning rate")
    s = ref_lr / lr
    window_s, weight_s = int(round(window * s)), weight / s
    if window_s < 1 or not (0.0 < weight_s <= 1.0):
        raise ValueError(f"the LR-scaled detector: at lr={lr:g} (ref_lr={ref_lr:g}) the window would be {window_s} updates "
                         f"and the weight {weight_s:g}; it needs a window of at least 1 update and a weight of at most 1")
    return window_s, weight_s


def check_trigger_rate(opts, optim_lr, scheduler="constant", warmup_steps=0, warmup_ratio=0.0):
    """The LR-scaled detector counts its window and its smoothing in learning rate spent, at one constant rate: its lr must be
    the optimizer's learning rate, on a constant schedule without warm-up. Raises ValueError otherwise. Does nothing without
    ref_lr. The trainer calls it with the actor's optimizer settings when it makes the detector."""
    if float(opts.get("ref_lr", 0.0) or 0.0) <= 0.0:
        return
    lr, optim_lr = float(opts["lr"]), float(optim_lr)
    if not abs(lr - optim_lr) <= 1e-9 * max(abs(lr), abs(optim_lr)):
        raise ValueError(f"the LR-scaled detector: its lr={lr:g} is not the optimizer's learning rate {optim_lr:g}")
    steps = -1 if warmup_steps is None else int(warmup_steps)
    ratio = 0.0 if warmup_ratio is None else float(warmup_ratio)
    if str(scheduler) != "constant" or steps > 0 or ratio > 0.0:
        raise ValueError(f"the LR-scaled detector needs a constant learning rate without warm-up, got the schedule "
                         f"{scheduler!r} with lr_warmup_steps={warmup_steps!r} and lr_warmup_steps_ratio={warmup_ratio!r}")


class EntropyTrigger:
    """The plateau detector. update(step, h) with this step's per-token entropy returns (fired, info). Steps are consecutive (one
    call per trainer step); a step not later than the last one is ignored (the current state is returned). to_text and
    from_text carry the state across a resume (the trainer keeps it in GRPO_AG_TRIGGER_FILE). With half=1 the window test and
    the half-window test must hold at the same step (the module's docstring), and the state keeps (step, H_t, h_t) of every
    step (series), so that roll_back can return it exactly to an older step. `window` and `weight` are the window and the
    EMA's weight in use: the options' own, or with ref_lr those of the run's learning rate (trigger_window_and_weight)."""

    def __init__(self, opts):
        self.o = dict(opts)
        self.window, self.weight = trigger_window_and_weight(self.o)
        self.first = []          # the first `warm` values; h0 = their mean
        self.h0 = None
        self.ema = None
        self.hist = []           # (step, ema) for the last window + 1 steps
        self.fired_step = None
        self.last_step = None
        self.last_info = {}
        self.series = []         # (step, H_t, h_t) of every step (half-window test only)

    @property
    def fired(self):
        return self.fired_step is not None

    @property
    def uses_half(self):
        return int(self.o.get("half", 0)) == 1

    @property
    def lr_scaled(self):
        return float(self.o.get("ref_lr", 0.0) or 0.0) > 0.0

    @property
    def zeta(self):
        """The half-window test's share, sqrt(frac) / (1 + sqrt(frac)) (the module's docstring)."""
        r = float(np.sqrt(self.o["frac"]))
        return r / (1.0 + r)

    def ema_at(self, step):
        """h at `step` from the series, or None if the series has no such step (half-window test only)."""
        for s, _, e in reversed(self.series):
            if s == step:
                return e
            if s < step:
                break
        return None

    def roll_back(self, last):
        """A resume from the checkpoint of step `last` (half-window test only): the state becomes the one it had after step
        `last`, rebuilt from the series. A firing after `last` is cleared, so the detector decides again."""
        if not self.uses_half:
            raise ValueError("EntropyTrigger.roll_back needs half=1, whose state keeps every step")
        last = int(last)
        if self.last_step is None or self.last_step <= last:
            return
        kept = [r for r in self.series if r[0] <= last]
        w = self.window
        self.series = kept
        self.first = [h for _, h, _ in kept[: self.o["warm"]]]
        self.h0 = float(np.mean(self.first)) if self.first else None
        self.ema = kept[-1][2] if kept else None
        self.hist = [(s, e) for s, _, e in kept[-(w + 1):]]
        self.last_step = last if kept else None
        if self.fired_step is not None and self.fired_step > last:
            self.fired_step = None
        self.last_info = {}

    def update(self, step, h):
        step, h = int(step), float(h)
        if self.last_step is not None and step <= self.last_step:
            return self.fired, dict(self.last_info)
        self.last_step = step
        if len(self.first) < self.o["warm"]:
            self.first.append(h)
            self.h0 = float(np.mean(self.first))
        a = self.weight
        self.ema = h if self.ema is None else (1.0 - a) * self.ema + a * h
        self.hist.append((step, self.ema))
        w = self.window
        self.hist = self.hist[-(w + 1):]
        consumed = self.h0 - self.ema
        drop = self.hist[0][1] - self.ema if len(self.hist) == w + 1 else float("nan")
        share = drop / consumed if (consumed > 0 and drop == drop) else float("nan")
        ok = drop == drop and drop < self.o["frac"] * consumed
        if self.uses_half:
            # the half-window test: the EMA at step floor(t/2) against the EMA now, at the same step as the window test
            self.series.append((step, h, self.ema))
            e_half = self.ema_at(step // 2)
            half_drop = e_half - self.ema if e_half is not None else float("nan")
            half_share = half_drop / consumed if (consumed > 0 and half_drop == half_drop) else float("nan")
            ok = ok and half_drop == half_drop and half_drop < self.zeta * consumed
        if self.fired_step is None and ok:
            self.fired_step = step
        if self.fired_step is None and self.o.get("force", 0) and step >= self.o["force"]:
            self.fired_step = step          # forced (tests only)
        self.last_info = {"h": h, "ema": self.ema, "h0": self.h0, "consumed": consumed, "window_drop": drop,
                          "window_share": share, "fired_step": self.fired_step}
        if self.uses_half:
            self.last_info.update({"half_drop": half_drop, "half_share": half_share})
        return self.fired, dict(self.last_info)

    def to_text(self):
        opts = dict(self.o)
        if not self.uses_half:
            opts.pop("half", None)       # without the half-window test the file is the window test's, as before
        if not self.lr_scaled:
            opts.pop("lr", None)         # without the LR scaling the file is as before
            opts.pop("ref_lr", None)
        d = {"opts": opts, "first": self.first, "h0": self.h0, "ema": self.ema, "hist": self.hist,
             "fired_step": self.fired_step, "last_step": self.last_step}
        if self.uses_half:
            d["series"] = self.series
        return json.dumps(d)

    @classmethod
    def from_text(cls, text, opts=None):
        d = json.loads(text)
        t = cls(opts if opts is not None else d["opts"])
        was_opts = {**TRIGGER_DEFAULTS, **d.get("opts", {})}
        if opts is not None and d.get("last_step") is not None and (t.lr_scaled or float(was_opts.get("ref_lr") or 0.0) > 0.0):
            # the LR-scaled detector: a state with steps was written with a window and a weight, and the detector that
            # continues it must use the same (without the scaling on either side nothing is checked, as before)
            was = trigger_window_and_weight(was_opts)
            if was != (t.window, t.weight):
                raise ValueError(f"EntropyTrigger: this state file was written with the window {was[0]} and the weight "
                                 f"{was[1]:g}; the options now give {t.window} and {t.weight:g}. A run keeps its detector")
        t.first, t.h0, t.ema = list(d["first"]), d["h0"], d["ema"]
        t.hist = [(int(s), float(e)) for s, e in d["hist"]]
        t.fired_step, t.last_step = d["fired_step"], d["last_step"]
        if t.uses_half:
            if "series" in d:
                t.series = [(int(s), float(h), float(e)) for s, h, e in d["series"]]
            elif t.last_step is not None:
                raise ValueError("EntropyTrigger: half=1 needs the entropy and EMA of every step, and this state file has "
                                 "none (it was written without the half-window test). Continue such a run with half=0")
        return t


# ---- The matched cut (see the module's docstring) ------------------------------------------------------------------------


def _schedule_line(path, n, line):
    parts = line.split()
    if len(parts) == 2:
        try:
            return int(parts[0]), float(parts[1])
        except ValueError:
            pass
    raise ValueError(f"{path}, line {n}: expected '<step> <factor>', got {line!r}")


def read_lr_schedule(path):
    """The matched cut's schedule: a text file with one "<step> <factor>" per line (blank lines and lines starting with # are
    skipped), factor = sqrt(b_t) of the AGN run (examples/agn/matched_cut.py writes it). Returns {step: factor}. Raises
    ValueError on a malformed line, a step listed twice, a factor that is not a finite number > 0, or a file with no step, and
    OSError when the file cannot be read."""
    sched = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            step, factor = _schedule_line(path, n, line)
            if step in sched:
                raise ValueError(f"{path}, line {n}: step {step} is listed twice")
            if not (np.isfinite(factor) and factor > 0.0):
                raise ValueError(f"{path}, line {n}: factor {line.split()[1]} is not a finite number > 0")
            sched[step] = factor
    if not sched:
        raise ValueError(f"{path}: no '<step> <factor>' line")
    return sched


def lr_schedule_factor(sched, step):
    """The schedule's factor for `step`. A step the schedule does not hold raises ValueError, so the run never falls back to
    another factor."""
    if step not in sched:
        raise ValueError(f"the matched cut's schedule holds steps {min(sched)}-{max(sched)} ({len(sched)} steps) and has no "
                         f"factor for step {step}")
    return float(sched[step])


def matched_cut_factor(sched, step, fired_step):
    """The matched cut's learning-rate factor at `step`: 1 up to and including the detector's fire step, then the schedule's
    factor of the step. The schedule must start at the step after the fire step: it comes from the AGN run that continued the
    same base stage, and that run switched there."""
    if fired_step is None or step <= fired_step:
        return 1.0
    if min(sched) != fired_step + 1:
        raise ValueError(f"the matched cut's schedule starts at step {min(sched)}, but this run's detector fired at step "
                         f"{fired_step}: the schedule must come from the AGN run that continued this run's base stage")
    return lr_schedule_factor(sched, step)
