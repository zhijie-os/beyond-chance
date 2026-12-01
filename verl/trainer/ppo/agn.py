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

2. The answer reallocation (plan). A prompt's first `screen` answers are its screen. A prompt whose screen answers are all
   right or all wrong is decided and stops at `screen` answers. The undecided prompts share the rest of the budget evenly
   (the first ones in batch order get one more), so an undecided prompt q has G_q answers. Under Dr. GRPO and DAPO the
   advantages of q are computed over its G_q answers and multiplied by (G - 1) / (G_q - 1), and a decided prompt's are 0.
   Under PPO the critic's per-token advantages are kept. Those of q are multiplied by G / G_q, and a decided prompt's answers
   leave the actor's loss. The critic trains on the answers AGN draws: the screens of the decided prompts and the G_q
   answers of the undecided ones (critic_row_subset).

3. The second-moment correction. AdamW divides its step by the square root of its second-moment estimate, which follows
   the noise of the gradient. AGN lowers that noise, so without a correction the step would grow. The trainer keeps the
   beta_2-EMAs of two sums of squared advantages on each batch: S^AGN, of AGN's update, and S^base, of the update the base
   algorithm makes (agn_update). The learning rate of the step is multiplied by sqrt(EMA(S^AGN) / EMA(S^base))
   (noise_ema; the optimizer is verl.trainer.ppo.refnorm_adamw.LrMultAdamW). Before the switch both EMAs take the base
   algorithm's sum, so the factor is 1.

The emulation of AGN's sampler. A sampler that stops a decided prompt at its screen needs two rounds of generation. Our runs
emulate it instead: after the switch every prompt has n = 32 answers sampled (rollout.n=32), and the update uses only the
answers AGN would have drawn. The answers of a prompt are independent draws, so this update has the same distribution as
that of the two-round sampler. Three consequences:
  * each prompt's answers are taken in a random order, drawn from the step and the prompt, before the screen looks at them,
    because verl hands the batch to the trainer sorted by length;
  * the loss averages over all n answers of the batch, so each weight above is multiplied by n / G, which gives every prompt
    the weight it has in the base algorithm (exactly under Dr. GRPO's and PPO's loss, which divides by the number of
    answers; on average under DAPO's token-mean loss, which divides by the number of tokens);
  * G_q is at most n, the answers a prompt has.
Under Dr. GRPO the base algorithm before the switch is emulated the same way (plan with fixed_g=G): each prompt has 32
answers sampled and its first G, in the random order, are trained at weight n / G. The entropy H_t is then measured on all
32 answers. Under PPO and DAPO the base algorithm runs with its own G answers per prompt up to the fire step, and AGN resumes
from that checkpoint with 32 (examples/agn/README.md).
"""

import json
import zlib

import numpy as np

# The options of GRPO_ADAPTIVE_G. std=1 keeps DAPO's per-group standard-deviation normalisation of the advantages, and
# ref_ds=1 takes S^base from the batch DAPO itself trains on (ds_reference_energy). Both are for DAPO only.
SPEC_DEFAULTS = {"screen": 4, "budget": 512, "ref_g": 8, "std": 0, "ref_ds": 0}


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
    if out["screen"] < 1 or out["ref_g"] < 2 or out["budget"] < 1 or out["std"] not in (0, 1) or out["ref_ds"] not in (0, 1):
        raise ValueError(f"bad AGN options {out}")
    if out["ref_ds"] and not out["std"]:
        raise ValueError("AGN: ref_ds=1 is DAPO's reference and needs std=1")
    return out


def _groups_in_order(uids, ok):
    """uid -> row indices (in batch order) of the ok rows."""
    rows = {}
    for i, (u, o) in enumerate(zip(uids, ok)):
        if o:
            rows.setdefault(u, []).append(i)
    return rows


def plan(uids, correct, ok, screen=4, budget=512, ref_g=8, fixed_g=None, reward=None, mode="grpo", seed=None, std=False,
         std_eps=1e-6):
    """AGN's update on one batch that holds n sampled answers per prompt (the emulation, see the module's docstring).

    uids: the prompt (group) of each row. correct: per row, right (> 0.5) or not; the screen judges a prompt by it. ok: False
    for padding rows, which are ignored. reward: per row, the reward the advantages are centred on (None: `correct` as 0 / 1).
    Under DAPO it is the shaped reward with the overlong penalty and `correct` is reward > 0. seed: the trainer step; each
    group's rows are taken in a random order drawn from (seed, uid). None keeps the batch order.

    The rule. A group with fewer rows than the screen is skipped (short). A group whose first `screen` rows are all right or
    all wrong is decided: every row gets 0 and the group is charged `screen` answers. The other groups are undecided. They
    share budget - screen x (number decided) evenly, the first r in batch order one more, and each keeps its first G_q rows,
    G_q = min(its share, its rows), at least 2. With fixed_g set, every group keeps its first fixed_g rows instead (the base
    algorithm on n sampled answers: the warm rule).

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
    every row of a short group; with fixed_g, each group's first fixed_g rows).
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
            "false_stops": 0, "short": 0, "g_live": [], "budget_used": 0, "rows_kept": 0}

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

    if fixed_g is not None:
        for rows_q in groups.values():
            if len(rows_q) < 2:
                info["short"] += 1
                gen[rows_q] = True
                continue
            write(rows_q[:fixed_g], len(rows_q))
            gen[rows_q[:fixed_g]] = True
            info["budget_used"] += min(fixed_g, len(rows_q))
        info["live"] = info["groups"] - info["short"]
        info["generated"] = gen
        return adv, keep, info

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


def agn_update(uids, score, ok, opts, on, seed, mode, n_gen, row_energy=None):
    """One update: AGN's advantages (or PPO multipliers) and the two sums of the second-moment correction.

    score: per row, the sequence reward (a row is right when it is > 0). opts: parse_spec's dict. on: AGN is on (the step after
    the fire step and later); off, the warm rule trains every group's first ref_g rows (Dr. GRPO before the switch). seed: the
    trainer step. mode: "grpo" or "ppo". n_gen: rollout.n, for ds_reference_energy. row_energy (PPO only): per row, the sum
    over its tokens of the squared advantage, before the multipliers.

    S^base is the sum of the warm rule on the same batch and the same row order: the base algorithm's update. With ref_ds it is
    the sum of the batch DAPO trains on (ds_reference_energy). On a warm step S^AGN = S^base. Returns (adv, info, s_agn, s_base),
    info as plan's, with ref_ds_groups and ref_ds_mixed under ref_ds."""
    score = np.asarray(score, dtype=np.float64)
    fixed_g = None if on else opts["ref_g"]
    adv, _, info = plan(uids, score > 0, ok, opts["screen"], opts["budget"], opts["ref_g"], fixed_g=fixed_g, reward=score,
                        mode=mode, seed=seed, std=bool(opts["std"]))
    if fixed_g is not None:
        adv_ref = adv
    else:
        adv_ref, _, _ = plan(uids, score > 0, ok, opts["screen"], opts["budget"], opts["ref_g"], fixed_g=opts["ref_g"],
                             reward=score, mode=mode, seed=seed, std=bool(opts["std"]))
    if mode == "ppo":
        s_agn, s_base = ppo_energies(adv, adv_ref, row_energy)
    else:
        s_agn = float((np.asarray(adv, dtype=np.float64) ** 2).sum())
        s_base = float((np.asarray(adv_ref, dtype=np.float64) ** 2).sum())
        if opts["ref_ds"]:
            s_base, n_ds, n_mixed_ds = ds_reference_energy(adv_ref, uids, ok, ref_g=opts["ref_g"], n_gen=n_gen)
            if fixed_g is not None:
                s_agn = s_base
            info["ref_ds_groups"], info["ref_ds_mixed"] = n_ds, n_mixed_ds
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


def ppo_energies(mult_ag, mult_ref, row_energy):
    """The two sums under PPO. AGN multiplies each row's per-token advantages by a multiplier, so a gradient's noise variance is
    the sum over rows of multiplier^2 x the row's own energy (the sum over its tokens of the squared advantage, before the
    multipliers) x the per-row gradient energy, and the last factor cancels in the ratio. mult_ag: AGN's multipliers;
    mult_ref: the warm rule's; row_energy: per row. Returns (s_agn, s_base)."""
    m_ag = np.asarray(mult_ag, dtype=np.float64)
    m_ref = np.asarray(mult_ref, dtype=np.float64)
    e = np.asarray(row_energy, dtype=np.float64)
    if not (m_ag.shape == m_ref.shape == e.shape):
        raise ValueError(f"ppo_energies: shapes differ {m_ag.shape} {m_ref.shape} {e.shape}")
    return float((m_ag ** 2 * e).sum()), float((m_ref ** 2 * e).sum())


def ds_reference_energy(adv_ref, uids, ok, ref_g=8, n_gen=None):
    """S^base for DAPO. DAPO's dynamic sampling replaces each decided group with a new prompt until the batch holds its number of
    groups, all mixed, so its sum of squared advantages is n_groups x the sum of one mixed group. adv_ref is the warm rule's on
    this batch (plan fixed_g=ref_g, with std): the estimate is the mean sum of the groups mixed in their first ref_g rows,
    times the number of groups. Under the std normalisation every mixed group has the sum m^2 (ref_g - 1) sd^2 / (sd + eps)^2,
    m = n_gen / ref_g, so the estimate is that constant to within eps. With no mixed group in the batch the constant
    n_groups m^2 (ref_g - 1) is used (needs n_gen). Returns (s_base, n_groups, n_mixed)."""
    a = np.asarray(adv_ref, dtype=np.float64)
    groups = _groups_in_order(list(uids), np.asarray(ok, dtype=bool))
    e = [float((a[rows] ** 2).sum()) for rows in groups.values()]
    n_groups = len(e)
    mixed = [x for x in e if x > 0.0]
    if mixed:
        return n_groups * float(np.mean(mixed)), n_groups, len(mixed)
    if n_gen is None:
        raise ValueError("ds_reference_energy: no mixed group in the batch and no n_gen for the constant")
    m = float(n_gen) / float(ref_g)
    return n_groups * m * m * (ref_g - 1), n_groups, 0


def feed_energy(e_row, scale):
    """The base stage's sum for the EMAs (PPO and DAPO). The base stage trains G answers per prompt. The AGN stage samples n per
    prompt and weights the base algorithm's rows by n / G, so in the AGN stage's units the base stage's update has the sum
    (n / G)^2 x the sum of its rows' energies: scale = n / G. e_row: per row, the squared advantage (DAPO: one advantage per
    row) or the sum over tokens of the squared advantage (PPO, as ppo_energies). The base stage feeds the same value to both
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
    and a resumed run continues its EMAs from it (LrMultAdamW reads the first two fields)."""
    try:
        with open(path) as f:
            parts = f.read().split()
        step, factor = int(parts[0]), float(parts[1])
        if len(parts) >= 4:
            return step, factor, float(parts[2]), float(parts[3])
        return step, factor, None, None
    except (OSError, ValueError, IndexError):
        return None


TRIGGER_DEFAULTS = {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0}


def parse_trigger(spec, defaults=None):
    """'entropy' or 'entropy:frac=0.05,window=20,ema=0.1,warm=3' -> dict over `defaults` (TRIGGER_DEFAULTS if None; window,
    warm and force are ints). Another kind or an unknown key is refused. force=N is for tests only: the detector fires at step
    N whatever the entropy, so a short run reaches the switch."""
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
    if not (0 < out["frac"] < 1 and 0 < out["ema"] <= 1 and out["window"] >= 1 and out["warm"] >= 1 and out["force"] >= 0):
        raise ValueError(f"bad trigger options {out}")
    return out


class EntropyTrigger:
    """The plateau detector. update(step, h) with this step's per-token entropy returns (fired, info). Steps are consecutive (one
    call per trainer step); a step not later than the last one is ignored (the current state is returned). to_text and
    from_text carry the state across a resume (the trainer keeps it in GRPO_AG_TRIGGER_FILE)."""

    def __init__(self, opts):
        self.o = dict(opts)
        self.first = []          # the first `warm` values; h0 = their mean
        self.h0 = None
        self.ema = None
        self.hist = []           # (step, ema) for the last window + 1 steps
        self.fired_step = None
        self.last_step = None
        self.last_info = {}

    @property
    def fired(self):
        return self.fired_step is not None

    def update(self, step, h):
        step, h = int(step), float(h)
        if self.last_step is not None and step <= self.last_step:
            return self.fired, dict(self.last_info)
        self.last_step = step
        if len(self.first) < self.o["warm"]:
            self.first.append(h)
            self.h0 = float(np.mean(self.first))
        a = self.o["ema"]
        self.ema = h if self.ema is None else (1.0 - a) * self.ema + a * h
        self.hist.append((step, self.ema))
        w = self.o["window"]
        self.hist = self.hist[-(w + 1):]
        consumed = self.h0 - self.ema
        drop = self.hist[0][1] - self.ema if len(self.hist) == w + 1 else float("nan")
        share = drop / consumed if (consumed > 0 and drop == drop) else float("nan")
        if self.fired_step is None and drop == drop and drop < self.o["frac"] * consumed:
            self.fired_step = step
        if self.fired_step is None and self.o.get("force", 0) and step >= self.o["force"]:
            self.fired_step = step          # forced (tests only)
        self.last_info = {"h": h, "ema": self.ema, "h0": self.h0, "consumed": consumed, "window_drop": drop,
                          "window_share": share, "fired_step": self.fired_step}
        return self.fired, dict(self.last_info)

    def to_text(self):
        return json.dumps({"opts": self.o, "first": self.first, "h0": self.h0, "ema": self.ema, "hist": self.hist,
                           "fired_step": self.fired_step, "last_step": self.last_step})

    @classmethod
    def from_text(cls, text, opts=None):
        d = json.loads(text)
        t = cls(opts if opts is not None else d["opts"])
        t.first, t.h0, t.ema = list(d["first"]), d["h0"], d["ema"]
        t.hist = [(int(s), float(e)) for s, e in d["hist"]]
        t.fired_step, t.last_step = d["fired_step"], d["last_step"]
        return t
