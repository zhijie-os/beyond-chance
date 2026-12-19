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
"""VIP, the allocation baseline of "Beyond Chance": Nguyen et al., "Adaptive Rollout Allocation for Online Reinforcement Learning
with Verifiable Rewards" (arXiv:2602.01601v3, ICLR 2026). VIP is Variance-Informed Predictive allocation. This is our
implementation, written from the paper: the continuous allocation of Theorem 5.1 (Dr. GRPO) and Theorem 5.2 (RLOO), the
rounding of Algorithm 2 and the predictor of Algorithm 1. It uses numpy only. Nothing is copied from the authors' repository
(github.com/HieuNT91/VIP, commit f7bd189): its trainer calls a function, allocate_rollout, that the repository does not
define, so the released code does not fix the method.

What the paper fixes:
- Per prompt q with n_q answers and success probability p_q, the variance of the prompt's gradient estimate
  (1 / n_q) sum_j (R_j - mean R) Z_j is proportional to a_q (n_q - 1) / n_q^2 under Dr. GRPO and to a_q / (n_q - 1) under
  RLOO, with a_q = p_q (1 - p_q) (Propositions 4.2 and 4.3; the common factor 4 sigma_Z^2 does not change the allocation).
- The allocation minimises the sum of these over the batch subject to sum_q n_q = C and L <= n_q <= U, with p_q replaced by
  the predictor's value (Equations 5, 6 and 8). The paper needs L >= 3.
- The predictor is a Gaussian process on prompt embeddings (all-MiniLM-L6-v2), with an RBF kernel whose bandwidth is set by
  "a median heuristic", a sigmoid link and prior mean 0. After each update the batch's observed pass rates replace the batch's
  latent means, and they move the other prompts' means through the prior kernel (Algorithm 1 returns the mean only).
- Table 9: a warm-up of 20 rollout steps.

What the paper leaves open, and what this file does (each choice is in the registration of the runs):
- The kernel's width h: the paper names "a median heuristic" without its formula. The authors' trainer builds its predictor
  with a fixed width of 0.27 (the default of its predictor class; the median of the pairwise distances is commented out
  there), and the runs use h = 0.27 (spec bandwidth=0.27; examples/agn/run_agn.sh sets it). bandwidth=median gives h = the
  median of the pairwise distances, the textbook rule. On toy pools of unit vectors, before any run, that rule predicted
  worse than a constant 0.5 (its latent means swung to +-25 and most predictions to 0 or 1), while h = 0.27 predicted as well
  as each prompt's last pass rate. Every update's plan is saved (save_plan), so any other predictor can be replayed on a
  run's observations afterwards.
- L and U: 4 and 16 (spec lower, upper), the defaults of the authors' run script, G / 2 and 2 G.
- The warm-up: the first `warmup` updates use the uniform split, G answers per prompt (the base algorithm), and the predictor
  learns from them. VIP's allocation acts from update warmup + 1.
- The clipping constant and the jitter of the solve: 1e-6 and 1e-4, those of the released predictor class.
- Ties in Algorithm 2: a permutation drawn from the run's seed and the update (tie_order).
- The weight of a prompt in the loss: every prompt has the weight of the paper's estimate. The advantage of an answer of q is
  (R_i - mean of q's R) G / n_q, where n_q is the number of answers q has. Under a loss that divides by the P G answers of the
  base algorithm's batch (Dr. GRPO's), the update is then (1 / P) sum_q (1 / n_q) sum_j (R_j - mean R) Z_j, and at n_q = G it
  is the base algorithm's update.
- The optimizer is AdamW, unchanged: VIP does not touch it (no second-moment correction).

The trainer (verl/trainer/ppo/v1/trainer_base.py, PPOTrainer._vip_first and PPOTrainer._vip, GRPO_VIP) calls step_plan before
each update's generation, sets each prompt's number of answers to n_q, and calls vip_update and the predictor's update on the
update's batch. Each prompt is known by its id in the training file, <data_source>_<extra_info.index> (as the checks name
them), and its embedding comes from the file GRPO_VIP_EMBED (examples/agn/vip_embed.py). The predictor's state after each
update is written to GRPO_VIP_STATE_DIR (save_state), so that a run resumed from a save continues it exactly.
"""

import hashlib
import json
import os

import numpy as np

ESTIMATORS = ("grpo", "rloo")

# The options of GRPO_VIP. bandwidth: "median" (the paper's heuristic) or a positive number.
SPEC_DEFAULTS = {"budget": 512, "ref_g": 8, "lower": 4, "upper": 16, "warmup": 20, "bandwidth": "median", "prior": 0.0,
                 "eps": 1e-6, "jitter": 1e-4}
_INT_KEYS = ("budget", "ref_g", "lower", "upper", "warmup")


def parse_spec(spec):
    """GRPO_VIP, 'key=value,...' with the keys of SPEC_DEFAULTS -> a dict of options. Refuses unknown keys and values."""
    out = dict(SPEC_DEFAULTS)
    for part in (spec or "").replace(" ", "").split(","):
        if not part:
            continue
        key, sep, val = part.partition("=")
        if not sep or key not in SPEC_DEFAULTS:
            raise ValueError(f"GRPO_VIP: unknown option {part!r} (options: {', '.join(SPEC_DEFAULTS)})")
        try:
            if key in _INT_KEYS:
                out[key] = int(val)
            elif key == "bandwidth":
                out[key] = "median" if val == "median" else float(val)
            else:
                out[key] = float(val)
        except ValueError:
            raise ValueError(f"GRPO_VIP: {key} cannot be {val!r}") from None
    if out["ref_g"] < 2 or out["budget"] < 1 or out["warmup"] < 0:
        raise ValueError(f"GRPO_VIP: needs ref_g >= 2, budget >= 1 and warmup >= 0, got {out}")
    if out["lower"] < 3:
        raise ValueError(f"GRPO_VIP: lower must be at least 3 (the paper's L >= 3 under Dr. GRPO), got {out['lower']}")
    if out["upper"] < max(out["lower"], out["ref_g"]) or out["lower"] > out["ref_g"]:
        raise ValueError(f"GRPO_VIP: needs lower <= ref_g <= upper, got lower {out['lower']}, ref_g {out['ref_g']}, "
                         f"upper {out['upper']}")
    if out["bandwidth"] != "median" and not (np.isfinite(out["bandwidth"]) and out["bandwidth"] > 0):
        raise ValueError(f"GRPO_VIP: bandwidth must be 'median' or positive, got {out['bandwidth']}")
    if not (0.0 < out["eps"] < 0.5) or not (out["jitter"] >= 0.0) or not np.isfinite(out["prior"]):
        raise ValueError(f"GRPO_VIP: needs 0 < eps < 0.5, jitter >= 0 and a finite prior, got {out}")
    return out


# ---- the allocation (Theorems 5.1 and 5.2, Algorithm 2) --------------------------------------------------------------------

def vip_f(a, n, estimator="grpo"):
    """The paper's per-prompt objective f_q(n): a (n - 1) / n^2 (Dr. GRPO, Equation 6) or a / (n - 1) (RLOO, Equation 8)."""
    a = np.asarray(a, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if estimator == "grpo":
        return a * (n - 1.0) / n ** 2
    if estimator == "rloo":
        return a / (n - 1.0)
    raise ValueError(f"vip_f: estimator must be one of {ESTIMATORS}, got {estimator!r}")


def _slope(n, estimator):
    """-f'(n) / a: (n - 2) / n^3 (Dr. GRPO, decreasing for n >= 3) or 1 / (n - 1)^2 (RLOO, decreasing for n > 1)."""
    n = np.asarray(n, dtype=np.float64)
    if estimator == "grpo":
        return (n - 2.0) / n ** 3
    return 1.0 / (n - 1.0) ** 2


def _check_bounds(n_prompts, budget, lower, upper, estimator):
    if estimator not in ESTIMATORS:
        raise ValueError(f"vip: estimator must be one of {ESTIMATORS}, got {estimator!r}")
    floor = 3 if estimator == "grpo" else 2
    if lower < floor:
        raise ValueError(f"vip: lower must be at least {floor} for {estimator} (the objective is convex only from there), got {lower}")
    if upper < lower:
        raise ValueError(f"vip: upper {upper} is below lower {lower}")
    if not n_prompts * lower <= budget <= n_prompts * upper:
        raise ValueError(f"vip: the budget {budget} is outside [{n_prompts * lower}, {n_prompts * upper}] "
                         f"({n_prompts} prompts, {lower} to {upper} answers each)")


def vip_continuous(a, budget, lower, upper, estimator="grpo", iters=200):
    """The continuous allocation of Theorem 5.1 (Dr. GRPO) or 5.2 (RLOO): n_q(lam) = upper where lam <= a_q s(upper), lower where
    lam >= a_q s(lower), and otherwise the root of a_q s(n) = lam, with s = -f' / a; lam is found by bisection so that the
    allocation sums to the budget. a: p (1 - p) per prompt, >= 0. A prompt with a = 0 is indifferent and gets `lower` unless the
    budget forces every prompt to `upper`. Returns float64 per prompt."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("vip_continuous: a must be a non-empty vector")
    if (a < 0).any() or not np.isfinite(a).all():
        raise ValueError("vip_continuous: a must be finite and non-negative")
    n_prompts = len(a)
    _check_bounds(n_prompts, budget, lower, upper, estimator)
    if budget == n_prompts * lower:
        return np.full(n_prompts, float(lower))
    if budget == n_prompts * upper:
        return np.full(n_prompts, float(upper))
    s_lo, s_up = float(_slope(lower, estimator)), float(_slope(upper, estimator))
    pos = a > 0
    if not pos.any():                                            # every prompt indifferent: the uniform split
        return np.full(n_prompts, budget / n_prompts)

    def root(a_mid, lam):
        if estimator == "rloo":
            return 1.0 + np.sqrt(a_mid / lam)
        lo = np.full(len(a_mid), float(lower))
        hi = np.full(len(a_mid), float(upper))
        for _ in range(80):                                      # a s(n) is decreasing in n on [lower, upper]
            mid = 0.5 * (lo + hi)
            above = a_mid * _slope(mid, estimator) > lam
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        return 0.5 * (lo + hi)

    def alloc(lam):
        n = np.full(n_prompts, float(lower))
        at_up = pos & (lam <= a * s_up)
        mid = pos & ~at_up & (lam < a * s_lo)
        n[at_up] = upper
        if mid.any():
            n[mid] = root(a[mid], lam)
        return n

    lam_lo, lam_hi = 0.0, float(a.max()) * s_lo                  # alloc(lam_hi) is all `lower`; alloc just above 0 is `upper` where a > 0
    if alloc(np.nextafter(0.0, 1.0)).sum() <= budget:           # too few prompts with a > 0 to use the budget: they all get `upper`
        n = alloc(np.nextafter(0.0, 1.0))
        rest = ~pos
        n[rest] = lower + (budget - n.sum()) / rest.sum()        # the indifferent prompts share what is left
        return n
    for _ in range(iters):
        lam = 0.5 * (lam_lo + lam_hi)
        if alloc(lam).sum() > budget:
            lam_lo = lam
        else:
            lam_hi = lam
    n = alloc(lam_hi)                                            # sums to at most the budget, short by the bisection's width
    free = pos & (n > lower) & (n < upper)
    if free.any():
        n[free] += (budget - n.sum()) / free.sum()
    return np.clip(n, lower, upper)


def vip_round(n_star, a, budget, lower, upper, estimator="grpo", order=None):
    """Algorithm 2: round every n*_q down, then give the remaining answers one at a time to the prompt below `upper` with the
    largest incentive f_q(n) - f_q(n + 1), recomputing that prompt's incentive after each gift. The paper gives no rule for ties:
    `order` (a permutation of the prompts, lower rank first; default the batch order) breaks them. Returns int64 per prompt,
    summing to the budget, each within [lower, upper]."""
    a = np.asarray(a, dtype=np.float64)
    n = np.floor(np.asarray(n_star, dtype=np.float64) + 1e-9).astype(np.int64)
    n = np.clip(n, lower, upper)
    n_prompts = len(n)
    _check_bounds(n_prompts, budget, lower, upper, estimator)
    rank = np.arange(n_prompts) if order is None else np.argsort(np.asarray(order))
    left = int(budget) - int(n.sum())
    if left < 0:
        raise ValueError(f"vip_round: the rounded-down allocation already exceeds the budget ({n.sum()} > {budget})")
    gain = np.where(n < upper, vip_f(a, n, estimator) - vip_f(a, np.minimum(n + 1, upper + 1), estimator), -np.inf)
    while left > 0:
        best = gain.max()
        if not np.isfinite(best):
            raise ValueError("vip_round: every prompt is at `upper` and answers are left")
        cand = np.flatnonzero(gain == best)
        q = int(cand[np.argmin(rank[cand])])
        n[q] += 1
        gain[q] = float(vip_f(a[q], n[q], estimator) - vip_f(a[q], n[q] + 1, estimator)) if n[q] < upper else -np.inf
        left -= 1
    return n


def vip_allocate(p_hat, budget, lower=4, upper=16, estimator="grpo", order=None):
    """Predicted success probabilities of a batch's prompts -> answers per prompt (int64): a_q = p (1 - p), Theorem 5.1 or 5.2,
    then Algorithm 2. Returns (n, n_star)."""
    p = np.asarray(p_hat, dtype=np.float64)
    if ((p < 0) | (p > 1)).any() or not np.isfinite(p).all():
        raise ValueError("vip_allocate: p_hat must lie in [0, 1]")
    a = p * (1.0 - p)
    n_star = vip_continuous(a, budget, lower, upper, estimator)
    return vip_round(n_star, a, budget, lower, upper, estimator, order=order), n_star


def tie_order(n_prompts, seed, step=0):
    """The tie-breaking order of an update: a permutation drawn from the run's seed and the update, so that ties (prompts the
    predictor sees alike) are not broken by batch position."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int(step) & 0xFFFFFFFF, 0x5649502D]).permutation(n_prompts)


# ---- the predictor (Algorithm 1) ----------------------------------------------------------------------------------------

def median_bandwidth(dist):
    """The median heuristic: the median of the pairwise distances between distinct prompts."""
    d = np.asarray(dist)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 2:
        raise ValueError("median_bandwidth: a square distance matrix of at least two prompts is needed")
    return float(np.median(d[np.triu_indices(d.shape[0], k=1)]))


def pairwise_distances(emb):
    """Euclidean distances between the rows of emb (float64)."""
    x = np.asarray(emb, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("pairwise_distances: a finite matrix of at least two rows is needed")
    sq = (x ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(np.maximum(d2, 0.0))


class VipPredictor:
    """Algorithm 1: a Gaussian process on the prompts' embeddings, kernel K(x, x') = exp(-||x - x'||^2 / (2 h^2)), latent mean m
    (prior `prior_mean`, the paper's 0), predicted success probability sigmoid(m). update() takes the pass rates observed on a
    batch: the batch's latent means become logit(clip(pass rate, eps, 1 - eps)) (lines 4 and 11) and every other prompt's mean
    moves by K[., B] (K[B, B] + jitter I)^-1 (g - m[B]) (line 8). The kernel is the prior's at every update. `jitter` is not in
    the paper (the released class adds 1e-4); without it K[B, B] is singular when two prompts of a batch share an embedding.

    uids: the prompts' ids in the order of `dist`'s rows. dist: pairwise Euclidean distances of the embeddings. bandwidth: h;
    None = the median heuristic (the paper's)."""

    def __init__(self, uids, dist, bandwidth=None, prior_mean=0.0, eps=1e-6, jitter=1e-4):
        self.uids = [str(u) for u in uids]
        self.index = {u: i for i, u in enumerate(self.uids)}
        if len(self.index) != len(self.uids):
            raise ValueError("VipPredictor: prompt ids are not unique")
        d = np.asarray(dist, dtype=np.float64)
        if d.shape != (len(self.uids), len(self.uids)):
            raise ValueError(f"VipPredictor: dist has shape {d.shape} for {len(self.uids)} prompts")
        self.bandwidth = float(median_bandwidth(d) if bandwidth is None else bandwidth)
        if not self.bandwidth > 0:
            raise ValueError(f"VipPredictor: the bandwidth must be positive, got {self.bandwidth}")
        self.kernel = np.exp(-0.5 * (d / self.bandwidth) ** 2).astype(np.float32)
        self.prior_mean, self.eps, self.jitter = float(prior_mean), float(eps), float(jitter)
        self.mean = np.full(len(self.uids), self.prior_mean, dtype=np.float64)
        self.updates = 0
        self.seen = np.zeros(len(self.uids), dtype=bool)

    @classmethod
    def from_embeddings(cls, ids, emb, opts):
        """The predictor of the options of GRPO_VIP (parse_spec) on the prompts' embeddings."""
        h = None if opts["bandwidth"] == "median" else float(opts["bandwidth"])
        return cls(ids, pairwise_distances(emb), bandwidth=h, prior_mean=opts["prior"], eps=opts["eps"], jitter=opts["jitter"])

    def ids_md5(self):
        return hashlib.md5("\n".join(self.uids).encode()).hexdigest()

    def rows(self, uids):
        try:
            return np.array([self.index[str(u)] for u in uids], dtype=np.int64)
        except KeyError as e:
            raise KeyError(f"VipPredictor: prompt {e.args[0]!r} has no embedding") from None

    def predict(self, uids):
        return 1.0 / (1.0 + np.exp(-self.mean[self.rows(uids)]))

    def update(self, uids, pass_rate):
        idx = self.rows(uids)
        if len(set(idx.tolist())) != len(idx):
            raise ValueError("VipPredictor.update: a prompt appears twice in the batch")
        p = np.clip(np.asarray(pass_rate, dtype=np.float64), self.eps, 1.0 - self.eps)
        if p.shape != idx.shape:
            raise ValueError("VipPredictor.update: one pass rate per prompt is needed")
        if len(idx) == 0:
            self.updates += 1
            return
        g = np.log(p / (1.0 - p))
        k_bb = self.kernel[np.ix_(idx, idx)].astype(np.float64) + self.jitter * np.eye(len(idx))
        alpha = np.linalg.solve(k_bb, g - self.mean[idx])
        mean = self.mean + self.kernel[:, idx].astype(np.float64) @ alpha
        mean[idx] = g
        if not np.isfinite(mean).all():
            raise FloatingPointError("VipPredictor.update: the latent means are no longer finite")
        self.mean = mean
        self.seen[idx] = True
        self.updates += 1

    def state_dict(self):
        return {"uids": list(self.uids), "mean": self.mean.copy(), "updates": int(self.updates), "seen": self.seen.copy(),
                "bandwidth": self.bandwidth, "prior_mean": self.prior_mean, "eps": self.eps, "jitter": self.jitter}

    def load_state_dict(self, state):
        if list(state["uids"]) != self.uids:
            raise ValueError("VipPredictor.load_state_dict: the saved prompts are not this predictor's")
        for key in ("bandwidth", "prior_mean", "eps", "jitter"):
            if not np.isclose(float(state[key]), getattr(self, key), rtol=1e-12, atol=0.0):
                raise ValueError(f"VipPredictor.load_state_dict: saved {key} = {state[key]} differs from {getattr(self, key)}")
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.seen = np.asarray(state["seen"], dtype=bool).copy()
        self.updates = int(state["updates"])


# ---- the embeddings and the predictor's state on disk ---------------------------------------------------------------------

def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_embeddings(path):
    """The file of examples/agn/vip_embed.py: ids (the training file's prompt ids, in its row order) and emb (one row per id).
    Returns (ids, emb float64, meta dict)."""
    with np.load(path, allow_pickle=False) as z:
        ids = [str(u) for u in z["ids"].tolist()]
        emb = np.asarray(z["emb"], dtype=np.float64)
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    if emb.ndim != 2 or emb.shape[0] != len(ids) or len(ids) < 2:
        raise ValueError(f"load_embeddings: {path} holds {len(ids)} ids and embeddings of shape {emb.shape}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"load_embeddings: the ids of {path} are not unique")
    if not np.isfinite(emb).all():
        raise ValueError(f"load_embeddings: {path} holds embeddings that are not finite")
    return ids, emb, meta


def state_path(state_dir, step):
    return os.path.join(state_dir, f"state_{int(step)}.npz")


def save_state(state_dir, step, pred):
    """The predictor's state after update `step`, written atomically to state_dir/state_<step>.npz."""
    os.makedirs(state_dir, exist_ok=True)
    path = state_path(state_dir, step)
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez(tmp, step=np.int64(step), mean=pred.mean, seen=pred.seen, updates=np.int64(pred.updates),
             bandwidth=np.float64(pred.bandwidth), prior_mean=np.float64(pred.prior_mean), eps=np.float64(pred.eps),
             jitter=np.float64(pred.jitter), ids_md5=np.array(pred.ids_md5()))
    os.replace(tmp, path)
    return path


def load_state(state_dir, step, pred):
    """Restores the predictor to its state after update `step` (state_dir/state_<step>.npz). Raises if the file is missing or
    belongs to other prompts or other settings."""
    path = state_path(state_dir, step)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"VIP: no predictor state for step {step} ({path}); a run resumed after step {step} needs it")
    with np.load(path, allow_pickle=False) as z:
        if int(z["step"]) != int(step):
            raise ValueError(f"VIP: {path} holds the state of step {int(z['step'])}, not of step {step}")
        if str(z["ids_md5"]) != pred.ids_md5():
            raise ValueError(f"VIP: {path} is the state of other prompts (ids md5 {z['ids_md5']}, here {pred.ids_md5()})")
        state = {"uids": pred.uids, "mean": z["mean"], "seen": z["seen"], "updates": int(z["updates"]),
                 "bandwidth": float(z["bandwidth"]), "prior_mean": float(z["prior_mean"]), "eps": float(z["eps"]),
                 "jitter": float(z["jitter"])}
    pred.load_state_dict(state)
    return path


# ---- one update: the plan before generation, the advantages after it -----------------------------------------------------

def step_plan(pred, uids, ids, step, opts, seed):
    """The answers per prompt of update `step`, before generation. uids: the update's prompts (the trainer's ids of this
    update, in the order drawn); ids: their ids in the training file. During the warm-up (step <= warmup) every prompt gets
    ref_g answers; afterwards VIP's allocation of the predicted pass rates (vip_allocate, Theorem 5.1 and Algorithm 2, ties
    broken by tie_order(P, seed, step)). Returns a dict: step, prompts, ids, n ({uid: n_q}), p_hat ({uid: predicted pass rate}),
    seen ({uid: the predictor has observed the prompt before}), warm, n_star ({uid: the continuous allocation}), and the
    options used."""
    uids = [str(u) for u in uids]
    ids = [str(i) for i in ids]
    if len(uids) != len(ids) or len(set(uids)) != len(uids):
        raise ValueError("step_plan: one id per prompt, and the update's prompts listed once each")
    if len(set(ids)) != len(ids):
        raise ValueError("step_plan: a prompt of the training file appears twice in this update")
    n_prompts = len(uids)
    if opts["budget"] != n_prompts * opts["ref_g"]:
        raise ValueError(f"step_plan: the budget {opts['budget']} is not {n_prompts} prompts x {opts['ref_g']} answers")
    p_hat = pred.predict(ids)
    seen = pred.seen[pred.rows(ids)]
    warm = int(step) <= int(opts["warmup"])
    if warm:
        n = np.full(n_prompts, int(opts["ref_g"]), dtype=np.int64)
        n_star = n.astype(np.float64)
    else:
        n, n_star = vip_allocate(p_hat, opts["budget"], opts["lower"], opts["upper"], "grpo",
                                 order=tie_order(n_prompts, seed, step))
    return {"step": int(step), "prompts": uids, "ids": dict(zip(uids, ids)), "n": dict(zip(uids, n.tolist())),
            "p_hat": dict(zip(uids, p_hat.tolist())), "seen": dict(zip(uids, seen.tolist())),
            "n_star": dict(zip(uids, n_star.tolist())), "warm": bool(warm), "ref_g": int(opts["ref_g"]),
            "lower": int(opts["lower"]), "upper": int(opts["upper"]), "budget": int(opts["budget"])}


def key_fields(key):
    """verl's v1 trainer names an answer '{uid}_{session}_{index}': (uid, session, index)."""
    uid, session, index = str(key).rsplit("_", 2)
    return uid, int(session), int(index)


def vip_rows(keys, ok):
    """Per row of a batch: (uid, session) from its key. Rows with ok False (verl's no-op padding rows) get uid None and session
    -1. Returns (uids: object array, sessions: int array). A row that is not output 0 of its session is refused."""
    ok = np.asarray(ok, dtype=bool)
    keys = list(keys)
    if len(keys) != len(ok):
        raise ValueError(f"vip_rows: {len(keys)} keys and {len(ok)} rows")
    uids = np.empty(len(keys), dtype=object)
    sessions = np.full(len(keys), -1, dtype=np.int64)
    for i in np.flatnonzero(ok):
        uid, session, index = key_fields(keys[i])
        if index != 0:
            raise ValueError(f"vip_rows: row {i} ({keys[i]}) is output {index} of its session; one output per answer is expected")
        uids[i], sessions[i] = uid, session
    return uids, sessions


def vip_update(uids, sessions, score, ok, plan):
    """VIP's update on a batch that holds the answers drawn for `plan` (step_plan; checked): every row of the batch belongs to a
    prompt of the plan, each (prompt, session) is in it once, and a prompt's sessions are below its n_q (fewer when a generation
    failed). The answers of a prompt q with n >= 2 answers get the advantages (R_i - mean of q's R) G / n; every other row gets 0.

    uids, sessions: vip_rows of the batch's keys. score: per row, the sum of the answer's rewards; an answer is right when its
    score is > 0. ok: False for verl's padding rows.

    Returns (adv, info, s_vip, s_base, observed). s_vip: the sum of VIP's squared advantages. s_base: the expected sum of the
    base algorithm on the same prompts, estimated from each prompt's own answers, (G - 1) / (n - 1) sum_i (R_i - mean R)^2 (its
    expectation is (G - 1) p (1 - p), the base algorithm's with G answers). s_vip / s_base is VIP's noise ratio by the measure
    AGN logs (continual/ag_noise_var_ratio). observed: {training-file id: share of the prompt's answers that are right} for
    the prompts with an answer (the predictor's observation). info: groups, answers, budget_used (the sum of the planned n_q),
    short (prompts with fewer answers than n_q), failed (prompts with no answer), rows_kept (rows with a gradient), g_min,
    g_mean, g_max, at_lower and at_upper (of the planned n_q), mixed (prompts with both right and wrong answers), pass_mean,
    mae (mean |p_hat - observed| over the prompts with an answer), mae_seen and mae_unseen (the same over the prompts the
    predictor had or had not observed before; None when there are none), seen (prompts observed before)."""
    G = int(plan["ref_g"])
    score = np.asarray(score, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    groups = {u: [] for u in plan["prompts"]}
    seen_rows = set()
    for i in np.flatnonzero(ok):
        u, sess = uids[i], int(sessions[i])
        if u not in groups:
            raise ValueError(f"vip_update: row {i} belongs to prompt {u}, which is not one of this update's")
        if (u, sess) in seen_rows:
            raise ValueError(f"vip_update: session {sess} of prompt {u} is in the batch twice")
        if not 0 <= sess < int(plan["n"][u]):
            raise ValueError(f"vip_update: prompt {u} has session {sess}; its n_q is {plan['n'][u]}")
        seen_rows.add((u, sess))
        groups[u].append(int(i))
    adv = np.zeros(len(score), dtype=np.float64)
    g = np.array([int(plan["n"][u]) for u in plan["prompts"]], dtype=np.int64)
    info = {"groups": len(plan["prompts"]), "answers": int(ok.sum()), "budget_used": int(g.sum()), "short": 0, "failed": 0,
            "rows_kept": 0, "g_min": int(g.min()), "g_mean": float(g.mean()), "g_max": int(g.max()),
            "at_lower": int((g == plan["lower"]).sum()), "at_upper": int((g == plan["upper"]).sum()), "mixed": 0,
            "seen": int(sum(bool(plan["seen"][u]) for u in plan["prompts"]))}
    s_vip, s_base = 0.0, 0.0
    observed, err_all, err_seen, err_unseen = {}, [], [], []
    for u in plan["prompts"]:
        rows = sorted(groups[u], key=lambda i: int(sessions[i]))
        n = len(rows)
        if n < int(plan["n"][u]):
            info["short"] += 1
        if n == 0:
            info["failed"] += 1
            continue
        r = score[rows]
        right = r > 0.0
        rate = float(right.mean())
        observed[str(plan["ids"][u])] = rate
        info["mixed"] += int(0 < right.sum() < n)
        e = abs(float(plan["p_hat"][u]) - rate)
        err_all.append(e)
        (err_seen if plan["seen"][u] else err_unseen).append(e)
        if n < 2:
            continue
        c = r - r.mean()
        adv[rows] = c * (G / n)
        s_vip += float(((c * (G / n)) ** 2).sum())
        s_base += (G - 1) / (n - 1) * float((c ** 2).sum())
        info["rows_kept"] += n
    info["pass_mean"] = float(np.mean(list(observed.values()))) if observed else None
    info["mae"] = float(np.mean(err_all)) if err_all else None
    info["mae_seen"] = float(np.mean(err_seen)) if err_seen else None
    info["mae_unseen"] = float(np.mean(err_unseen)) if err_unseen else None
    return adv, info, s_vip, s_base, observed


def save_plan(state_dir, step, plan, observed):
    """The update's allocation and what was observed, one json per update (state_dir/plan_<step>.json), for the read."""
    os.makedirs(state_dir, exist_ok=True)
    rows = [{"id": plan["ids"][u], "n": int(plan["n"][u]), "n_star": float(plan["n_star"][u]),
             "p_hat": float(plan["p_hat"][u]), "seen": bool(plan["seen"][u]), "pass": observed.get(plan["ids"][u])}
            for u in plan["prompts"]]
    path = os.path.join(state_dir, f"plan_{int(step)}.json")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"step": int(step), "warm": plan["warm"], "budget": plan["budget"], "lower": plan["lower"],
                   "upper": plan["upper"], "ref_g": plan["ref_g"], "prompts": rows}, f)
    os.replace(tmp, path)
    return path
