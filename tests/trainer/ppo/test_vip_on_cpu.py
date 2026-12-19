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
"""Tests of VIP, the allocation baseline (numpy only; pandas for the embedding script's text part, skipped without it).

    pytest tests/trainer/ppo/test_vip_on_cpu.py      or      python tests/trainer/ppo/test_vip_on_cpu.py

1. The allocation (verl/trainer/ppo/vip.py): the objective and its slope; the continuous allocation meets the optimality
   conditions and sums to the budget; Algorithm 2 reaches the exact integer optimum; ties follow the order; vip_allocate.
2. The predictor (Algorithm 1): the median heuristic, the kernel, line 8, twins and far prompts, the state, refusals.
3. GRPO_VIP's options, the distances, and the plan of an update: the warm-up's uniform split, then VIP's allocation.
4. VIP's update: the advantages (R - mean) G / n and the base algorithm's at n = G; the loss forms the paper's estimate; the
   two sums and their expectations; short and failed prompts; padding rows; refusals.
5. The state on disk and the plan's json.
6. A run of 40 updates on a toy pool, and the same run resumed after update 25 from its state: the same plans.
7. The trainer's methods (verl/trainer/ppo/v1/trainer_base.py, taken from its text and run with a stand-in for torch):
   _vip_first sets every prompt's number of answers, _vip writes the advantages and updates the predictor, a resume, the
   refusals, nothing without GRPO_VIP, and the two call sites.
8. The launcher (examples/agn/run_agn.sh) with a stand-in interpreter: STAGE=vip's variables, settings and refusals.
9. The embedding script (examples/agn/vip_embed.py): the ids and questions of a small parquet, and the recipe check.
"""

import ast
import importlib.util
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import types
import uuid

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_REPO, rel))   # from its file: no torch or ray needed
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vip = _load("verl/trainer/ppo/vip.py", "vip")
_LAUNCHER = os.path.join(_REPO, "examples", "agn", "run_agn.sh")
_TRAINER = os.path.join(_REPO, "verl", "trainer", "ppo", "v1", "trainer_base.py")


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def _close(x, y, tol=1e-9):
    return bool(np.allclose(x, y, rtol=tol, atol=tol))


# ---- 1. the allocation ------------------------------------------------------------------------------------------------

def test_objective_and_slope():
    for est in ("grpo", "rloo"):
        for n in (3, 4, 8, 16, 31):
            h = 1e-5
            num = (vip.vip_f(1.0, n + h, est) - vip.vip_f(1.0, n - h, est)) / (2 * h)
            assert _close(-num, vip._slope(n, est), 1e-6), (est, n)
    assert _close(vip.vip_f(0.25, 8, "grpo"), 0.25 * 7 / 64) and _close(vip.vip_f(0.25, 8, "rloo"), 0.25 / 7)


def _kkt(a, n, budget, lower, upper, est):
    assert abs(n.sum() - budget) < 1e-6 and (n >= lower - 1e-9).all() and (n <= upper + 1e-9).all()
    s = a * vip._slope(n, est)
    inner = (n > lower + 1e-7) & (n < upper - 1e-7) & (a > 0)
    if inner.any():
        lam = float(np.median(s[inner]))
        assert _close(s[inner], lam, 1e-6), "interior prompts share one multiplier"
        assert (s[(n >= upper - 1e-7) & (a > 0)] >= lam * (1 - 1e-6)).all()
        assert (s[n <= lower + 1e-7] <= lam * (1 + 1e-6)).all()


def test_continuous_allocation():
    rng = np.random.default_rng(20261129)
    cases = 0
    for est, lower, upper in (("grpo", 4, 16), ("grpo", 3, 32), ("grpo", 8, 32), ("rloo", 4, 16), ("rloo", 2, 12)):
        for trial in range(40):
            n_prompts = int(rng.integers(2, 80))
            kind = trial % 4
            if kind == 0:
                p = rng.uniform(0, 1, n_prompts)
            elif kind == 1:                                          # the plateau's mix: most prompts nearly decided
                p = np.where(rng.uniform(size=n_prompts) < 0.7, rng.choice([0.02, 0.975], n_prompts), rng.uniform(0.1, 0.9, n_prompts))
            elif kind == 2:
                p = np.full(n_prompts, float(rng.uniform(0.05, 0.95)))
            else:
                p = rng.beta(0.3, 0.3, n_prompts)
            a = p * (1 - p)
            budget = int(rng.integers(n_prompts * lower, n_prompts * upper + 1))
            n = vip.vip_continuous(a, budget, lower, upper, est)
            _kkt(a, n, budget, lower, upper, est)
            base = float(vip.vip_f(a, n, est).sum())
            for _ in range(15):                                      # no feasible move lowers the objective
                i, j = rng.choice(n_prompts, 2, replace=False)
                step = float(rng.uniform(0, 0.5))
                m = n.copy()
                m[i] += step
                m[j] -= step
                if m[i] <= upper and m[j] >= lower:
                    assert float(vip.vip_f(a, m, est).sum()) >= base - 1e-12
            if kind == 2:
                assert _close(n, budget / n_prompts, 1e-6), "equal prompts get the uniform split"
            cases += 1
    assert cases == 200
    for _ in range(30):                                              # higher a never gets fewer answers
        a = np.sort(rng.uniform(0, 0.25, 30))
        assert (np.diff(vip.vip_continuous(a, 240, 4, 16, "grpo")) >= -1e-7).all()
    assert _close(vip.vip_continuous([0.1, 0.2], 8, 4, 16), [4, 4]) and _close(vip.vip_continuous([0.1, 0.2], 32, 4, 16), [16, 16])
    assert _close(vip.vip_continuous([0.0, 0.0, 0.2], 24, 4, 16), [4, 4, 16])
    assert _close(vip.vip_continuous([0.0, 0.0, 0.2], 30, 4, 16), [7, 7, 16])
    assert _close(vip.vip_continuous([0.0, 0.0], 16, 4, 16), [8, 8])
    for args in (([0.1, 0.2], 7, 4, 16), ([0.1, 0.2], 33, 4, 16), ([0.1, 0.2], 8, 2, 16), ([-0.1, 0.2], 16, 4, 16),
                 ([0.1], 8, 4, 16, "x")):
        assert _raises(ValueError, vip.vip_continuous, *args), args


def _integer_optimum(a, budget, lower, upper, est):
    """A separable convex objective: from `lower`, giving each answer to the largest gain is optimal."""
    n = np.full(len(a), lower, dtype=np.int64)
    for _ in range(budget - n.sum()):
        gain = np.where(n < upper, vip.vip_f(a, n, est) - vip.vip_f(a, n + 1, est), -np.inf)
        n[int(np.argmax(gain))] += 1
    return n


def test_rounding():
    rng = np.random.default_rng(7)
    worst = 0.0
    for est, lower, upper in (("grpo", 4, 16), ("grpo", 3, 32), ("rloo", 4, 16)):
        for trial in range(80):
            n_prompts = int(rng.integers(2, 70))
            p = rng.beta(0.4, 0.4, n_prompts) if trial % 2 else rng.uniform(0, 1, n_prompts)
            a = p * (1 - p)
            budget = int(rng.integers(n_prompts * lower, n_prompts * upper + 1))
            n_star = vip.vip_continuous(a, budget, lower, upper, est)
            n = vip.vip_round(n_star, a, budget, lower, upper, est)
            assert n.dtype == np.int64 and int(n.sum()) == budget and (n >= lower).all() and (n <= upper).all()
            assert (n >= np.floor(n_star + 1e-9)).all()
            f_round = float(vip.vip_f(a, n, est).sum())
            f_int = float(vip.vip_f(a, _integer_optimum(a, budget, lower, upper, est), est).sum())
            assert f_round >= float(vip.vip_f(a, n_star, est).sum()) - 1e-12 and f_round >= f_int - 1e-12
            worst = max(worst, f_round / f_int - 1 if f_int > 0 else 0.0)
    assert worst < 0.01, worst
    for _ in range(30):                                              # brute force on tiny batches
        a = rng.uniform(0, 0.25, 3)
        budget = int(rng.integers(9, 22))
        best = min(float(vip.vip_f(a, np.array(c), "grpo").sum())
                   for c in itertools.product(range(3, 8), repeat=3) if sum(c) == budget)
        n = vip.vip_round(vip.vip_continuous(a, budget, 3, 7), a, budget, 3, 7)
        assert float(vip.vip_f(a, n, "grpo").sum()) <= best * (1 + 1e-9) + 1e-15
    a = np.full(6, 0.2)                                              # ties: by the order given, and only ties
    assert vip.vip_round(np.full(6, 8.5), a, 51, 4, 16).tolist() == [9, 9, 9, 8, 8, 8]
    assert vip.vip_round(np.full(6, 8.5), a, 51, 4, 16, order=[5, 4, 3, 2, 1, 0]).tolist() == [8, 8, 8, 9, 9, 9]
    assert vip.vip_round(np.full(4, 8.5), np.array([0.1, 0.25, 0.1, 0.1]), 35, 4, 16, order=[3, 2, 1, 0]).tolist() == [8, 11, 8, 8]
    t = vip.tie_order(64, 7, 3)
    assert sorted(t.tolist()) == list(range(64)) and t.tolist() == vip.tie_order(64, 7, 3).tolist()
    assert t.tolist() != vip.tie_order(64, 8, 3).tolist() and t.tolist() != vip.tie_order(64, 7, 4).tolist()


def test_allocate_at_the_runs_shape():
    p = np.where(np.arange(64) % 2 == 0, 0.975, 0.02)
    p[44:] = np.linspace(0.15, 0.85, 20)
    n, _ = vip.vip_allocate(p, 512, 4, 16)
    assert int(n.sum()) == 512 and n.min() >= 4 and n.max() <= 16
    assert n[44:].min() >= n[:44].max(), "undecided prompts get at least as many answers as nearly decided ones"
    assert float(vip.vip_f(p * (1 - p), n).sum()) < float(vip.vip_f(p * (1 - p), np.full(64, 8)).sum())
    assert _raises(ValueError, vip.vip_allocate, [0.5, 1.2], 16) and _raises(ValueError, vip.vip_allocate, [0.5, float("nan")], 16)


# ---- 2. the predictor ---------------------------------------------------------------------------------------------------

def _unit(rng, q, d):
    x = rng.normal(size=(q, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_predictor():
    rng = np.random.default_rng(11)
    q = 40
    emb = _unit(rng, q, 6)
    dist = np.linalg.norm(emb[:, None] - emb[None], axis=2)
    assert _close(vip.pairwise_distances(emb), dist, 1e-7)
    uids = [f"q{i}" for i in range(q)]
    pred = vip.VipPredictor(uids, dist)
    assert _close(pred.bandwidth, np.median(dist[np.triu_indices(q, 1)]))
    assert _close(pred.kernel, np.exp(-dist ** 2 / (2 * pred.bandwidth ** 2)), 1e-6)
    assert _close(pred.predict(uids), 0.5)
    opts = vip.parse_spec("")
    same = vip.VipPredictor.from_embeddings(uids, emb, opts)
    assert _close(same.bandwidth, pred.bandwidth, 1e-9) and _close(same.kernel, pred.kernel, 1e-6)
    assert _close(vip.VipPredictor.from_embeddings(uids, emb, vip.parse_spec("bandwidth=0.5")).bandwidth, 0.5)
    batch, rates = ["q3", "q7", "q11", "q20"], np.array([1.0, 0.0, 0.5, 0.25])
    before = pred.mean.copy()
    pred.update(batch, rates)
    idx = [3, 7, 11, 20]
    g = np.log(np.clip(rates, 1e-6, 1 - 1e-6) / (1 - np.clip(rates, 1e-6, 1 - 1e-6)))
    assert _close(pred.mean[idx], g), "the batch's means are the observed logits"
    k = np.exp(-dist ** 2 / (2 * pred.bandwidth ** 2))
    want = before + k[:, idx] @ np.linalg.solve(k[np.ix_(idx, idx)] + 1e-4 * np.eye(4), g - before[idx])
    rest = [i for i in range(q) if i not in idx]
    assert _close(pred.mean[rest], want[rest], 1e-5), "the other prompts follow line 8 of Algorithm 1"
    assert pred.updates == 1 and pred.seen.sum() == 4
    d2 = np.array([[0.0, 0.0, 50.0], [0.0, 0.0, 50.0], [50.0, 50.0, 0.0]])
    p2 = vip.VipPredictor(["a", "b", "c"], d2, bandwidth=1.0, jitter=1e-9)
    p2.update(["a"], [0.9])
    assert _close(p2.mean[1], np.log(9.0), 1e-6) and abs(p2.mean[2]) < 1e-12, "a twin takes the observation, a far prompt not"
    p2.update([], [])
    assert p2.updates == 2
    st = pred.state_dict()
    again = vip.VipPredictor(uids, dist)
    again.load_state_dict(st)
    assert _close(again.mean, pred.mean) and again.updates == 1 and (again.seen == pred.seen).all()
    other = vip.VipPredictor(uids, dist, bandwidth=0.5)
    assert _raises(ValueError, other.load_state_dict, st)
    assert _raises(ValueError, pred.update, ["q1", "q1"], [0.5, 0.5]) and _raises(ValueError, pred.update, ["q1"], [0.5, 0.5])
    assert _raises(KeyError, pred.predict, ["nope"]) and _raises(ValueError, vip.VipPredictor, ["a", "a"], np.zeros((2, 2)))


# ---- 3. the options and the plan ----------------------------------------------------------------------------------------

def test_spec():
    o = vip.parse_spec("budget=512,ref_g=8,lower=4,upper=16,warmup=20,bandwidth=median")
    assert o == {**vip.SPEC_DEFAULTS}, o
    o = vip.parse_spec("warmup=2, bandwidth=0.5,prior=-1")
    assert o["warmup"] == 2 and o["bandwidth"] == 0.5 and o["prior"] == -1.0 and isinstance(o["warmup"], int)
    for bad in ("budget=x", "nope=1", "lower=2", "lower=9", "upper=6", "warmup=-1", "bandwidth=0", "bandwidth=-2",
                "eps=0.6", "jitter=-1", "ref_g=1", "budget"):
        assert _raises(ValueError, vip.parse_spec, bad), bad


def test_plan():
    rng = np.random.default_rng(3)
    ids = [f"m_{i}" for i in range(100)]
    pred = vip.VipPredictor.from_embeddings(ids, _unit(rng, 100, 8), vip.parse_spec(""))
    opts = vip.parse_spec("warmup=2")
    uids = [str(uuid.uuid4()) for _ in range(64)]
    batch = ids[:64]
    for step in (1, 2):
        plan = vip.step_plan(pred, uids, batch, step, opts, seed=0)
        assert plan["warm"] and set(plan["n"].values()) == {8} and sum(plan["n"].values()) == 512
        assert plan["prompts"] == uids and plan["ids"] == dict(zip(uids, batch))
        assert any(plan["seen"].values()) == (step > 1), "the prompts were observed at the update before"
        pred.update(batch, rng.integers(0, 9, 64) / 8.0)
    plan = vip.step_plan(pred, uids, batch, 3, opts, seed=0)
    n = np.array([plan["n"][u] for u in uids])
    assert not plan["warm"] and int(n.sum()) == 512 and n.min() >= 4 and n.max() <= 16 and len(set(n.tolist())) > 1
    a = np.array([plan["p_hat"][u] * (1 - plan["p_hat"][u]) for u in uids])
    want, _ = vip.vip_allocate(a * 0 + np.array([plan["p_hat"][u] for u in uids]), 512, 4, 16, order=vip.tie_order(64, 0, 3))
    assert n.tolist() == want.tolist(), "the plan is vip_allocate with the update's tie order"
    assert all(plan["seen"].values())
    assert _raises(ValueError, vip.step_plan, pred, uids[:63], batch[:63], 3, opts, 0)          # budget is not P G
    assert _raises(ValueError, vip.step_plan, pred, uids, batch[:63] + batch[:1], 3, opts, 0)   # an id twice
    assert _raises(ValueError, vip.step_plan, pred, uids[:63] + uids[:1], batch, 3, opts, 0)    # a uid twice
    assert _raises(KeyError, vip.step_plan, pred, uids, batch[:63] + ["nope"], 3, opts, 0)      # no embedding


# ---- 4. VIP's update ------------------------------------------------------------------------------------------------------

def _plan_of(n_by_prompt, p_hat=0.5, seen=False, G=8, lower=4, upper=16):
    uids = list(n_by_prompt)
    return {"step": 5, "prompts": uids, "ids": {u: f"id_{u}" for u in uids}, "n": dict(n_by_prompt),
            "p_hat": {u: p_hat for u in uids}, "seen": {u: seen for u in uids}, "n_star": {u: float(n) for u, n in n_by_prompt.items()},
            "warm": False, "ref_g": G, "lower": lower, "upper": upper, "budget": sum(n_by_prompt.values())}


def _batch_of(plan, rng, p=None, drop=(), pad=0):
    keys, score = [], []
    for j, u in enumerate(plan["prompts"]):
        for s in range(plan["n"][u]):
            if (u, s) in drop:
                continue
            keys.append(f"{u}_{s}_0")
            score.append(float(rng.uniform() < (0.5 if p is None else p[j])))
    order = rng.permutation(len(keys))
    keys, score = [keys[i] for i in order], [score[i] for i in order]
    ok = [True] * len(keys) + [False] * pad
    keys += keys[:pad]                                                # verl's padding rows repeat keys
    score += [1.0] * pad
    return keys, np.array(score), np.array(ok)


def test_update_advantages_and_sums():
    rng = np.random.default_rng(5)
    G = 8
    for trial in range(20):
        n_by = {f"u{j}": int(n) for j, n in enumerate(rng.integers(4, 17, 12))}
        plan = _plan_of(n_by)
        keys, score, ok = _batch_of(plan, rng, p=rng.uniform(0, 1, 12), pad=trial % 3)
        uids, sessions = vip.vip_rows(keys, ok)
        adv, info, s_vip, s_base, observed = vip.vip_update(uids, sessions, score, ok, plan)
        assert (adv[~ok] == 0).all() and info["answers"] == int(ok.sum()) and info["budget_used"] == sum(n_by.values())
        want_vip = want_base = 0.0
        for u, n in n_by.items():
            rows = np.array([i for i in range(len(keys)) if ok[i] and uids[i] == u])
            r = score[rows]
            assert len(rows) == n and _close(adv[rows], (r - r.mean()) * G / n), "advantage = (R - mean) G / n"
            assert _close(observed[f"id_{u}"], (r > 0).mean())
            want_vip += float((((r - r.mean()) * G / n) ** 2).sum())
            want_base += (G - 1) / (n - 1) * float(((r - r.mean()) ** 2).sum())
        assert _close(s_vip, want_vip) and _close(s_base, want_base)
        z = rng.normal(size=len(keys))                               # the loss divides by the P G answers of the base batch
        loss = float((adv * z).sum() / (len(n_by) * G))
        want = sum(float(((score[rows] - score[rows].mean()) * z[rows]).sum()) / len(rows) for rows in
                   (np.array([i for i in range(len(keys)) if ok[i] and uids[i] == u]) for u in n_by)) / len(n_by)
        assert _close(loss, want), "the loss forms the paper's estimate, every prompt at weight 1 / P"
        assert info["g_min"] == min(n_by.values()) and info["g_max"] == max(n_by.values())
        assert info["at_lower"] == sum(n == 4 for n in n_by.values()) and info["at_upper"] == sum(n == 16 for n in n_by.values())
    plan = _plan_of({f"u{j}": 8 for j in range(10)})                  # at n = G: the base algorithm's advantages exactly
    keys, score, ok = _batch_of(plan, rng)
    uids, sessions = vip.vip_rows(keys, ok)
    adv, info, s_vip, s_base, _ = vip.vip_update(uids, sessions, score, ok, plan)
    for u in plan["prompts"]:
        rows = np.array([i for i in range(len(keys)) if uids[i] == u])
        assert _close(adv[rows], score[rows] - score[rows].mean())
    assert _close(s_vip * 7 / 7, s_base * 1.0), "at n = G the two sums are equal"


def test_update_expected_ratio():
    """E[s_vip] / E[s_base] = sum G^2 (n - 1) / n^2 a / sum (G - 1) a: the ratio is VIP's objective over the uniform split's."""
    rng = np.random.default_rng(9)
    G, p = 8, np.array([0.03, 0.97, 0.5, 0.3, 0.8, 0.1])
    n_by = {"a": 4, "b": 4, "c": 16, "d": 12, "e": 8, "f": 4}
    plan = _plan_of(n_by)
    tot_v = tot_b = 0.0
    for _ in range(6000):
        keys, score, ok = _batch_of(plan, rng, p=p)
        uids, sessions = vip.vip_rows(keys, ok)
        _, _, s_vip, s_base, _ = vip.vip_update(uids, sessions, score, ok, plan)
        tot_v += s_vip
        tot_b += s_base
    a = p * (1 - p)
    n = np.array(list(n_by.values()), dtype=float)
    want = float((G ** 2 * (n - 1) / n ** 2 * a).sum() / ((G - 1) * a).sum())
    assert abs(tot_v / tot_b / want - 1) < 0.03, (tot_v / tot_b, want)


def test_update_short_failed_and_refusals():
    rng = np.random.default_rng(1)
    plan = _plan_of({"a": 6, "b": 4, "c": 5}, p_hat=0.25, seen=True)
    keys, score, ok = _batch_of(plan, rng, drop={("a", 2), ("c", 0), ("c", 1), ("c", 2), ("c", 3), ("c", 4)})
    uids, sessions = vip.vip_rows(keys, ok)
    adv, info, _, _, observed = vip.vip_update(uids, sessions, score, ok, plan)
    assert info["short"] == 2 and info["failed"] == 1 and "id_c" not in observed and info["rows_kept"] == 9
    rows_a = np.array([i for i in range(len(keys)) if uids[i] == "a"])
    assert _close(adv[rows_a], (score[rows_a] - score[rows_a].mean()) * 8 / 5), "a short prompt uses the answers it has"
    assert info["mae"] is not None and info["mae_unseen"] is None and _close(info["mae"], info["mae_seen"])
    plan = _plan_of({"a": 4})
    bad = [(["a_0_0", "a_0_0"], "twice"), (["a_4_0"], "session"), (["z_0_0"], "prompt"), (["a_0_1"], "output")]
    for keys, what in bad:
        ok = np.ones(len(keys), dtype=bool)
        def go(keys=keys, ok=ok):
            uids, sessions = vip.vip_rows(keys, ok)
            vip.vip_update(uids, sessions, np.zeros(len(keys)), ok, plan)
        assert _raises(ValueError, go), what
    assert _raises(ValueError, vip.vip_rows, ["a_0_0"], [True, True])


# ---- 5. the state on disk ---------------------------------------------------------------------------------------------------

def test_state_and_plan_files():
    rng = np.random.default_rng(2)
    tmp = tempfile.mkdtemp()
    try:
        ids = [f"m_{i}" for i in range(30)]
        emb = _unit(rng, 30, 5)
        pred = vip.VipPredictor.from_embeddings(ids, emb, vip.parse_spec(""))
        pred.update(ids[:8], rng.uniform(0, 1, 8))
        path = vip.save_state(tmp, 7, pred)
        assert os.path.basename(path) == "state_7.npz" and not [f for f in os.listdir(tmp) if ".tmp." in f]
        fresh = vip.VipPredictor.from_embeddings(ids, emb, vip.parse_spec(""))
        vip.load_state(tmp, 7, fresh)
        assert _close(fresh.mean, pred.mean, 0.0) and (fresh.seen == pred.seen).all() and fresh.updates == 1
        assert _raises(FileNotFoundError, vip.load_state, tmp, 8, fresh)
        os.rename(path, vip.state_path(tmp, 9))
        assert _raises(ValueError, vip.load_state, tmp, 9, fresh), "a file whose step is not its name's"
        vip.save_state(tmp, 7, pred)
        other = vip.VipPredictor.from_embeddings(ids[::-1], emb, vip.parse_spec(""))
        assert _raises(ValueError, vip.load_state, tmp, 7, other), "the state of other prompts"
        narrow = vip.VipPredictor.from_embeddings(ids, emb, vip.parse_spec("bandwidth=0.3"))
        assert _raises(ValueError, vip.load_state, tmp, 7, narrow), "the state of another bandwidth"
        plan = _plan_of({"a": 4, "b": 12})
        p = vip.save_plan(tmp, 7, plan, {"id_a": 0.25})
        got = json.load(open(p))
        assert got["step"] == 7 and [r["id"] for r in got["prompts"]] == ["id_a", "id_b"] and got["prompts"][1]["pass"] is None
        assert got["prompts"][0] == {"id": "id_a", "n": 4, "n_star": 4.0, "p_hat": 0.5, "seen": False, "pass": 0.25}
        np.savez(os.path.join(tmp, "e.npz"), ids=np.array(ids), emb=emb.astype(np.float32), meta=np.array(json.dumps({"model": "x"})))
        i2, e2, m2 = vip.load_embeddings(os.path.join(tmp, "e.npz"))
        assert i2 == ids and _close(e2, emb, 1e-6) and m2 == {"model": "x"}
        np.savez(os.path.join(tmp, "bad.npz"), ids=np.array(ids[:29] + ids[:1]), emb=emb)
        assert _raises(ValueError, vip.load_embeddings, os.path.join(tmp, "bad.npz"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- 6. a run, and the same run resumed ------------------------------------------------------------------------------------

def _toy(n=200, d=8, seed=0):
    rng = np.random.default_rng(seed)
    emb = _unit(rng, n, d)
    p_true = 1.0 / (1.0 + np.exp(-4.0 * (emb @ _unit(rng, 1, d)[0])))
    return [f"math_{i}" for i in range(n)], emb, p_true


def _batches(ids, steps, seed=0, P=64):
    """The dataloader's batches: each epoch a new order, P prompts per batch, the last part dropped (drop_last)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < steps:
        order = rng.permutation(len(ids))
        for b in range(len(ids) // P):
            out.append([ids[i] for i in order[b * P:(b + 1) * P]])
    return out[:steps]


def test_run_and_resume():
    ids, emb, p_true = _toy()
    index = {u: i for i, u in enumerate(ids)}
    opts = vip.parse_spec("warmup=5,bandwidth=0.27")   # the runs' width
    tmp = tempfile.mkdtemp()
    try:
        def run(first, last, pred, plans, rng):
            for step in range(first, last + 1):
                batch = batches[step - 1]
                uids = [f"t{step}_{j}" for j in range(64)]
                plan = vip.step_plan(pred, uids, batch, step, opts, seed=3)
                plans[step] = plan
                keys, score = [], []
                for u, i in zip(uids, batch):
                    for s in range(plan["n"][u]):
                        keys.append(f"{u}_{s}_0")
                        score.append(float(rng.uniform() < p_true[index[i]]))
                ok = np.ones(len(keys), dtype=bool)
                rows_u, sessions = vip.vip_rows(keys, ok)
                _, info, _, _, observed = vip.vip_update(rows_u, sessions, np.array(score), ok, plan)
                assert info["budget_used"] == 512 and info["answers"] == 512
                pred.update(list(observed), list(observed.values()))
                vip.save_state(tmp, step, pred)
        batches = _batches(ids, 40)
        full, plans_a = vip.VipPredictor.from_embeddings(ids, emb, opts), {}
        run(1, 40, full, plans_a, np.random.default_rng(100))
        assert all(plans_a[s]["warm"] for s in range(1, 6)) and not any(plans_a[s]["warm"] for s in range(6, 41))
        late = np.mean([abs(plans_a[s]["p_hat"][u] - p_true[index[plans_a[s]["ids"][u]]]) for s in range(30, 41) for u in plans_a[s]["prompts"]])
        assert late < 0.2, f"the predictions approach the true pass rates ({late:.3f})"
        # the same run from the state after update 25: the same answers would give the same plans
        resumed = vip.VipPredictor.from_embeddings(ids, emb, opts)
        vip.load_state(tmp, 25, resumed)
        for step in range(26, 41):
            p = vip.step_plan(resumed, plans_a[step]["prompts"], batches[step - 1], step, opts, seed=3)
            assert p["n"] == plans_a[step]["n"] and _close(list(p["p_hat"].values()), list(plans_a[step]["p_hat"].values()), 0.0)
            vip.load_state(tmp, step, resumed)                        # follow the run's observations
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- 7. the trainer's methods ---------------------------------------------------------------------------------------------

class _T:
    """A stand-in for a torch tensor, over numpy: the operations the trainer's VIP methods use."""

    device = "cpu"

    def __init__(self, a):
        self.a = np.asarray(a)

    shape = property(lambda self: self.a.shape)
    dtype = property(lambda self: self.a.dtype)

    def sum(self, dim=None):
        return _T(self.a.sum(axis=dim))

    def float(self):
        return _T(self.a.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def unsqueeze(self, d):
        return _T(np.expand_dims(self.a, d))

    def to(self, dtype):
        return _T(self.a.astype(dtype))

    def __mul__(self, o):
        return _T(self.a * (o.a if isinstance(o, _T) else o))

    def copy_(self, o):
        self.a[...] = o.a if isinstance(o, _T) else o
        return self

    def data_ptr(self):
        return self.a.__array_interface__["data"][0]


_torch = types.SimpleNamespace(int64=np.int64, tensor=lambda x, dtype=None: _T(np.asarray(x, dtype=dtype)),
                               zeros=lambda n, dtype=None: _T(np.zeros(n, dtype=dtype)),
                               as_tensor=lambda x, dtype=None, device=None: _T(np.asarray(x, dtype=dtype)))


class _Cfg(types.SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class _ReplayBuffer:
    filter_groups_metric = None
    sync_refill_failed_groups = False


class _NTD:
    """tensordict's NonTensorData: the value under .data."""

    def __init__(self, data):
        self.data = data


_VIP_METHODS = ("_vip_opts", "_vip_check", "_vip_predictor", "_vip_plain", "_vip_ids", "_vip_first", "_vip")


def _trainer_class():
    """The trainer's VIP methods, taken from its text and run against stand-ins for torch, the config and the buffers."""
    src = open(_TRAINER).read()
    tree = ast.parse(src)
    funcs, agn_vars = {}, None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _VIP_METHODS:
            funcs[node.name] = ast.get_source_segment(src, node)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_VIP_AGN_VARS" for t in node.targets):
            agn_vars = ast.literal_eval(node.value)
    assert set(funcs) == set(_VIP_METHODS) and agn_vars, (sorted(funcs), agn_vars)
    names = {n: getattr(vip, n) for n in dir(vip) if not n.startswith("__")}
    ns = {"os": os, "np": np, "torch": _torch, "TensorDict": object, "DataProto": object, "KVBatchMeta": object,
          "ReplayBuffer": _ReplayBuffer, "NonTensorData": _NTD, **names}
    body = {"_VIP_AGN_VARS": agn_vars}
    for name, seg in funcs.items():
        code = re.sub(r"(?m)^(\s*)from verl\.trainer\.ppo\.vip import .*$", r"\1pass", textwrap.dedent(seg))
        exec(code, ns)
        body[name] = staticmethod(ns[name]) if name == "_vip_plain" else ns[name]
    return type("Trainer", (), body)


def _config(**over):
    actor = _Cfg(loss_agg_mode="seq-mean-token-sum-norm", ppo_mini_batch_size=64, ppo_epochs=1)
    cfg = _Cfg(data=_Cfg(train_batch_size=64, seed=3),
               actor_rollout_ref=_Cfg(actor=actor, rollout=_Cfg(n=8)),
               algorithm=_Cfg(adv_estimator="grpo", norm_adv_by_std_in_grpo=False, use_kl_in_reward=False),
               skip=_Cfg(rollout_tq=_Cfg(enable=False)))
    for path, val in over.items():
        obj = cfg
        *head, last = path.split(".")
        for h in head:
            obj = getattr(obj, h)
        setattr(obj, last, val)
    return cfg


def _trainer(cls, step, n_train=200, **over):
    t = cls()
    t.config, t.global_steps, t.trainer_mode, t.parameter_sync_step = _config(**over), step, "sync", 1
    t.use_critic, t.replay_buffer, t.train_dataset = False, _ReplayBuffer(), list(range(n_train))
    return t


def _prompt_batch(ids, wrap):
    sources = [i.rsplit("_", 1)[0] for i in ids]
    index = [int(i.rsplit("_", 1)[1]) for i in ids]
    index = [_NTD(np.int64(x)) if wrap else np.int64(x) for x in index]
    return {"uid": [str(uuid.uuid4()) for _ in ids], "data_source": sources, "index": index}


def _generated(batch, p_of, rng, L=6, pad=2, same_returns=True):
    keys, score_rows, mask_rows = [], [], []
    for u, n in zip(batch["uid"], batch["__rollout_n__"].a.tolist()):
        for s in range(n):
            keys.append(f"{u}_{s}_0")
            k = int(rng.integers(1, L + 1))
            m = np.zeros(L, dtype=np.float32)
            m[:k] = 1
            sc = np.zeros(L, dtype=np.float32)
            sc[k - 1] = float(rng.uniform() < p_of[u])
            score_rows.append(sc)
            mask_rows.append(m)
    order = rng.permutation(len(keys))
    keys = [keys[i] for i in order] + [keys[0]] * pad
    score = np.array([score_rows[i] for i in order] + [np.zeros(L, np.float32)] * pad)
    mask = np.array([mask_rows[i] for i in order] + [np.zeros(L, np.float32)] * pad)
    tags = [{"is_padding": False} for _ in order] + [{"is_padding": True}] * pad
    adv = _T(np.full(mask.shape, 9.0, dtype=np.float32))
    ret = adv if same_returns else _T(np.full(mask.shape, 7.0, dtype=np.float32))
    data = types.SimpleNamespace(batch={"advantages": adv, "returns": ret, "token_level_scores": _T(score), "response_mask": _T(mask)})
    return data, types.SimpleNamespace(keys=keys, tags=tags)


class _Env:
    def __init__(self, **env):
        self.env = env

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in list(os.environ) if k.startswith("GRPO_")}
        for k in self.old:
            os.environ.pop(k)
        os.environ.update(self.env)

    def __exit__(self, *exc):
        for k in [k for k in os.environ if k.startswith("GRPO_")]:
            os.environ.pop(k)
        os.environ.update({k: v for k, v in self.old.items() if v is not None})


def test_trainer_methods():
    cls = _trainer_class()
    ids, emb, p_true = _toy()
    index = {u: i for i, u in enumerate(ids)}
    tmp = tempfile.mkdtemp()
    try:
        epath = os.path.join(tmp, "embed.npz")
        np.savez(epath, ids=np.array(ids), emb=emb.astype(np.float32), meta=np.array(json.dumps({"model": "toy"})))
        sdir = os.path.join(tmp, "ckpt", "vip")
        env = {"GRPO_VIP": "budget=512,ref_g=8,lower=4,upper=16,warmup=3,bandwidth=0.27", "GRPO_VIP_EMBED": epath,
               "GRPO_VIP_STATE_DIR": sdir}
        batches = _batches(ids, 12, seed=4)
        rng = np.random.default_rng(8)
        with _Env(**env):
            t = _trainer(cls, 1)
            plans = {}
            for step in range(1, 13):
                t.global_steps = step
                b = _prompt_batch(batches[step - 1], wrap=step % 2 == 0)
                out = t._vip_first(b)
                assert out is b and out["__session_offset__"].a.tolist() == [0] * 64
                n = out["__rollout_n__"].a
                assert int(n.sum()) == 512 and (set(n.tolist()) == {8}) == (step <= 3)
                plans[step] = t._vip_now
                assert [t._vip_now["ids"][u] for u in b["uid"]] == batches[step - 1], "the ids are <data_source>_<index>"
                p_of = {u: p_true[index[i]] for u, i in zip(b["uid"], batches[step - 1])}
                data, kv = _generated(out, p_of, rng, same_returns=step % 3 != 0)
                metrics = {}
                t._vip(data, kv, metrics)
                adv, ret = data.batch["advantages"].a, data.batch["returns"].a
                score = data.batch["token_level_scores"].a.sum(-1)
                mask = data.batch["response_mask"].a
                for u in b["uid"]:
                    rows = [i for i, k in enumerate(kv.keys) if not kv.tags[i]["is_padding"] and k.rsplit("_", 2)[0] == u]
                    r = score[rows]
                    want = ((r - r.mean()) * 8 / len(rows))[:, None] * mask[rows]
                    assert _close(adv[rows], want, 1e-6) and _close(ret[rows], want, 1e-6)
                assert (adv[-2:] == 0).all() and (ret[-2:] == 0).all(), "padding rows carry no gradient"
                assert metrics["continual/vip_budget_used"] == 512 and metrics["continual/vip_answers"] == 512
                assert metrics["continual/vip_warm"] == int(step <= 3) and metrics["continual/vip_updates"] == step
                assert os.path.isfile(vip.state_path(sdir, step)) and os.path.isfile(os.path.join(sdir, f"plan_{step}.json"))
                assert t._vip_now is None
                assert _raises(RuntimeError, t._vip, data, kv, {}), "a batch that VIP did not plan"
            # a run resumed before update 9 continues from the state after update 8
            r = _trainer(cls, 9)
            t.global_steps = 9
            b = _prompt_batch(batches[8], wrap=False)
            r._vip_first(dict(b))
            got = vip.VipPredictor.from_embeddings(ids, emb, vip.parse_spec(env["GRPO_VIP"]))
            vip.load_state(sdir, 8, got)
            assert _close(r._vip_pred.mean, got.mean, 0.0) and r._vip_pred.updates == 8
            want = vip.step_plan(got, b["uid"], batches[8], 9, vip.parse_spec(env["GRPO_VIP"]), seed=3)
            assert r._vip_now["n"] == want["n"], "the resumed run plans as the run did"
            os.remove(vip.state_path(sdir, 10))
            assert _raises(FileNotFoundError, _trainer(cls, 11)._vip_first, dict(b)), "no state for the resume"
            assert _raises(ValueError, _trainer(cls, 1, n_train=201)._vip_first, dict(b)), "more training prompts than embeddings"
            assert _trainer(cls, 1, n_train=199)._vip_first(dict(b)) is not None, "a filtered training set only warns"
            for over, extra in (({"algorithm.adv_estimator": "gae"}, {}), ({"algorithm.norm_adv_by_std_in_grpo": True}, {}),
                                ({"actor_rollout_ref.actor.loss_agg_mode": "token-mean"}, {}), ({"actor_rollout_ref.rollout.n": 16}, {}),
                                ({"data.train_batch_size": 32}, {}), ({"actor_rollout_ref.actor.ppo_epochs": 2}, {}),
                                ({"algorithm.use_kl_in_reward": True}, {}), ({"skip.rollout_tq.enable": True}, {}),
                                ({}, {"GRPO_AG_TRIGGER": "entropy"}), ({}, {"GRPO_ADAPTIVE_G": "screen=4"})):
                with _Env(**env, **extra):
                    bad = _trainer(cls, 1, **over)
                    assert _raises(ValueError, bad._vip_first, dict(b)), (over, extra)
            for missing in ("GRPO_VIP_EMBED", "GRPO_VIP_STATE_DIR"):
                with _Env(**{k: v for k, v in env.items() if k != missing}):
                    assert _raises(ValueError, _trainer(cls, 1)._vip_first, dict(b)), missing
            bad = _trainer(cls, 1)
            bad.trainer_mode = "async"
            assert _raises(ValueError, bad._vip_first, dict(b))
            bad = _trainer(cls, 1)
            bad.use_critic = True
            assert _raises(ValueError, bad._vip_first, dict(b))
            bad = _trainer(cls, 1)
            bad.replay_buffer = types.SimpleNamespace(filter_groups_metric=None, sync_refill_failed_groups=False)
            assert _raises(ValueError, bad._vip_first, dict(b)), "another replay buffer"
        with _Env():                                                  # without GRPO_VIP nothing happens
            t = _trainer(cls, 1)
            b = _prompt_batch(batches[0], wrap=False)
            assert t._vip_first(b) is b and "__rollout_n__" not in b and t._vip_now is None
            b["__rollout_n__"] = _torch.tensor([8] * 64, dtype=np.int64)
            data, kv = _generated(b, {u: 0.5 for u in b["uid"]}, rng)
            assert t._vip(data, kv, {}) is None and (data.batch["advantages"].a == 9.0).all()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_trainer_call_sites():
    src = open(_TRAINER).read()
    tree = ast.parse(src)
    seg = {n.name: ast.get_source_segment(src, n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    s = seg["_add_batch_to_generate"]
    i, j, k = s.index("self._agn_first_round(batch)"), s.index("self._vip_first(batch)"), s.index("self._submit_batch_to_rollout(batch)")
    assert i < j < k, "VIP's plan comes after AGN's first round and before the submission"
    s = seg["_compute_advantage"]
    i, j, k = s.index("self._agn(data, batch, metrics)"), s.index("self._vip(data, batch, metrics)"), s.index("tq.kv_batch_put(")
    assert i < j < k, "VIP's update comes after AGN's and before the advantages are written back"
    used = set(re.findall(r'"(GRPO_[A-Z0-9_]+)"', seg["_agn"])) | set(re.findall(r'"(GRPO_[A-Z0-9_]+)"', seg["_agn_trigger"]))
    agn_vars = [ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "_VIP_AGN_VARS" for t in n.targets)][0]
    assert used <= set(agn_vars), f"AGN reads variables that VIP does not refuse: {sorted(used - set(agn_vars))}"


# ---- 8. the launcher ------------------------------------------------------------------------------------------------------------

def _launcher_setup(tmp):
    model = os.path.join(tmp, "Qwen3-0.6B-Base")
    os.makedirs(model)
    open(os.path.join(model, "config.json"), "w").write("{}")
    for f in ("train.parquet", "val.parquet", "embed.npz"):
        open(os.path.join(tmp, f), "w").write("x")
    stub = os.path.join(tmp, "stub.sh")      # prints its arguments and the variables, trains nothing
    open(stub, "w").write('#!/bin/bash\necho "STUB ARGS $*"\nenv | grep -E "^GRPO_" | sort | sed "s/^/STUB ENV /"\n')
    os.chmod(stub, 0o755)

    def run(out, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith(("GRPO_", "TRIGGER_", "EXTRA_OVERRIDES", "SAMPLER", "VIP_"))}
        e = {**base, "MODEL": model, "TRAIN": os.path.join(tmp, "train.parquet"), "VAL": os.path.join(tmp, "val.parquet"),
             "OUT": os.path.join(tmp, out), "ALGO": "drgrpo", "STAGE": "vip", "VIP_EMBED": os.path.join(tmp, "embed.npz"),
             "PYTHON": stub, **env}
        e = {k: v for k, v in e.items() if v is not None}
        return subprocess.run(["bash", _LAUNCHER], env=e, capture_output=True, text=True).stdout
    return run


def _env_of(o):
    return dict(line[len("STUB ENV "):].split("=", 1) for line in o.splitlines() if line.startswith("STUB ENV "))


def _args_of(o):
    return o.split("STUB ARGS ")[1].split("\n")[0].split()


def test_the_launchers_vip_stage():
    tmp = tempfile.mkdtemp()
    try:
        run = _launcher_setup(tmp)
        o = run("v")
        env = _env_of(o)
        out = os.path.realpath(os.path.join(tmp, "v"))
        assert env == {"GRPO_VIP": "budget=512,ref_g=8,lower=4,upper=16,warmup=20,bandwidth=0.27",
                       "GRPO_VIP_EMBED": os.path.realpath(os.path.join(tmp, "embed.npz")),
                       "GRPO_VIP_STATE_DIR": os.path.join(out, "ckpt", "vip")}, env
        vip.parse_spec(env["GRPO_VIP"])
        args = _args_of(o)
        assert "actor_rollout_ref.rollout.n=8" in args and not [a for a in args if "optim.optimizer" in a or "override_optimizer" in a]
        assert "data.train_batch_size=64" in args and "actor_rollout_ref.actor.optim.lr=3e-6" in args
        assert open(os.path.join(out, "stage")).read() == "drgrpo:vip\n" and open(os.path.join(out, "sampler")).read() == "vip\n"
        assert "VIP's allocation of 512 answers" in o
        o = run("v")                                                    # the same line again: continues
        assert "STUB ARGS" in o, o
        o = run("w", VIP_WARMUP="2")
        assert _env_of(o)["GRPO_VIP"].endswith("warmup=2,bandwidth=0.27"), o
        refusals = [("a", {"VIP_WARMUP": "x"}, "VIP_WARMUP must be a whole number"),
                    ("b", {"ALGO": "ppo"}, "STAGE=vip runs on Dr. GRPO only"),
                    ("c", {"SAMPLER": "two_round"}, "STAGE=vip has its own sampler"),
                    ("d", {"VIP_EMBED": None}, "STAGE=vip needs VIP_EMBED"),
                    ("e", {"VIP_EMBED": os.path.join(tmp, "nope.npz")}, "ERROR: no")]
        for out_name, env_over, msg in refusals:
            o = run(out_name, **env_over)
            assert msg in o and "STUB" not in o, (out_name, o)
        d = os.path.join(tmp, "base_folder")
        os.makedirs(d)
        open(os.path.join(d, "stage"), "w").write("drgrpo:base\n")
        o = run("base_folder")
        assert "cannot continue as 'drgrpo:vip'" in o and "STUB" not in o, o
        o = run("plain0", STAGE="plain", VIP_EMBED=None)                # the other stages carry no VIP variable
        assert "STUB ARGS" in o and not [k for k in _env_of(o) if k.startswith("GRPO_VIP")], o
        o = run("base0", STAGE="base", VIP_EMBED=os.path.join(tmp, "embed.npz"))
        assert "GRPO_AG_TRIGGER" in _env_of(o) and not [k for k in _env_of(o) if k.startswith("GRPO_VIP")], o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- 9. the embedding script ------------------------------------------------------------------------------------------------

def test_embedding_script_text_and_recipe():
    emb_mod = _load("examples/agn/vip_embed.py", "vip_embed")
    tmp = tempfile.mkdtemp()
    try:
        d = os.path.join(tmp, "m")
        os.makedirs(os.path.join(d, "1_Pooling"))
        mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]
        json.dump(mods, open(os.path.join(d, "modules.json"), "w"))
        pool = {"word_embedding_dimension": 384, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True,
                "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False}
        json.dump(pool, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
        json.dump({"max_seq_length": 256, "do_lower_case": False}, open(os.path.join(d, "sentence_bert_config.json"), "w"))
        assert emb_mod.check_recipe(d) == 256
        json.dump({**pool, "pooling_mode_cls_token": True}, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
        assert _raises(ValueError, emb_mod.check_recipe, d)
        json.dump(mods[:2], open(os.path.join(d, "modules.json"), "w"))
        assert _raises(ValueError, emb_mod.check_recipe, d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        import pandas as pd
    except ImportError:
        print("pandas not installed: the embedding script's text part is not tested")
        return
    ins = emb_mod.INSTRUCTION
    df = pd.DataFrame({"data_source": ["DigitalLearningGmbH/MATH-lighteval"] * 3,
                       "prompt": [[{"role": "user", "content": "What is $1+1$?" + ins}],
                                  [{"role": "user", "content": "  Solve $x^2=4$.\n" + ins + "\n"}],
                                  [{"role": "user", "content": "Find $y$." + ins}]],
                       "extra_info": [{"index": 5, "split": "train"}, {"index": 12, "split": "train"}, {"index": 7, "split": "train"}]})
    path = os.path.join(tempfile.mkdtemp(), "t.parquet")
    df.to_parquet(path)
    ids, texts = emb_mod.ids_and_questions(pd.read_parquet(path))
    assert ids == ["DigitalLearningGmbH/MATH-lighteval_5", "DigitalLearningGmbH/MATH-lighteval_12", "DigitalLearningGmbH/MATH-lighteval_7"]
    assert texts == ["What is $1+1$?", "Solve $x^2=4$.", "Find $y$."], texts
    bad = df.copy()
    bad.at[2, "prompt"] = [{"role": "user", "content": "Find $y$."}]
    assert _raises(ValueError, emb_mod.ids_and_questions, bad)
    bad = df.copy()
    bad.at[2, "extra_info"] = {"index": 5, "split": "train"}
    assert _raises(ValueError, emb_mod.ids_and_questions, bad)
    bad = df.copy()
    bad.at[0, "prompt"] = [{"role": "system", "content": "x" + ins}]
    assert _raises(ValueError, emb_mod.ids_and_questions, bad)
    shutil.rmtree(os.path.dirname(path), ignore_errors=True)


if __name__ == "__main__":
    import sys

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"all {n} tests passed")
    sys.exit(0)
