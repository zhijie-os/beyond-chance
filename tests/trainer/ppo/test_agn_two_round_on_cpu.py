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
"""Tests of the two-round sampler's functions in verl/trainer/ppo/agn.py (numpy only).

    pytest tests/trainer/ppo/test_agn_two_round_on_cpu.py     or     python tests/trainer/ppo/test_agn_two_round_on_cpu.py
"""

import importlib.util
import os
import tempfile

import numpy as np

try:
    import pytest
except ImportError:                                              # run without pytest
    import contextlib
    import types

    def _parametrize(name, values):
        def deco(fn):
            fn.pytestmark = [types.SimpleNamespace(name="parametrize", args=(name, values))]
            return fn
        return deco

    @contextlib.contextmanager
    def _raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"{exc.__name__} not raised")

    pytest = types.SimpleNamespace(mark=types.SimpleNamespace(parametrize=_parametrize), raises=_raises)

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "verl", "trainer", "ppo", "agn.py")
_spec = importlib.util.spec_from_file_location("agn", _PATH)   # loaded from its file: no torch or ray needed
agn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agn)

P, G, S = 64, 8, 4


def uid(i):
    return f"{i:08x}-4c1e-9a7b-{i:012x}"                       # shaped like verl's uuid4 prompt ids


def rates(rng, p):
    """A plateau-like mix of pass rates: some prompts mixed, most almost always right or almost always wrong."""
    kind = rng.random(p)
    middle, easy, hard = rng.uniform(0.1, 0.9, p), rng.uniform(0.97, 1.0, p), rng.uniform(0.0, 0.02, p)
    return np.where(kind < 0.4, middle, np.where(kind < 0.75, easy, hard))


def two_rounds(seed, p=P, g=G, s=S, pad=0, skip=()):
    """The answers the two rounds draw for p prompts, as the trainer's batch holds them: the first round (sessions 0 .. s - 1)
    of every prompt, the screen's plan, the second round (sessions s .. G_q - 1) of the undecided prompts, the rows shuffled,
    then `pad` padding rows. skip: (prompt index, session) pairs whose generation failed. Returns (prompts, keys, score, ok,
    plan)."""
    rng = np.random.default_rng(seed)
    pr = rates(rng, p)
    prompts = [uid(i) for i in range(p)]
    keys1, sc1 = [], []
    for i, u in enumerate(prompts):
        for j in range(s):
            r = float(rng.random() < pr[i])
            if (i, j) not in skip:
                keys1.append(f"{u}_{j}_0")
                sc1.append(r)
    plan = agn.two_round_plan(prompts, keys1, sc1, screen=s, ref_g=g)
    keys, sc = list(keys1), list(sc1)
    for u in plan["undecided"]:
        i = prompts.index(u)
        for j in range(s, plan["g"][u]):
            r = float(rng.random() < pr[i])
            if (i, j) not in skip:
                keys.append(f"{u}_{j}_0")
                sc.append(r)
    order = rng.permutation(len(keys))
    keys, sc = [keys[k] for k in order], np.asarray(sc)[order]
    ok = np.ones(len(keys), dtype=bool)
    if pad:
        keys += [f"pad{seed:x}_{k}_0" for k in range(pad)]
        sc = np.concatenate([sc, np.zeros(pad)])
        ok = np.concatenate([ok, np.zeros(pad, dtype=bool)])
    return prompts, keys, sc, ok, plan


def by_prompt(keys, ok):
    out = {}
    for i, k in enumerate(keys):
        if ok[i]:
            u, sess, _ = agn.key_fields(k)
            out.setdefault(u, {})[sess] = i
    return out


@pytest.mark.parametrize("seed", range(10))
def test_plan_follows_equation_10(seed):
    prompts, keys, sc, ok, plan = two_rounds(seed)
    rows = by_prompt(keys, ok)
    n_d = len(plan["decided_right"]) + len(plan["decided_wrong"])
    assert n_d + len(plan["undecided"]) == P and not plan["failed"]
    for u in prompts:
        right = [sc[rows[u][j]] > 0 for j in range(S)]
        assert plan["right"][u] == right
        if all(right):
            assert u in plan["decided_right"]
        elif not any(right):
            assert u in plan["decided_wrong"]
        else:
            assert u in plan["undecided"] and plan["g"][u] == G + (G - S) * n_d // len(plan["undecided"])
            assert sorted(rows[u]) == list(range(plan["g"][u]))          # the screen and the second round, sessions in order
    total = S * n_d + sum(plan["g"].values())
    assert P * G - len(plan["undecided"]) < total <= P * G               # the floor leaves fewer than |U| answers unused
    assert plan["undecided"] == [u for u in prompts if u in plan["undecided"]]   # the prompts' order is kept


def test_plan_small_cases():
    a, b, c, d, e = (uid(i) for i in range(5))
    keys = [f"{u}_{j}_0" for u in (a, b, c, d) for j in range(4)]
    sc = [1, 1, 1, 1] + [0, 0, 0, 0] + [1, 0, 1, 0] + [0, 1, 0, 0]
    plan = agn.two_round_plan([a, b, c, d], keys, sc)
    assert plan["decided_right"] == [a] and plan["decided_wrong"] == [b] and plan["undecided"] == [c, d]
    assert plan["g"] == {c: 12, d: 12}                                 # 8 + floor(4 x 2 / 2): all 32 answers used
    # three undecided, one decided: G_q = 8 + floor(4 / 3) = 9, and one answer of the budget stays unused
    keys = [f"{u}_{j}_0" for u in (a, b, c, d) for j in range(4)]
    sc = [1, 1, 1, 1] + [1, 0, 0, 0] + [1, 0, 1, 0] + [0, 1, 0, 0]
    plan = agn.two_round_plan([a, b, c, d], keys, sc)
    assert plan["g"] == {b: 9, c: 9, d: 9} and 4 + 27 == 31
    # DAPO's shaped scores: right when > 0 (a correct answer near the length limit can score below 1, a wrong one below 0)
    sc = [0.7, 1.0, 0.2, 0.9] + [-1.0, -1.2, -1.0, -1.0] + [1.0, -1.0, 0.5, -1.3] + [1.0, 1.0, 1.0, 1.0]
    plan = agn.two_round_plan([a, b, c, d], keys, sc)
    assert plan["decided_right"] == [a, d] and plan["decided_wrong"] == [b] and plan["undecided"] == [c]
    assert plan["g"] == {c: 8 + 4 * 3}
    # every prompt decided: no second round
    plan = agn.two_round_plan([a, b], keys[:8], [1] * 4 + [0] * 4)
    assert plan["undecided"] == [] and plan["g"] == {}
    # a prompt with a failed session in its screen is neither decided nor undecided
    plan = agn.two_round_plan([a, b, e], keys[:7], [1, 0, 1, 1, 0, 0, 0])
    assert plan["failed"] == [b, e] and plan["undecided"] == [a] and plan["g"] == {a: 8}


def test_plan_refuses_what_the_first_round_cannot_hold():
    a, b = uid(1), uid(2)
    good = [f"{a}_{j}_0" for j in range(4)]
    for keys, prompts in (([f"{uid(9)}_0_0"], [a]),               # an answer of no prompt of the update
                          ([f"{a}_0_1"], [a]),                    # a second output of a session
                          ([f"{a}_4_0"], [a]),                    # a session beyond the screen
                          ([f"{a}_0_0", f"{a}_0_0"], [a]),        # a session twice
                          (good, [a, a])):                        # a prompt twice
        with pytest.raises(ValueError):
            agn.two_round_plan(prompts, keys, [1.0] * len(keys))
    for s, g in ((1, 8), (8, 8), (9, 8)):
        with pytest.raises(ValueError):
            agn.two_round_plan([a], good, [1, 0, 1, 0], screen=s, ref_g=g)
    with pytest.raises(ValueError):
        agn.two_round_plan([a, b], good, [1, 0, 1])                # keys and scores of different lengths


def test_rows_and_screen_rows():
    prompts, keys, sc, ok, plan = two_rounds(3, pad=5, skip={(0, 2)})
    uids, sess = agn.two_round_rows(keys, ok)
    assert all(uids[i] is None and sess[i] == -1 for i in np.flatnonzero(~ok))
    for i in np.flatnonzero(ok):
        u, s_, _ = agn.key_fields(keys[i])
        assert uids[i] == u and sess[i] == s_
    scr = agn.two_round_screen_rows(uids, sess, ok, plan)
    want = sorted(i for i in np.flatnonzero(ok) if sess[i] < S and uids[i] in plan["right"])
    assert list(scr) == want and prompts[0] in plan["failed"]
    assert not any(uids[i] == prompts[0] for i in scr)                # the failed prompt's screen is not judged
    with pytest.raises(ValueError):
        agn.two_round_rows([f"{uid(1)}_0_1"], [True])


@pytest.mark.parametrize("seed", range(6))
def test_update_dr_grpo(seed):
    prompts, keys, sc, ok, plan = two_rounds(seed, pad=7)
    uids, sess = agn.two_round_rows(keys, ok)
    adv, info, s_agn, s_base = agn.two_round_update(uids, sess, sc, ok, plan, "grpo")
    rows = by_prompt(keys, ok)
    want = np.zeros(len(keys))
    for u in plan["undecided"]:
        idx = list(rows[u].values())
        r = sc[idx]
        want[idx] = (G - 1) / (len(idx) - 1) * (r - r.mean())
    assert np.allclose(adv, want) and np.all(adv[~ok] == 0)
    assert np.isclose(s_agn, (want ** 2).sum())
    base = 0.0
    for u in prompts:
        r = sc[[rows[u][j] for j in range(S)]]
        base += (G - 1) / (S - 1) * ((r - r.mean()) ** 2).sum()
    assert np.isclose(s_base, base)
    assert info["groups"] == P and info["live"] == len(plan["undecided"]) and info["answers"] == int(ok.sum())
    assert info["budget_used"] == info["answers"] and info["rows_kept"] == sum(len(rows[u]) for u in plan["undecided"])
    assert info["decided"] + info["live"] == P and info["short"] == info["failed"] == 0


@pytest.mark.parametrize("seed", range(4))
def test_update_dapo_and_ppo(seed):
    prompts, keys, sc, ok, plan = two_rounds(seed, pad=3)
    rng = np.random.default_rng(seed + 100)
    shaped = np.where(sc > 0, 1.0, -1.0) - 0.3 * rng.random(len(sc)) * (rng.random(len(sc)) < 0.2)
    shaped[~ok] = 0.0
    plan_d = agn.two_round_plan(prompts, [k for k, o in zip(keys, ok) if o and agn.key_fields(k)[1] < S],
                                [x for x, k, o in zip(shaped, keys, ok) if o and agn.key_fields(k)[1] < S])
    assert plan_d["right"] == plan["right"]                           # the penalty never moves a score across 0 here
    uids, sess = agn.two_round_rows(keys, ok)
    rows = by_prompt(keys, ok)
    adv, info, s_agn, s_base = agn.two_round_update(uids, sess, shaped, ok, plan, "grpo", std=True)
    for u in prompts:
        idx = list(rows[u].values())
        if u in plan["undecided"]:
            r = shaped[idx]
            assert np.allclose(adv[idx], (G - 1) / (len(idx) - 1) * (r - r.mean()) / (r.std(ddof=1) + 1e-6))
        else:
            assert np.all(adv[idx] == 0)
    assert np.isclose(s_agn, (adv ** 2).sum()) and s_base == P * (G - 1)
    # PPO: multipliers G / G_q on the undecided prompts' rows, the sums from the rows' energies
    e = rng.uniform(0.5, 3.0, len(keys)) * ok
    mult, _, s_agn, s_base = agn.two_round_update(uids, sess, sc, ok, plan, "ppo", row_energy=e)
    for u in prompts:
        idx = list(rows[u].values())
        assert np.all(mult[idx] == (G / len(idx) if u in plan["undecided"] else 0.0))
    assert np.isclose(s_agn, (mult ** 2 * e).sum())
    assert np.isclose(s_base, sum(G / S * e[[rows[u][j] for j in range(S)]].sum() for u in prompts))
    with pytest.raises(ValueError):
        agn.two_round_update(uids, sess, sc, ok, plan, "ppo")         # PPO needs the energies
    with pytest.raises(ValueError):
        agn.two_round_update(uids, sess, sc, ok, plan, "ppo", std=True, row_energy=e)


def emulated(prompts, keys, sc, ok, plan, n=32, seed=0):
    """The same answers in the emulation's batch: n rows per prompt, the two rounds' answers first in session order, then
    unused extra answers. Returns the emulation's uids, correct, ok and the map from its rows to the two-round batch's rows."""
    rng = np.random.default_rng(seed)
    rows = by_prompt(keys, ok)
    e_uids, e_sc, back = [], [], []
    for u in prompts:
        for j in sorted(rows[u]):
            e_uids.append(u)
            e_sc.append(sc[rows[u][j]])
            back.append(rows[u][j])
        for _ in range(n - len(rows[u])):
            e_uids.append(u)
            e_sc.append(float(rng.random() < 0.5))
            back.append(-1)
    return e_uids, np.asarray(e_sc), np.ones(len(e_uids), dtype=bool), np.asarray(back)


def test_update_equals_the_emulation_without_leftover():
    """With no leftover answer ((G - s)|D| a multiple of |U|) the two-round update is the emulation's with the weights' n / G
    taken out: the advantages and multipliers by G / n, the sums by (G / n)^2. The emulation reads the screen and the kept
    rows in batch order here (seed None)."""
    found = 0
    for seed in range(60):
        prompts, keys, sc, ok, plan = two_rounds(seed, p=16)
        n_d = 16 - len(plan["undecided"])
        if not plan["undecided"] or ((G - S) * n_d) % len(plan["undecided"]) or max(plan["g"].values()) > 32:
            continue
        found += 1
        uids, sess = agn.two_round_rows(keys, ok)
        e_uids, e_sc, e_ok, back = emulated(prompts, keys, sc, ok, plan)
        opts = agn.parse_spec(f"screen={S},budget={16 * G},ref_g={G}")
        e_adv, e_info, e_agn, e_base = agn.agn_update(e_uids, e_sc, e_ok, opts, on=True, seed=None, mode="grpo", n_gen=32)
        adv, info, s_agn, s_base = agn.two_round_update(uids, sess, sc, ok, plan, "grpo")
        kept = back >= 0
        assert np.allclose(adv[back[kept]], e_adv[kept] * G / 32) and np.all(e_adv[~kept] == 0)
        assert np.isclose(s_agn, e_agn * (G / 32) ** 2) and np.isclose(s_base, e_base * (G / 32) ** 2)
        assert sorted(info["g_live"]) == sorted(e_info["g_live"]) and info["budget_used"] == e_info["budget_used"]
        e = np.random.default_rng(seed).uniform(0.5, 2.0, len(keys))
        e_e = np.where(kept, e[np.maximum(back, 0)], 1.0)
        m, _, p_agn, p_base = agn.two_round_update(uids, sess, sc, ok, plan, "ppo", row_energy=e)
        e_m, _, ep_agn, ep_base = agn.agn_update(e_uids, e_sc, e_ok, opts, on=True, seed=None, mode="ppo", n_gen=32,
                                                 row_energy=e_e)
        assert np.allclose(m[back[kept]], e_m[kept] * G / 32)
        assert np.isclose(p_agn, ep_agn * (G / 32) ** 2) and np.isclose(p_base, ep_base * (G / 32) ** 2)
    assert found >= 5


def test_update_checks_the_batch_against_the_plan():
    prompts, keys, sc, ok, plan = two_rounds(5, p=12)
    rows = by_prompt(keys, ok)
    d = (plan["decided_right"] + plan["decided_wrong"])[0]
    u = plan["undecided"][0]

    def run(keys_, sc_):
        ok_ = np.ones(len(keys_), dtype=bool)
        uids, sess = agn.two_round_rows(keys_, ok_)
        return agn.two_round_update(uids, sess, np.asarray(sc_, dtype=float), ok_, plan, "grpo")

    def drop(key):
        i = keys.index(key)
        return keys[:i] + keys[i + 1:], np.delete(sc, i)

    for bad_keys, bad_sc in (drop(f"{d}_1_0"),                                      # a decided prompt without its screen
                             (keys + [f"{d}_4_0"], np.append(sc, 0.0)),             # ... with a second-round answer
                             (keys + [f"{u}_{plan['g'][u]}_0"], np.append(sc, 1.0)),   # beyond G_q
                             (keys + [keys[0]], np.append(sc, sc[0])),              # an answer twice
                             (keys + [f"{uid(99)}_0_0"], np.append(sc, 1.0)),       # a prompt of another update
                             drop(f"{u}_0_0")):                                     # an undecided prompt without its screen
        with pytest.raises(ValueError):
            run(bad_keys, bad_sc)
    flipped = sc.copy()
    flipped[rows[d][0]] = 1.0 - flipped[rows[d][0]]
    with pytest.raises(ValueError):
        run(keys, flipped)                                                          # the screen judges otherwise
    # a second-round answer that failed: the prompt keeps its other answers, weighted by their number
    k2, s2 = drop(f"{u}_{plan['g'][u] - 1}_0")
    adv, info, _, _ = run(k2, s2)
    assert info["short"] == 1 and info["answers"] == len(k2)
    idx = [i for i, k in enumerate(k2) if agn.key_fields(k)[0] == u]
    r = s2[idx]
    assert len(idx) == plan["g"][u] - 1 and np.allclose(adv[idx], (G - 1) / (len(idx) - 1) * (r - r.mean()))


def test_token_scale():
    prompts, keys, sc, ok, plan = two_rounds(2, p=10, pad=4)
    uids, sess = agn.two_round_rows(keys, ok)
    scr = agn.two_round_screen_rows(uids, sess, ok, plan)
    lens = np.random.default_rng(2).integers(1, 50, len(keys)).astype(float)
    lens[~ok] = 0.0
    tok = agn.two_round_token_scale(lens, ok, scr, S, G)
    assert np.isclose(tok, lens[ok].sum() / (G / S * lens[scr].sum()))
    with pytest.raises(ValueError):
        agn.two_round_token_scale(np.zeros(len(keys)), ok, scr, S, G)


def test_parse_spec_and_feed_of_the_two_round_sampler():
    assert agn.parse_spec("two_round=1")["two_round"] == 1
    assert agn.parse_spec("screen=4,budget=512,ref_g=8,std=1,ref_ds=1,two_round=1")["two_round"] == 1
    for bad in ("two_round=1,paper=1", "two_round=1,screen=8", "two_round=1,screen=1", "two_round=1,budget=500",
                "two_round=2"):
        with pytest.raises(ValueError):
            agn.parse_spec(bad)
    assert agn.parse_feed_opts("4") == {"scale": 4.0, "paper": False, "two_round": False}
    assert agn.parse_feed_opts("4,paper=1") == {"scale": 4.0, "paper": True, "two_round": False}
    assert agn.parse_feed_opts("1,two_round=1") == {"scale": 1.0, "paper": False, "two_round": True}
    for bad in ("4,two_round=1", "1,two_round=1,paper=1", "1,two_round=2", "", "nan", "inf"):
        with pytest.raises(ValueError):
            agn.parse_feed_opts(bad)
    with pytest.raises(ValueError):
        agn.parse_feed("1,two_round=1")                               # the emulation's reader keeps its two forms
    assert agn.parse_feed("4") == (4.0, False)


def test_units_of_the_factor_file():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lr_mult.txt")
        for text, units in (("7 0.912000 1.600000e+03 1.900000e+03 ema\n", agn.EMULATION_UNITS),
                            ("7 0.912000 1.000000e+02 1.187500e+02 ema units=1\n", 1.0)):
            with open(path, "w") as f:
                f.write(text)
            assert agn.read_lr_mult_units(path) == units
            assert agn.read_lr_mult_file(path)[:2] == (7, 0.912)
        for bad in ("units=x", "units=0", "units=-1"):
            with open(path, "w") as f:
                f.write(f"7 0.912000 1.0e+02 1.0e+02 ema {bad}\n")
            with pytest.raises(ValueError):
                agn.read_lr_mult_units(path)
    assert agn.ema_units_factor(4.0, 1.0) == 1 / 16 and agn.ema_units_factor(1.0, 4.0) == 16.0
    assert agn.ema_units_factor(4.0, 4.0) == 1.0


if __name__ == "__main__":
    import sys

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            params = getattr(fn, "pytestmark", [])
            seeds = [m.args[1] for m in params if m.name == "parametrize"]
            runs = [dict(seed=s) for s in seeds[0]] if seeds else [{}]
            for kw in runs:
                fn(**kw)
                n += 1
    print(f"all {n} tests passed")
    sys.exit(0)
