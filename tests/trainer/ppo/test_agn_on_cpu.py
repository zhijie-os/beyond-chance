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
"""Tests of verl/trainer/ppo/agn.py (numpy only).

    pytest tests/trainer/ppo/test_agn_on_cpu.py        or        python tests/trainer/ppo/test_agn_on_cpu.py
"""

import importlib.util
import os

import numpy as np

try:
    import pytest
except ImportError:                                              # run without pytest: python tests/trainer/ppo/test_agn_on_cpu.py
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

P, N, G, SCREEN, BUDGET = 64, 32, 8, 4, 512


def make_batch(seed, p=P, n=N, mixed=0.4):
    """p prompts x n answers, rows shuffled (as verl hands them over); a plateau-like mix of pass rates."""
    rng = np.random.default_rng(seed)
    kind = rng.random(p)
    pg = np.where(kind < mixed, rng.uniform(0.1, 0.9, p), np.where(kind < 0.75, rng.uniform(0.97, 1.0, p), rng.uniform(0.0, 0.02, p)))
    uids, corr = [], []
    for g in range(p):
        uids += [f"q{g}"] * n
        corr += list(rng.random(n) < pg[g])
    order = rng.permutation(len(uids))
    return [uids[i] for i in order], np.asarray(corr)[order]


def groups_of(uids):
    out = {}
    for i, u in enumerate(uids):
        out.setdefault(u, []).append(i)
    return out


@pytest.mark.parametrize("seed", range(20))
def test_plan_spends_the_budget_and_weights_the_undecided_prompts(seed):
    uids, corr = make_batch(seed)
    ok = np.ones(len(uids), dtype=bool)
    adv, keep, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=seed)
    assert info["groups"] == P and info["decided"] + info["live"] == P
    assert info["decided"] == info["decided_right"] + info["decided_wrong"]
    assert info["budget_used"] == SCREEN * info["decided"] + sum(info["g_live"])
    if info["live"] and max(info["g_live"]) < N:
        assert info["budget_used"] == BUDGET                       # every answer of the budget is used
        assert max(info["g_live"]) - min(info["g_live"]) <= 1      # shared evenly
    assert int(info["generated"].sum()) == info["budget_used"]
    for u, rows in groups_of(uids).items():
        k = keep[rows]
        if not k.any():                                            # decided: no gradient, its screen was drawn
            assert np.all(adv[rows] == 0) and int(info["generated"][rows].sum()) == SCREEN
            continue
        g_q = int(k.sum())
        assert g_q in info["g_live"] and np.array_equal(info["generated"][rows], k)
        r = corr[rows][k].astype(float)
        want = (r - r.mean()) * N * (G - 1) / (G * (g_q - 1))       # Dr. GRPO's advantage at weight (G - 1) / (G_q - 1), x n / G
        assert np.allclose(adv[rows][k], want) and np.all(adv[rows][~k] == 0)


def test_plan_screen_is_the_first_answers_in_the_seeded_order():
    uids, corr = make_batch(7)
    ok = np.ones(len(uids), dtype=bool)
    a1, k1, i1 = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=3)
    a2, k2, i2 = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=3)
    assert np.array_equal(a1, a2) and np.array_equal(k1, k2)       # deterministic in the seed
    _, k3, _ = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=4)
    assert not np.array_equal(k1, k3)                              # another step, another order
    for u, rows in groups_of(uids).items():                        # a decided prompt's screen agrees, an undecided one's does not
        gen = np.asarray(rows)[i1["generated"][rows]]
        screen_right = corr[gen]
        if not k1[rows].any():
            assert len(gen) == SCREEN and (screen_right.all() or not screen_right.any())


def test_plan_ppo_multipliers_and_decided_prompts_dropped():
    uids, corr = make_batch(11)
    ok = np.ones(len(uids), dtype=bool)
    mult, keep, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, mode="ppo", seed=11)
    for u, rows in groups_of(uids).items():
        k = keep[rows]
        if k.any():
            assert np.allclose(mult[rows][k], N / k.sum()) and np.all(mult[rows][~k] == 0)   # G / G_q, x n / G
        else:
            assert np.all(mult[rows] == 0) and int(info["generated"][rows].sum()) == SCREEN  # out of the actor's loss
    with pytest.raises(ValueError):
        agn.plan(uids, corr, ok, SCREEN, BUDGET, G, mode="ppo", std=True)


def test_plan_std_normalisation_and_shaped_reward():
    uids, corr = make_batch(5)
    ok = np.ones(len(uids), dtype=bool)
    reward = corr - 0.3 * (np.arange(len(uids)) % 7 == 0)          # an overlong penalty on some answers
    adv, keep, info = agn.plan(uids, reward > 0, ok, SCREEN, BUDGET, G, reward=reward, seed=5, std=True)
    for u, rows in groups_of(uids).items():
        k = keep[rows]
        if k.any():
            r = reward[rows][k]
            g_q = int(k.sum())
            want = (r - r.mean()) / (r.std(ddof=1) + 1e-6) * N * (G - 1) / (G * (g_q - 1))
            assert np.allclose(adv[rows][k], want)


def test_plan_warm_rule_is_the_base_algorithm_on_the_first_g_answers():
    uids, corr = make_batch(9)
    ok = np.ones(len(uids), dtype=bool)
    adv, keep, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, fixed_g=G, seed=9)
    assert int(keep.sum()) == P * G and info["budget_used"] == P * G and int(info["generated"].sum()) == P * G
    for u, rows in groups_of(uids).items():
        k = keep[rows]
        r = corr[rows][k].astype(float)
        assert np.allclose(adv[rows][k], (r - r.mean()) * N / G)  # Dr. GRPO on G answers, x n / G


def test_plan_padding_and_short_groups():
    uids, corr = make_batch(2, p=8)
    ok = np.ones(len(uids), dtype=bool)
    ok[:10] = False
    uids = uids + ["short"] * 3
    corr = np.concatenate([corr, [True, False, True]])
    ok = np.concatenate([ok, [True, True, True]])
    adv, keep, info = agn.plan(uids, corr, ok, SCREEN, 64, G, seed=2)
    assert np.all(adv[:10] == 0) and not keep[:10].any() and not info["generated"][:10].any()
    assert info["short"] == 1 and info["generated"][-3:].all() and not keep[-3:].any()


def test_g_q_is_limited_by_the_answers_sampled():
    uids, corr = make_batch(4, mixed=0.0)                         # almost every prompt decided: the undecided get many answers
    corr = corr.copy()
    rows0 = groups_of(uids)["q0"]
    corr[rows0[0]], corr[rows0[1]] = True, False                   # one prompt is surely undecided
    ok = np.ones(len(uids), dtype=bool)
    _, _, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=None)
    assert max(info["g_live"]) <= N and info["budget_used"] <= BUDGET


def test_agn_update_sums():
    uids, corr = make_batch(13)
    ok = np.ones(len(uids), dtype=bool)
    score = corr.astype(float)
    opts = agn.parse_spec("screen=4,budget=512,ref_g=8")
    adv_w, _, s_agn_w, s_base_w = agn.agn_update(uids, score, ok, opts, on=False, seed=13, mode="grpo", n_gen=N)
    assert s_agn_w == s_base_w                                     # before the switch the factor is 1
    adv, info, s_agn, s_base = agn.agn_update(uids, score, ok, opts, on=True, seed=13, mode="grpo", n_gen=N)
    assert s_base == s_base_w and np.isclose(s_agn, float((adv ** 2).sum()))
    # DAPO's reference: a full batch of mixed groups, each with the sum (n / G)^2 (G - 1) under the std normalisation
    opts_d = agn.parse_spec("screen=4,budget=512,ref_g=8,std=1,ref_ds=1")
    _, info_d, _, s_base_d = agn.agn_update(uids, score, ok, opts_d, on=True, seed=13, mode="grpo", n_gen=N)
    assert info_d["ref_ds_groups"] == P and np.isclose(s_base_d, P * (N / G) ** 2 * (G - 1), rtol=1e-4)
    # PPO: the multipliers weigh each row's own sum over its tokens
    e_row = np.random.default_rng(1).random(len(uids))
    mult, _, s_agn_p, s_base_p = agn.agn_update(uids, score, ok, agn.parse_spec(""), on=True, seed=13, mode="ppo", n_gen=N,
                                                row_energy=e_row)
    assert np.isclose(s_agn_p, float((mult ** 2 * e_row).sum()))


def test_noise_ema_and_feed():
    state, ratio, factor = agn.noise_ema(None, 2.0, 2.0, 0.999)
    assert ratio == 1.0 and factor == 1.0
    state, ratio, factor = agn.noise_ema(state, 1.0, 4.0, 0.5)
    e_ag, e_ref = 0.5 * 0.001 * 2.0 + 0.5 * 1.0, 0.5 * 0.001 * 2.0 + 0.5 * 4.0
    assert np.isclose(ratio, e_ag / e_ref) and np.isclose(factor, np.sqrt(e_ag / e_ref))
    assert agn.feed_energy([1.0, 2.0], 4) == 48.0


def test_ds_reference_energy_without_mixed_groups():
    s, n_groups, n_mixed = agn.ds_reference_energy(np.zeros(16), ["a"] * 8 + ["b"] * 8, np.ones(16, bool), ref_g=8, n_gen=32)
    assert (n_groups, n_mixed) == (2, 0) and s == 2 * 16 * 7
    with pytest.raises(ValueError):
        agn.ds_reference_energy(np.zeros(16), ["a"] * 16, np.ones(16, bool))


def test_critic_row_subset():
    gen = np.zeros(2048, dtype=bool)
    gen[np.random.default_rng(0).choice(2048, 512, replace=False)] = True
    idx, dropped = agn.critic_row_subset(gen, 2, seed=5)
    assert dropped == 0 and np.array_equal(idx, np.flatnonzero(gen))
    gen[np.flatnonzero(gen)[:3]] = False                           # 509 rows
    idx, dropped = agn.critic_row_subset(gen, 2, seed=5)
    assert dropped == 1 and len(idx) == 508 and set(idx) <= set(np.flatnonzero(gen))
    idx2, _ = agn.critic_row_subset(gen, 2, seed=5)
    assert np.array_equal(idx, idx2)
    with pytest.raises(ValueError):
        agn.critic_row_subset(np.zeros(4, bool), 2)


def entropy_series(n=300, h0=1.0, floor=0.3, tau=15.0):
    t = np.arange(1, n + 1)
    return floor + (h0 - floor) * np.exp(-t / tau)


def test_trigger_fires_once_the_window_uses_little_of_the_entropy_used():
    h = entropy_series()
    opts = agn.parse_trigger("entropy:frac=0.05,window=20,ema=0.1,warm=3")
    trig = agn.EntropyTrigger(opts)
    ema, fired_at = None, None
    hist = []
    for s, x in enumerate(h, start=1):
        fired, info = trig.update(s, x)
        ema = x if ema is None else 0.9 * ema + 0.1 * x
        hist.append(ema)
        h0 = float(np.mean(h[:3]))
        rule = len(hist) > 20 and hist[-21] - ema < 0.05 * (h0 - ema)
        if fired_at is None and rule:
            fired_at = s
        assert fired == (fired_at is not None) and info["fired_step"] == fired_at
    assert fired_at is not None and fired_at > 20


def test_trigger_needs_a_full_window_and_stays_fired():
    # no smoothing (ema=1); h0 = 1.43 from the first three values and the entropy is 0.3 from step 4: the rule holds from
    # step 4 on, but the window is full only at step 21 (its drop, h_1 - h_21, is 0 there)
    h = [0.3, 2.0, 2.0] + [0.3] * 57
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy:ema=1"))
    fired = [trig.update(s, x)[0] for s, x in enumerate(h, start=1)]
    assert not any(fired[:20]) and all(fired[20:]) and trig.fired_step == 21
    # a flat series never fires (0 < 0 is false)
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy"))
    assert not any(trig.update(s, 1.0)[0] for s in range(1, 100))
    # the rule as written has no condition on the fall: on a rising entropy it fires once the window is full
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy"))
    fired = [trig.update(s, 1.0 + 0.01 * s)[0] for s in range(1, 30)]
    assert not any(fired[:20]) and fired[20] and trig.fired_step == 21


def test_trigger_resume():
    h = entropy_series(tau=10.0)
    opts = agn.parse_trigger("entropy")
    a = agn.EntropyTrigger(opts)
    b = agn.EntropyTrigger(opts)
    for s, x in enumerate(h, start=1):
        if s == 37:
            b = agn.EntropyTrigger.from_text(b.to_text(), opts)
        (fa, ia), (fb, ib) = a.update(s, x), b.update(s, x)
        assert fa == fb and repr(ia) == repr(ib)                   # repr: NaN before the window is full
    before = repr(a.update(5, 0.1))
    assert before == repr(a.update(5, 0.1)) and a.last_step == len(h)   # an old step is ignored


def test_trigger_force_and_options():
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy:force=5"))
    assert [trig.update(s, 1.0 + s)[0] for s in range(1, 7)] == [False] * 4 + [True, True]
    for bad in ("entropy:min_step=40", "entropy:frac=1.5", "grad:frac=0.05", "entropy:window"):
        with pytest.raises(ValueError):
            agn.parse_trigger(bad)


def test_parse_spec():
    assert agn.parse_spec("screen=4,budget=512,ref_g=8") == {"screen": 4, "budget": 512, "ref_g": 8, "std": 0, "ref_ds": 0}
    for bad in ("cap=32", "screen=0", "ref_ds=1", "std=2", "budget"):
        with pytest.raises(ValueError):
            agn.parse_spec(bad)


if __name__ == "__main__":
    import inspect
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
