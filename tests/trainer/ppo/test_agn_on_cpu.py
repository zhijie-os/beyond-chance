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


def screen_sums_by_hand(uids, score, seed, mode, e_row=None):
    """S^base from each prompt's first SCREEN answers in the seeded order, written out without agn.screen_base_sum."""
    out = 0.0
    for u, rows in groups_of(uids).items():
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, agn.zlib.crc32(str(u).encode())])
        scr = [rows[i] for i in rng.permutation(len(rows))][:SCREEN]
        if mode == "ppo":
            out += (len(rows) / G) ** 2 * G / SCREEN * float(e_row[scr].sum())
        else:
            r = score[scr]
            out += (len(rows) / G) ** 2 * (G - 1) / (SCREEN - 1) * float(((r - r.mean()) ** 2).sum())
    return out


def test_agn_update_sums():
    uids, corr = make_batch(13)
    ok = np.ones(len(uids), dtype=bool)
    score = corr.astype(float)
    opts = agn.parse_spec("screen=4,budget=512,ref_g=8")
    opts_paper = agn.parse_spec("screen=4,budget=512,ref_g=8,paper=1")
    adv_w, _, s_agn_w, s_base_w = agn.agn_update(uids, score, ok, opts_paper, on=False, seed=13, mode="grpo", n_gen=N)
    assert s_agn_w == s_base_w                                     # before the switch the factor is 1
    # after the switch: S^base from the screens alone, the answers AGN draws for every prompt
    adv, info, s_agn, s_base = agn.agn_update(uids, score, ok, opts, on=True, seed=13, mode="grpo", n_gen=N)
    assert np.isclose(s_agn, float((adv ** 2).sum())) and np.isclose(s_base, screen_sums_by_hand(uids, score, 13, "grpo"))
    # paper=1: the paper's runs, the warm rule's sum on the first G answers of every prompt; AGN's own update is the same
    adv_p, _, s_agn_pp, s_base_pp = agn.agn_update(uids, score, ok, opts_paper, on=True, seed=13, mode="grpo", n_gen=N)
    assert np.array_equal(adv_p, adv) and s_agn_pp == s_agn and s_base_pp == s_base_w
    # DAPO: the sum of the batch DAPO trains on, P mixed groups of (n / G)^2 (G - 1) each under the std normalisation
    opts_d = agn.parse_spec("screen=4,budget=512,ref_g=8,std=1,ref_ds=1")
    _, info_d, _, s_base_d = agn.agn_update(uids, score, ok, opts_d, on=True, seed=13, mode="grpo", n_gen=N)
    assert s_base_d == P * (N / G) ** 2 * (G - 1) and "ref_ds_groups" not in info_d
    opts_dp = agn.parse_spec("screen=4,budget=512,ref_g=8,std=1,ref_ds=1,paper=1")
    _, info_dp, _, s_base_dp = agn.agn_update(uids, score, ok, opts_dp, on=True, seed=13, mode="grpo", n_gen=N)
    assert info_dp["ref_ds_groups"] == P and np.isclose(s_base_dp, s_base_d, rtol=1e-4)
    # PPO: the multipliers weigh each row's own sum over its tokens; S^base is G / s times the screens' sums
    e_row = np.random.default_rng(1).random(len(uids))
    mult, _, s_agn_p, s_base_p = agn.agn_update(uids, score, ok, agn.parse_spec(""), on=True, seed=13, mode="ppo", n_gen=N,
                                                row_energy=e_row)
    assert np.isclose(s_agn_p, float((mult ** 2 * e_row).sum()))
    assert np.isclose(s_base_p, screen_sums_by_hand(uids, score, 13, "ppo", e_row))
    _, _, s_agn_q, s_base_q = agn.agn_update(uids, score, ok, agn.parse_spec("paper=1"), on=True, seed=13, mode="ppo", n_gen=N,
                                             row_energy=e_row)
    assert s_agn_q == s_agn_p and np.isclose(s_base_q, sum((N / G) ** 2 * float(e_row[r[:G]].sum()) for r in
                                                            [[rows[i] for i in np.random.default_rng(
                                                                [13, agn.zlib.crc32(str(u).encode())]).permutation(len(rows))]
                                                             for u, rows in groups_of(uids).items()]))


@pytest.mark.parametrize("seed", range(5))
def test_screen_rows_are_answers_agn_draws(seed):
    uids, corr = make_batch(100 + seed)
    ok = np.ones(len(uids), dtype=bool)
    _, _, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=seed)
    gen = info["generated"]
    assert len(info["screens"]) == P
    for rows, n in info["screens"]:
        assert len(rows) == SCREEN and n == N and gen[rows].all()       # every screen row is drawn by the two-round sampler


def test_screen_estimate_has_the_base_sums_expected_value():
    """Exact expectations over the binomial: (G - 1)/(s - 1) E[screen's centred sum] = E[the base algorithm's sum on G answers]
    for every pass rate (Dr. GRPO), and G/s E[screen's energy] = E[the G answers' energy] (PPO, any energy distribution)."""
    from math import comb
    for p in (0.0, 0.03, 0.2, 0.5, 0.77, 0.99, 1.0):
        def e_sum(k):          # E sum_{i<=k} (r_i - mean r)^2 for k Bernoulli(p) answers, by enumeration of the count
            return sum(comb(k, c) * p ** c * (1 - p) ** (k - c) * c * (k - c) / k for c in range(k + 1))
        assert np.isclose((G - 1) / (SCREEN - 1) * e_sum(SCREEN), e_sum(G)) and np.isclose(e_sum(G), (G - 1) * p * (1 - p))
    # and on whole batches, the mean over many draws: the screen estimate against the first-G sum (agn_update, paper=0 and 1)
    rng = np.random.default_rng(7)
    est, ref = [], []
    opts, opts_paper = agn.parse_spec(""), agn.parse_spec("paper=1")
    for rep in range(300):
        uids, corr = make_batch(1000 + rep)
        ok = np.ones(len(uids), dtype=bool)
        score = corr.astype(float)
        est.append(agn.agn_update(uids, score, ok, opts, on=True, seed=rep, mode="grpo", n_gen=N)[3])
        ref.append(agn.agn_update(uids, score, ok, opts_paper, on=True, seed=rep, mode="grpo", n_gen=N)[3])
    est, ref = np.array(est), np.array(ref)
    d = est - ref
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d))           # no bias beyond the Monte Carlo error
    assert abs(d.mean()) < 0.02 * ref.mean()


@pytest.mark.parametrize("seed", range(5))
def test_screen_rows_are_plans_screens(seed):
    uids, corr = make_batch(200 + seed, p=16)
    ok = np.ones(len(uids), dtype=bool)
    ok[::17] = False                                                # some padding rows
    uids = uids + ["short"] * 3                                     # and a prompt with fewer rows than the screen
    corr = np.concatenate([corr, [True, False, True]])
    ok = np.concatenate([ok, [True, True, True]])
    _, _, info = agn.plan(uids, corr, ok, SCREEN, BUDGET, G, seed=seed)
    want = sorted(i for rows, _ in info["screens"] for i in rows)
    assert list(agn.screen_rows(uids, ok, SCREEN, seed=seed)) == want
    assert not set(np.flatnonzero(~ok)) & set(want)


def masked_stats_by_hand(raw, mask):
    """verl's masked_mean and masked_var (unbiased), written out."""
    n = mask.sum()
    mean = (raw * mask).sum() / (n + 1e-8)
    var = (((raw - mean) ** 2) * mask).sum() / (n + 1e-8) * n / (n - 1)
    return mean, var


def test_screen_whiten_stats_are_verls_over_the_screens():
    rng = np.random.default_rng(3)
    rows, width = 40, 12
    lens = rng.integers(1, width + 1, rows)
    mask = (np.arange(width)[None, :] < lens[:, None]).astype(float)
    raw = rng.normal(0.2, 1.5, (rows, width)) * mask
    pick = np.array([1, 4, 5, 9, 20, 33])
    m = np.zeros_like(mask)
    m[pick] = mask[pick]
    assert np.allclose(agn.screen_whiten_stats(raw, mask, pick), masked_stats_by_hand(raw, m), rtol=1e-12)
    assert np.allclose(agn.screen_whiten_stats(raw, mask, np.arange(rows)), masked_stats_by_hand(raw, mask), rtol=1e-12)
    with pytest.raises(ValueError):
        agn.screen_whiten_stats(raw, np.zeros_like(mask), pick)


def ppo_like_batch(rng, p=P, n=N, width=48):
    """p prompts x n answers with GAE-like advantages before whitening (reward minus value at every token of the answer, with a
    per-prompt pass rate and critic error) and lengths that depend on the prompt and on whether the answer is right."""
    kind = rng.random(p)
    pg = np.where(kind < 0.4, rng.uniform(0.1, 0.9, p), np.where(kind < 0.75, rng.uniform(0.97, 1.0, p), rng.uniform(0.0, 0.02, p)))
    uids, raw, lens = [], [], []
    for g in range(p):
        r = (rng.random(n) < pg[g]).astype(float)
        v = np.clip(pg[g] + rng.normal(0.05, 0.15), 0.0, 1.0)
        ln = np.clip(np.round(rng.normal(np.where(r > 0, 14, 24) + rng.normal(0, 4), 5)), 1, width).astype(int)
        for i in range(n):
            uids.append(f"q{g}")
            raw.append(np.where(np.arange(width) < ln[i], r[i] - v + rng.normal(0, 0.05, width), 0.0))
            lens.append(ln[i])
    order = rng.permutation(len(uids))
    lens = np.asarray(lens)[order]
    mask = (np.arange(width)[None, :] < lens[:, None]).astype(float)
    return [uids[i] for i in order], np.asarray(raw)[order], mask, lens


def test_screen_whiten_stats_have_the_all_answers_expected_values():
    """The screens' mean and variance against those over all n answers of every prompt (the paper's runs), over many
    batches: the same expected values (the screens have the same mix of prompts), with more noise."""
    rng = np.random.default_rng(11)
    dm, rv = [], []
    for rep in range(200):
        uids, raw, mask, _ = ppo_like_batch(rng)
        ok = np.ones(len(uids), dtype=bool)
        ms, vs = agn.screen_whiten_stats(raw, mask, agn.screen_rows(uids, ok, SCREEN, seed=rep))
        ma, va = agn.screen_whiten_stats(raw, mask, np.arange(len(uids)))
        dm.append(ms - ma)
        rv.append(np.sqrt(vs / va))
    dm, rv = np.array(dm), np.array(rv)
    assert abs(dm.mean()) < 4 * dm.std() / np.sqrt(len(dm)) and abs(dm.mean()) < 0.01
    assert abs(rv.mean() - 1) < 4 * rv.std() / np.sqrt(len(rv)) + 0.002 and abs(rv.mean() - 1) < 0.01


def test_token_divisor_scale():
    rng = np.random.default_rng(5)
    uids, corr = make_batch(9, p=16)
    ok = np.ones(len(uids), dtype=bool)
    # equal lengths: the batch's divisor already is the screens' estimate
    s = agn.token_divisor_scale(np.full(len(uids), 7.0), uids, ok, SCREEN, G, seed=3)
    assert np.allclose(s, 1.0)
    # any lengths: plan's weights times the factor, over the batch's tokens, are the weights without n / G over the estimate
    lens = rng.integers(1, 40, len(uids)).astype(float)
    ok[::13] = False                                                # padding rows: counted by the loss, no weight
    s = agn.token_divisor_scale(lens, uids, ok, SCREEN, G, seed=3)
    adv, _, info = agn.plan(uids, corr, ok, SCREEN, 128, G, seed=3)
    tok_loss = rng.normal(size=len(uids)) * lens                    # a row's loss summed over its tokens
    est = sum(G / len(r[:SCREEN]) * lens[r[:SCREEN]].sum() for r in agn._seeded_groups(uids, ok, 3).values())
    n_q = {u: len(r) for u, r in groups_of([u if o else None for u, o in zip(uids, ok)]).items()}
    plain = np.array([adv[i] * G / n_q[u] if ok[i] else 0.0 for i, u in enumerate(uids)])
    assert np.isclose((adv * s * tok_loss).sum() / lens.sum(), (plain * tok_loss).sum() / est, rtol=1e-12)
    assert np.all(s[~ok] == 0)
    # its expected value: the screens estimate the tokens of G answers of every prompt
    fac = []
    for rep in range(300):
        u2, _, mask2, lens2 = ppo_like_batch(rng)
        fac.append(agn.token_divisor_scale(lens2, u2, np.ones(len(u2), dtype=bool), SCREEN, G, seed=rep)[0])
    fac = np.array(fac)
    assert abs(fac.mean() - 1) < 4 * fac.std() / np.sqrt(len(fac)) + 0.002 and abs(fac.mean() - 1) < 0.01


def test_parse_feed():
    assert agn.parse_feed("4") == (4.0, False) and agn.parse_feed("4,paper=1") == (4.0, True)
    assert agn.parse_feed("4, paper=0") == (4.0, False)
    for bad in ("", "x", "0", "-4", "4,paper=2", "4,cap=32", "4,paper=1,x=1"):
        with pytest.raises(ValueError):
            agn.parse_feed(bad)


def test_screen_base_sum_small_case():
    # two groups of 32 rows; the screens: [1, 0, 0, 0] and [1, 1, 1, 1]
    reward = np.zeros(64)
    reward[[0]] = 1.0
    reward[32:36] = 1.0
    screens = [([0, 1, 2, 3], 32), ([32, 33, 34, 35], 32)]
    s = agn.screen_base_sum(screens, reward, 8, "grpo")
    assert np.isclose(s, 16 * 7 / 3 * 0.75)                         # (32/8)^2 (G-1)/(s-1) x (1 - 1/4)^2 + 3 (1/4)^2 = 0.75
    e = np.arange(64, dtype=float)
    assert np.isclose(agn.screen_base_sum(screens, reward, 8, "ppo", row_energy=e), 16 * 2 * (0 + 1 + 2 + 3 + 32 + 33 + 34 + 35))
    with pytest.raises(ValueError):
        agn.screen_base_sum(screens, reward, 8, "ppo")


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
    assert agn.parse_spec("screen=4,budget=512,ref_g=8") == {"screen": 4, "budget": 512, "ref_g": 8, "std": 0, "ref_ds": 0,
                                                             "paper": 0, "two_round": 0}
    assert agn.parse_spec("paper=1,std=1")["paper"] == 1               # the paper's runs allow std without ref_ds
    for bad in ("cap=32", "screen=0", "ref_ds=1", "std=2", "budget", "paper=2", "std=1"):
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
