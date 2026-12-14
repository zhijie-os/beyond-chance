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
"""Tests of the LR-scaled plateau detector (verl/trainer/ppo/agn.py, EntropyTrigger with lr and ref_lr; numpy only).

    pytest tests/trainer/ppo/test_agn_lr_scaled_on_cpu.py      or      python tests/trainer/ppo/test_agn_lr_scaled_on_cpu.py

1. Without lr and ref_lr the detector is the one of the branch two-round-half-window (b115f84a), kept below as
   _HalfEntropyTrigger: the same firing, the same info at every step and the same state file, with half=0 and half=1, also
   across a resume.
2. At lr = ref_lr the LR-scaled detector does at every step what the detector without the two options does.
3. The window and the weight in use: round(window ref_lr / lr) and ema lr / ref_lr.
4. With lr and ref_lr the fire step is the first step t > window_s at which both tests hold on the EMA of weight ema / s,
   s = ref_lr / lr, by a computation written here (the replay of 2026-12-13 that fixed the rule).
5. A fall stretched k times in steps fires about k times as late at a k times lower rate.
6. A resume gives the same result, roll_back gives the state of an uninterrupted run, and a state written with another
   window or weight is refused.
7. The options, check_trigger_rate, the trainer's call of it, and the launcher's spec, detector file and refusals.
"""

import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "..", "..", "verl", "trainer", "ppo", "agn.py")
_spec = importlib.util.spec_from_file_location("agn", _PATH)   # loaded from its file: no torch or ray needed
agn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agn)
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_LAUNCHER = os.path.join(_REPO, "examples", "agn", "run_agn.sh")
_TRAINER = os.path.join(_REPO, "verl", "trainer", "ppo", "v1", "trainer_base.py")
_BASE = "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1"          # the launcher's spec without the scaling
_REF = 3e-6


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def scaled(lr, base=_BASE):
    return agn.parse_trigger(f"{base},lr={lr!r},ref_lr={_REF!r}")


# ---- the detector of the branch two-round-half-window (b115f84a), unchanged but for its names -------------------------------

_HALF_TRIGGER_DEFAULTS = {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0, "half": 0}


def _half_parse_trigger(spec, defaults=None):
    """'entropy' or 'entropy:frac=0.05,window=20,ema=0.1,warm=3' -> dict over `defaults` (_HALF_TRIGGER_DEFAULTS if None; window,
    warm and force are ints). Another kind or an unknown key is refused. force=N is for tests only: the detector fires at step
    N whatever the entropy, so a short run reaches the switch. half=1 adds the half-window test (the module's docstring); 0,
    the default, leaves the window test alone."""
    kind, _, rest = (spec or "").strip().partition(":")
    if kind != "entropy":
        raise ValueError(f"trigger must be 'entropy[:k=v,...]', got {spec!r}")
    out = dict(_HALF_TRIGGER_DEFAULTS if defaults is None else defaults)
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
    return out


class _HalfEntropyTrigger:
    """The plateau detector. update(step, h) with this step's per-token entropy returns (fired, info). Steps are consecutive (one
    call per trainer step); a step not later than the last one is ignored (the current state is returned). to_text and
    from_text carry the state across a resume (the trainer keeps it in GRPO_AG_TRIGGER_FILE). With half=1 the window test and
    the half-window test must hold at the same step (the module's docstring), and the state keeps (step, H_t, h_t) of every
    step (series), so that roll_back can return it exactly to an older step."""

    def __init__(self, opts):
        self.o = dict(opts)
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
        w = self.o["window"]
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
        a = self.o["ema"]
        self.ema = h if self.ema is None else (1.0 - a) * self.ema + a * h
        self.hist.append((step, self.ema))
        w = self.o["window"]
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
        d = {"opts": opts, "first": self.first, "h0": self.h0, "ema": self.ema, "hist": self.hist,
             "fired_step": self.fired_step, "last_step": self.last_step}
        if self.uses_half:
            d["series"] = self.series
        return json.dumps(d)

    @classmethod
    def from_text(cls, text, opts=None):
        d = json.loads(text)
        t = cls(opts if opts is not None else d["opts"])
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


# ---- made-up series -------------------------------------------------------------------------------------------------------


def entropy_series(rng, n=400, tau=None):
    """A falling, flattening entropy with noise, sometimes with a pause in its fall (the 4B's seed 1 at 1e-6)."""
    t = np.arange(1, n + 1)
    tau = rng.uniform(8, 60) if tau is None else tau
    h = 0.3 + 0.7 * np.exp(-t / tau)
    if rng.random() < 0.4:                                   # a pause: the fall stops for a while, then goes on
        a, b = int(rng.integers(20, 120)), int(rng.integers(10, 60))
        h = np.concatenate([h[:a], np.full(b, h[a]), h[a:n - b]])
    h = h + rng.normal(0, rng.uniform(0.0, 0.01), n)
    return [float(x) for x in h]


def replay_fire_step(h, lr, frac=0.05, window=20, ema=0.1, warm=3, ref_lr=_REF):
    """The rule as the replay of 2026-12-13 computed it (code/2026-12-13-early_switch_fix_replay.py, candidate A), written
    out here and not with the module's code: s = ref_lr / lr, w = round(window s), the EMA of weight ema / s from the first
    value, h_0 the mean of the first `warm` values, and the first step t >= w + 1 at which both tests hold. Also returns
    the EMA and (w, weight)."""
    s = ref_lr / lr
    w, a = int(round(window * s)), ema / s
    zeta = math.sqrt(frac) / (1.0 + math.sqrt(frac))
    E, first, e = {}, [], None
    for t, x in enumerate(h, start=1):
        if len(first) < warm:
            first.append(x)
        e = x if e is None else (1.0 - a) * e + a * x
        E[t] = e
    h0 = sum(first) / len(first)
    fire = None
    for t in range(w + 1, len(h) + 1):
        if E[t - w] - E[t] < frac * (h0 - E[t]) and E[t // 2] - E[t] < zeta * (h0 - E[t]):
            fire = t
            break
    return fire, E, (w, a)


# ---- tests ----------------------------------------------------------------------------------------------------------------


def test_without_the_options_it_is_the_detector_of_b115f84a():
    n_fired = 0
    for seed in range(80):
        rng = np.random.default_rng(seed)
        spec = (f"entropy:frac={rng.uniform(0.01, 0.2):.3f},window={int(rng.integers(1, 40))},ema={rng.uniform(0.02, 1):.3f},"
                f"warm={int(rng.integers(1, 6))}" + (f",force={int(rng.integers(1, 300))}" if seed % 7 == 0 else "")
                + ("" if seed % 3 == 0 else f",half={seed % 2}"))
        new = agn.EntropyTrigger(agn.parse_trigger(spec))
        old = _HalfEntropyTrigger(_half_parse_trigger(spec))
        assert not new.lr_scaled and (new.window, new.weight) == (old.o["window"], old.o["ema"])
        h = entropy_series(rng)
        if seed % 4 == 0:
            h = h[:50] + [x + 0.002 * k for k, x in enumerate(h[50:])]                # an entropy that rises again
        for s, x in enumerate(h, start=1):
            if s in (37, 151):                                                     # a resume, across the two classes
                new, old = (agn.EntropyTrigger.from_text(old.to_text(), new.o),
                            _HalfEntropyTrigger.from_text(new.to_text(), old.o))
            fn, i_new = new.update(s, x)
            fo, i_old = old.update(s, x)
            assert fn == fo and repr(i_new) == repr(i_old), (seed, s)
            if s % 50 == 0:
                assert new.to_text() == old.to_text(), (seed, s)
        assert new.fired_step == old.fired_step
        n_fired += new.fired
    assert n_fired > 40
    assert "lr" not in json.loads(agn.EntropyTrigger(agn.parse_trigger(_BASE)).to_text())["opts"]


def test_at_the_reference_rate_it_is_the_same_detector():
    for seed in range(40):
        rng = np.random.default_rng(2000 + seed)
        h = entropy_series(rng)
        a, b = agn.EntropyTrigger(scaled(_REF)), agn.EntropyTrigger(agn.parse_trigger(_BASE))
        assert a.lr_scaled and (a.window, a.weight) == (20, 0.1) == (b.window, b.weight)
        for s, x in enumerate(h, start=1):
            assert repr(a.update(s, x)) == repr(b.update(s, x)), (seed, s)
        assert a.fired_step == b.fired_step


def test_window_and_weight():
    for lr, w, a in ((3e-6, 20, 0.1), (1e-6, 60, 0.1 / 3), (5e-7, 120, 0.1 / 6), (2e-6, 30, 0.1 / 1.5), (1.5e-6, 40, 0.05),
                     (6e-6, 10, 0.2), (3e-5, 2, 1.0)):
        t = agn.EntropyTrigger(scaled(lr))
        assert t.window == w and abs(t.weight - a) < 1e-15, (lr, t.window, t.weight)
        assert agn.trigger_window_and_weight(t.o) == (t.window, t.weight)
        # only the products enter: window x ref_lr = 6e-5 and ref_lr / ema = 3e-5
        assert t.window == int(round(6e-5 / lr)) and abs(t.weight - lr / 3e-5) < 1e-15
    assert agn.EntropyTrigger(scaled(1e-6)).weight == 0.1 / (3e-6 / 1e-6)        # the expression of the registered rule
    other = agn.parse_trigger("entropy:frac=0.05,window=60,ema=0.3,warm=3,half=1,lr=1e-06,ref_lr=1e-06")
    assert agn.trigger_window_and_weight(other) == (60, 0.3)
    assert agn.trigger_window_and_weight(agn.parse_trigger("entropy:window=7,ema=0.25")) == (7, 0.25)


def test_the_fire_step_against_the_replays_rule():
    kinds = {"fired": 0, "never": 0}
    for seed in range(160):
        rng = np.random.default_rng(3000 + seed)
        lr = (1e-6, 5e-7, 2e-6, 3e-6)[seed % 4]
        k = _REF / lr
        n = int(400 * max(k, 1.0))
        h = entropy_series(rng, n=n, tau=(4.0 * n if seed % 20 >= 16 else rng.uniform(8, 60) * k))   # some still falling
        want, E, (w, a) = replay_fire_step(h, lr)
        trig = agn.EntropyTrigger(scaled(lr))
        assert (trig.window, trig.weight) == (w, a)
        for s, x in enumerate(h, start=1):
            fired, info = trig.update(s, x)
            assert abs(info["ema"] - E[s]) < 1e-12, (seed, s)
            assert fired == (want is not None and s >= want), (seed, s, want)
            assert s > w or math.isnan(info["window_drop"])                         # no window test before step w + 1
        assert trig.fired_step == want, (seed, lr, want, trig.fired_step)
        kinds["never" if want is None else "fired"] += 1
    assert kinds["fired"] >= 100 and kinds["never"] >= 8, kinds


def test_a_stretched_fall_fires_as_many_times_later():
    def fall(tau, n):
        return [0.3 + 0.7 * math.exp(-t / tau) for t in range(1, n + 1)]

    for tau in (10.0, 25.0, 60.0):
        t1 = replay_fire_step(fall(tau, 2000), _REF)[0]
        for k in (2, 3, 6):
            trig = agn.EntropyTrigger(scaled(_REF / k))
            for s, x in enumerate(fall(tau * k, 2000 * k), start=1):
                trig.update(s, x)
            tk = trig.fired_step
            assert tk is not None and abs(tk - k * t1) <= 0.02 * k * t1 + k, (tau, k, t1, tk)
            plain = agn.EntropyTrigger(agn.parse_trigger(_BASE))                   # the same fall with the window of 20
            for s, x in enumerate(fall(tau * k, 2000 * k), start=1):
                plain.update(s, x)
            assert plain.fired_step is not None and plain.fired_step <= tk, (tau, k, plain.fired_step, tk)


def test_resume_and_roll_back():
    n_cleared = 0
    for seed in range(40):
        rng = np.random.default_rng(4000 + seed)
        lr = (1e-6, 5e-7)[seed % 2]
        o = scaled(lr)
        h = entropy_series(rng, n=900, tau=rng.uniform(20, 120))
        a, b = agn.EntropyTrigger(o), agn.EntropyTrigger(o)
        for s, x in enumerate(h, start=1):
            if s in (2, 23, 61, 121, 160, 301, 700):
                b = agn.EntropyTrigger.from_text(b.to_text(), o)
            (fa, ia), (fb, ib) = a.update(s, x), b.update(s, x)
            assert fa == fb and repr(ia) == repr(ib), (seed, s)
        assert a.to_text() == b.to_text()
        d = json.loads(a.to_text())
        assert d["opts"]["lr"] == lr and d["opts"]["ref_lr"] == _REF and d["opts"]["half"] == 1
        assert len(d["hist"]) == a.window + 1 and [r[0] for r in d["series"]] == list(range(1, len(h) + 1))
        k = int(rng.integers(200, 900))
        c = int(rng.integers(1, k))
        b = agn.EntropyTrigger(o)
        for s, x in enumerate(h[:k], start=1):
            b.update(s, x)
        b = agn.EntropyTrigger.from_text(b.to_text(), o)
        was = b.fired_step
        b.roll_back(c)
        n_cleared += was is not None and was > c
        ref = agn.EntropyTrigger(o)                                                 # the state an uninterrupted run had at c
        for s, x in enumerate(h[:c], start=1):
            ref.update(s, x)
        assert b.to_text() == ref.to_text(), (seed, k, c)
        for s in range(c + 1, len(h) + 1):
            b.update(s, h[s - 1])
        assert b.to_text() == a.to_text() and b.fired_step == a.fired_step, (seed, k, c)
    assert n_cleared >= 3, n_cleared


def test_a_state_of_another_window_or_weight_is_refused():
    h = [0.3 + 0.7 * math.exp(-t / 90.0) for t in range(1, 301)]
    a = agn.EntropyTrigger(scaled(1e-6))
    for s, x in enumerate(h[:100], start=1):
        a.update(s, x)
    text = a.to_text()
    assert _raises(ValueError, agn.EntropyTrigger.from_text, text, scaled(5e-7))             # another rate
    assert _raises(ValueError, agn.EntropyTrigger.from_text, text, agn.parse_trigger(_BASE))  # the window of 20 updates
    assert agn.EntropyTrigger.from_text(text, scaled(1e-6)).last_step == 100
    assert agn.EntropyTrigger.from_text(text).window == 60                                   # the file's own options
    plain = agn.EntropyTrigger(agn.parse_trigger(_BASE))
    for s, x in enumerate(h[:100], start=1):
        plain.update(s, x)
    assert _raises(ValueError, agn.EntropyTrigger.from_text, plain.to_text(), scaled(1e-6))
    same = agn.EntropyTrigger.from_text(plain.to_text(), scaled(_REF))            # at the reference rate: the same detector
    for s, x in enumerate(h[100:], start=101):
        assert repr(same.update(s, x)[1]) == repr(plain.update(s, x)[1])
    fresh = agn.EntropyTrigger(agn.parse_trigger(_BASE)).to_text()                # a file without steps binds nothing
    assert agn.EntropyTrigger.from_text(fresh, scaled(1e-6)).window == 60
    old = _HalfEntropyTrigger(_half_parse_trigger(_BASE))                         # a file of b115f84a
    for s, x in enumerate(h[:100], start=1):
        old.update(s, x)
    assert _raises(ValueError, agn.EntropyTrigger.from_text, old.to_text(), scaled(1e-6))
    assert agn.EntropyTrigger.from_text(old.to_text(), agn.parse_trigger(_BASE)).last_step == 100
    # without the scaling on either side nothing is checked, as on b115f84a
    assert agn.EntropyTrigger.from_text(plain.to_text(), agn.parse_trigger(_BASE.replace("window=20", "window=30"))).window == 30


def test_options():
    o = agn.parse_trigger(_BASE + ",lr=1e-6,ref_lr=3e-6")
    assert o["lr"] == 1e-6 and o["ref_lr"] == 3e-6 and agn.EntropyTrigger(o).lr_scaled
    assert agn.parse_trigger("entropy")["lr"] == 0.0 and agn.parse_trigger("entropy")["ref_lr"] == 0.0
    assert not agn.EntropyTrigger(agn.parse_trigger(_BASE + ",lr=0,ref_lr=0")).lr_scaled
    for bad in (_BASE + ",lr=1e-6",                       # lr without ref_lr
                _BASE + ",ref_lr=3e-6",                   # ref_lr without lr
                "entropy:lr=1e-6,ref_lr=3e-6",            # the window test alone
                "entropy:half=0,lr=1e-6,ref_lr=3e-6",
                _BASE + ",lr=-1e-6,ref_lr=3e-6", _BASE + ",lr=1e-6,ref_lr=-3e-6",
                _BASE + ",lr=nan,ref_lr=3e-6", _BASE + ",lr=1e-6,ref_lr=inf",
                _BASE + ",lr=1e-4,ref_lr=3e-6",           # the weight would be above 1
                _BASE + ",lr=3.1e-5,ref_lr=3e-6",
                "entropy:window=1,ema=0.01,half=1,lr=1e-5,ref_lr=3e-6",   # the window would be 0 updates
                _BASE + ",rate=1e-6", _BASE + ",lr_scaled=1"):
        assert _raises(ValueError, agn.parse_trigger, bad), bad
    assert agn.EntropyTrigger(agn.parse_trigger(_BASE + ",lr=3e-5,ref_lr=3e-6")).weight == 1.0     # the largest rate
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy:force=5,half=1,lr=1e-6,ref_lr=3e-6"))
    assert [trig.update(s, 1.0)[0] for s in range(1, 7)] == [False] * 4 + [True, True]   # force (tests only) fires anyway
    opts = json.loads(agn.EntropyTrigger(scaled(1e-6)).to_text())["opts"]
    assert opts == {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0, "half": 1, "lr": 1e-6, "ref_lr": 3e-6}
    assert json.loads(agn.EntropyTrigger(agn.parse_trigger("entropy:half=0")).to_text())["opts"] == \
        {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0}             # no scaling, half=0: the file of ba1e2137
    assert json.loads(agn.EntropyTrigger(agn.parse_trigger(_BASE)).to_text())["opts"] == \
        {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0, "half": 1}  # no scaling, half=1: the file of b115f84a


def test_check_trigger_rate():
    o = scaled(1e-6)
    for args in ((1e-6,), (1e-6, "constant"), (1e-6, "constant", -1, 0.0), (1e-6, "constant", 0, 0.0),
                 (1e-6, "constant", None, None), (1e-6 * (1 + 1e-12), "constant", -1, 0.0)):
        agn.check_trigger_rate(o, *args)
    for args in ((3e-6,), (2e-6, "constant"), (1.001e-6,), (1e-6, "cosine"), (1e-6, "constant", 10, 0.0),
                 (1e-6, "constant", -1, 0.1), (1e-6, "linear", -1, 0.0)):
        assert _raises(ValueError, agn.check_trigger_rate, o, *args), args
    plain = agn.parse_trigger(_BASE)                       # without the scaling nothing is checked
    for args in ((3e-6,), (1e-6, "cosine", 10, 0.1)):
        agn.check_trigger_rate(plain, *args)
    src = open(_TRAINER).read()                            # the trainer checks the detector's rate against the optimizer's
    assert "check_trigger_rate(trig_opts, float(optim.lr)" in src and "trig.lr_scaled" in src


def test_the_launcher():
    """The launcher, run to the trainer with a stand-in interpreter: the spec, the detector file and the refusals."""
    tmp = tempfile.mkdtemp()
    try:
        model = os.path.join(tmp, "Qwen3-test")
        os.makedirs(model)
        open(os.path.join(model, "config.json"), "w").write("{}")
        for f in ("train.parquet", "val.parquet"):
            open(os.path.join(tmp, f), "w").write("x")
        stub = os.path.join(tmp, "stub.sh")                        # prints its arguments and the detector's spec, trains nothing
        open(stub, "w").write('#!/bin/bash\necho "STUB ARGS $*"\necho "STUB TRIGGER ${GRPO_AG_TRIGGER:-none}"\n')
        os.chmod(stub, 0o755)

        def run(out, **env):
            base = {k: v for k, v in os.environ.items() if not k.startswith(("GRPO_", "TRIGGER_", "EXTRA_OVERRIDES", "LR"))}
            e = {**base, "MODEL": model, "TRAIN": os.path.join(tmp, "train.parquet"), "VAL": os.path.join(tmp, "val.parquet"),
                 "OUT": os.path.join(tmp, out), "ALGO": "drgrpo", "STAGE": "base", "PYTHON": stub, **env}
            return subprocess.run(["bash", _LAUNCHER], env=e, capture_output=True, text=True).stdout

        def spec_of(o):
            return o.split("STUB TRIGGER ")[1].split("\n")[0]

        o = run("a", TRIGGER_LR_SCALED="1", LR="1e-6")
        assert spec_of(o) == "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1,lr=1e-6,ref_lr=3e-6", o
        assert open(os.path.join(tmp, "a", "detector")).read() == "half=1,lr_scaled=1\n"
        assert " actor_rollout_ref.actor.optim.lr=1e-6 " in o.split("STUB ARGS ")[1].split("\n")[0]   # the optimizer's rate
        t = agn.EntropyTrigger(agn.parse_trigger(spec_of(o)))
        assert (t.window, t.weight) == (60, 0.1 / (3e-6 / 1e-6))
        o = run("a", LR="1e-6")                                    # the same folder without the option
        assert ("holds a run whose detector is half=1,lr_scaled=1; it cannot continue with TRIGGER_HALF=1 and "
                "TRIGGER_LR_SCALED=0") in o and "STUB" not in o, o
        o = run("a", TRIGGER_LR_SCALED="1", LR="1e-6", TRIGGER_FORCE="2")
        assert spec_of(o) == "entropy:frac=0.05,window=20,ema=0.1,warm=3,force=2,half=1,lr=1e-6,ref_lr=3e-6", o
        o = run("b")                                               # the default: no scaling, as on two-round-half-window
        assert spec_of(o) == "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1", o
        assert open(os.path.join(tmp, "b", "detector")).read() == "half=1\n"
        o = run("b", TRIGGER_LR_SCALED="1")
        assert ("holds a run whose detector is half=1; it cannot continue with TRIGGER_HALF=1 and "
                "TRIGGER_LR_SCALED=1") in o and "STUB" not in o, o
        o = run("c", TRIGGER_LR_SCALED="1")                        # the default rate, 3e-6: the same window and weight
        assert spec_of(o) == "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1,lr=3e-6,ref_lr=3e-6", o
        t = agn.EntropyTrigger(agn.parse_trigger(spec_of(o)))
        assert (t.window, t.weight) == (20, 0.1)
        o = run("d", TRIGGER_LR_SCALED="1", TRIGGER_HALF="0")
        assert "TRIGGER_LR_SCALED=1 is the window test and the half-window test" in o and "STUB" not in o, o
        assert not os.path.exists(os.path.join(tmp, "d"))
        for bad in ("2", "yes", ""):
            o = run("e", TRIGGER_LR_SCALED=bad)
            if bad == "":
                assert spec_of(o) == "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1", o   # empty: the default, 0
            else:
                assert "TRIGGER_LR_SCALED must be 0 or 1" in o and "STUB" not in o, (bad, o)
        o = run("f", TRIGGER_LR_SCALED="1", LR="5e-7")
        t = agn.EntropyTrigger(agn.parse_trigger(spec_of(o)))
        assert (t.window, t.weight) == (120, 0.1 / (3e-6 / 5e-7))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import sys

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"all {n} tests passed")
    sys.exit(0)
