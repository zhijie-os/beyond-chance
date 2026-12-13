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
"""Tests of the plateau detector's reward test (verl/trainer/ppo/agn.py, EntropyTrigger with reward_share; numpy only).

    pytest tests/trainer/ppo/test_agn_reward_trigger_on_cpu.py      or      python tests/trainer/ppo/test_agn_reward_trigger_on_cpu.py

1. Without reward_share the detector is the one of the branch two-round (ba1e2137), kept below as _OrigEntropyTrigger: the same
   firing, the same info at every step and the same state file, on random series and options, also across a resume.
2. With reward_share the fire step is the first step from tau_H (the entropy test's first step) at which
   Delta_t < rho_R D_t, by a computation written here; so are tau_H and D_t, Delta_t at every step.
3. The reward test is not read before the entropy test holds, a constant reward never passes it, a resume gives the same
   result, and a resume from an older checkpoint forgets the rewards after it.
4. A state file without rewards is refused when the reward test still needs them; the options and the launcher's spec.
"""

import importlib.util
import json
import math
import os
import subprocess

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "..", "..", "verl", "trainer", "ppo", "agn.py")
_spec = importlib.util.spec_from_file_location("agn", _PATH)   # loaded from its file: no torch or ray needed
agn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agn)
_LAUNCHER = os.path.join(_HERE, "..", "..", "..", "examples", "agn", "run_agn.sh")


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


# ---- the detector of the branch two-round (ba1e2137), unchanged but for its names ------------------------------------------

_ORIG_TRIGGER_DEFAULTS = {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0}


def _orig_parse_trigger(spec, defaults=None):
    """'entropy' or 'entropy:frac=0.05,window=20,ema=0.1,warm=3' -> dict over `defaults` (_ORIG_TRIGGER_DEFAULTS if None; window,
    warm and force are ints). Another kind or an unknown key is refused. force=N is for tests only: the detector fires at step
    N whatever the entropy, so a short run reaches the switch."""
    kind, _, rest = (spec or "").strip().partition(":")
    if kind != "entropy":
        raise ValueError(f"trigger must be 'entropy[:k=v,...]', got {spec!r}")
    out = dict(_ORIG_TRIGGER_DEFAULTS if defaults is None else defaults)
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


class _OrigEntropyTrigger:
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


# ---- made-up series -------------------------------------------------------------------------------------------------------


def entropy_series(rng, n=400):
    """A falling, flattening entropy with noise."""
    t = np.arange(1, n + 1)
    tau = rng.uniform(8, 40)
    h = 0.3 + 0.7 * np.exp(-t / tau) + rng.normal(0, rng.uniform(0.0, 0.01), n)
    return [float(x) for x in h]


def reward_series(rng, n=400, tau=None, noise=None):
    """A rising, flattening mean reward with noise."""
    t = np.arange(1, n + 1)
    tau = rng.uniform(10, 400) if tau is None else tau
    noise = rng.uniform(0.0, 0.04) if noise is None else noise
    r = 0.2 + 0.3 * (1 - np.exp(-t / tau)) + rng.normal(0, noise, n)
    return [float(x) for x in r]


def direct(h, r, o):
    """tau_H, tau and per step (D_t, Delta_t), written out here (not with the module's code)."""
    ema, hist, first, tau_h, tau, dd = None, [], [], None, None, {}
    for i, (x, y) in enumerate(zip(h, r), start=1):
        if len(first) < o["warm"]:
            first.append(x)
        h0 = sum(first) / len(first)
        ema = x if ema is None else (1 - o["ema"]) * ema + o["ema"] * x
        hist.append(ema)
        ok = len(hist) > o["window"] and hist[-o["window"] - 1] - ema < o["frac"] * (h0 - ema)
        if tau_h is None and ok:
            tau_h = i
        if tau is None:
            rr = np.array(r[:i])
            r0 = float(rr[: o["warm"]].mean())
            last, prev = rr[i // 2:i], rr[i // 4:i // 2]          # steps i//2+1 .. i and i//4+1 .. i//2
            if len(last) and len(prev):
                d, delta = float(last.mean()) - r0, float(last.mean()) - float(prev.mean())
                dd[i] = (d, delta)
                if tau_h is not None and delta < o["reward_share"] * d:
                    tau = i
    return tau_h, tau, dd


# ---- tests ----------------------------------------------------------------------------------------------------------------


def test_without_reward_share_it_is_the_old_detector():
    n_fired = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        spec = (f"entropy:frac={rng.uniform(0.01, 0.2):.3f},window={int(rng.integers(1, 40))},ema={rng.uniform(0.02, 1):.3f},"
                f"warm={int(rng.integers(1, 6))}" + (f",force={int(rng.integers(1, 300))}" if seed % 7 == 0 else ""))
        if seed % 5 == 0:
            spec += ",reward_share=0"
        new = agn.EntropyTrigger(agn.parse_trigger(spec))
        old = _OrigEntropyTrigger(_orig_parse_trigger(spec.replace(",reward_share=0", "")))
        h, r = entropy_series(rng), reward_series(rng)
        if seed % 3 == 0:
            h = h[:50] + [x + 0.002 * k for k, x in enumerate(h[50:])]                # an entropy that rises again
        for s, (x, y) in enumerate(zip(h, r), start=1):
            if s in (37, 151):                                                     # a resume, across the two classes
                new, old = agn.EntropyTrigger.from_text(old.to_text(), new.o), _OrigEntropyTrigger.from_text(new.to_text(), old.o)
            fn, i_new = new.update(s, x, y if s % 2 else None)                     # a reward is ignored without reward_share
            fo, i_old = old.update(s, x)
            assert fn == fo and repr(i_new) == repr(i_old), (seed, s)
            if s % 50 == 0:
                assert new.to_text() == old.to_text(), (seed, s)
        n_fired += new.fired
    assert n_fired > 30


def test_reward_test_against_a_direct_computation():
    kinds = {"at tau_H": 0, "after tau_H": 0, "never": 0}
    for seed in range(80):
        rng = np.random.default_rng(1000 + seed)
        rho = float(rng.uniform(0.05, 0.3))
        o = agn.parse_trigger(f"entropy:frac=0.05,window=20,ema=0.1,warm=3,reward_share={rho}")
        h = entropy_series(rng)
        tau_r = [15.0, 2000.0][seed % 2] if seed % 10 == 0 else None                # a fast and a never-flat reward too
        r = reward_series(rng, tau=tau_r)
        tau_h, tau, dd = direct(h, r, o)
        trig = agn.EntropyTrigger(o)
        for s, (x, y) in enumerate(zip(h, r), start=1):
            fired, info = trig.update(s, x, y)
            assert info["entropy_step"] == (tau_h if tau_h is not None and s >= tau_h else None), (seed, s)
            if tau is None or s <= tau:
                d, delta = dd.get(s, (float("nan"), float("nan")))
                assert (math.isnan(d) and math.isnan(info["reward_rise"])) or abs(d - info["reward_rise"]) < 1e-12, (seed, s)
                assert (math.isnan(delta) and math.isnan(info["reward_recent"])) or abs(delta - info["reward_recent"]) < 1e-12
            assert fired == (tau is not None and s >= tau), (seed, s, tau)
        assert trig.fired_step == tau and trig.entropy_step == tau_h, (seed, tau, trig.fired_step, tau_h, trig.entropy_step)
        assert tau is None or tau >= tau_h
        kinds["never" if tau is None else ("at tau_H" if tau == tau_h else "after tau_H")] += 1
    assert all(v >= 3 for v in kinds.values()), kinds


def test_the_reward_test_waits_for_the_entropy_test():
    # a reward flat from step 30 on passes its test long before the entropy flattens: the detector fires at tau_H
    h = [0.3 + 0.7 * math.exp(-t / 30.0) for t in range(1, 401)]
    r = [0.2 + 0.3 * min(t, 30) / 30.0 for t in range(1, 401)]
    o = agn.parse_trigger("entropy:reward_share=0.1")
    tau_h, tau, dd = direct(h, r, o)
    assert tau_h is not None and tau_h > 60 and any(dd[s][1] < 0.1 * dd[s][0] for s in range(40, tau_h))
    trig = agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h, r), start=1):
        trig.update(s, x, y)
    assert trig.fired_step == tau_h == tau
    # a reward still rising at tau_H moves the switch later; a constant reward never passes (0 < 0 is false)
    r_slow = [0.2 + 0.3 * (1 - math.exp(-t / 50.0)) for t in range(1, 401)]
    trig = agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h, r_slow), start=1):
        trig.update(s, x, y)
    assert trig.entropy_step == tau_h and trig.fired_step is not None and trig.fired_step > tau_h + 100
    trig = agn.EntropyTrigger(o)
    assert not any(trig.update(s, x, 0.25)[0] for s, x in enumerate(h, start=1)) and trig.entropy_step == tau_h


def test_resume_keeps_the_reward_test():
    rng = np.random.default_rng(7)
    h, r = entropy_series(rng), reward_series(rng, tau=120.0, noise=0.01)
    o = agn.parse_trigger("entropy:reward_share=0.3")
    a, b = agn.EntropyTrigger(o), agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h, r), start=1):
        if s in (2, 23, 90, 160, 301):
            b = agn.EntropyTrigger.from_text(b.to_text(), o)
        (fa, ia), (fb, ib) = a.update(s, x, y), b.update(s, x, y)
        assert fa == fb and repr(ia) == repr(ib), s
    assert a.fired and a.fired_step > a.entropy_step and a.to_text() == b.to_text()
    assert repr(a.update(5, 0.1, 0.9)) == repr(a.update(5, 0.1, 0.9))           # an old step is ignored
    d = json.loads(a.to_text())
    assert [s for s, _ in d["rewards"]] == list(range(1, a.fired_step + 1))       # kept from step 1 to the fire step


def test_resume_from_an_older_checkpoint():
    # the trainer's resume from step k: the firing at or after k is cleared, last_step = k - 1, and drop_after(k - 1)
    h = [0.3 + 0.7 * math.exp(-t / 10.0) for t in range(1, 301)]                  # the entropy test holds early
    r = [0.2 + 0.3 * (1 - math.exp(-t / 60.0)) for t in range(1, 301)]
    o = agn.parse_trigger("entropy:reward_share=0.25")
    a = agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h, r), start=1):
        a.update(s, x, y)
    assert a.entropy_step < 100 < a.fired_step < 250
    b = agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h[:250], r[:250]), start=1):
        b.update(s, x, y)
    k = 101
    b = agn.EntropyTrigger.from_text(b.to_text(), o)
    if b.fired_step is not None and b.fired_step >= k:
        b.fired_step = None
    b.last_step = min(b.last_step, k - 1)
    b.drop_after(k - 1)
    assert b.entropy_step == a.entropy_step and [s for s, _ in b.rewards] == list(range(1, k))
    for s in range(k, 301):
        b.update(s, h[s - 1], r[s - 1])
    assert b.fired_step == a.fired_step and b.rewards == a.rewards
    # tau_H after the checkpoint is forgotten too, and R_0 is rebuilt from the rewards kept
    c = agn.EntropyTrigger(o)
    for s, (x, y) in enumerate(zip(h[:100], r[:100]), start=1):
        c.update(s, x, y)
    assert not c.fired and c.entropy_step is not None and c.entropy_step > 50
    c.drop_after(50)
    assert c.entropy_step is None and [s for s, _ in c.rewards] == list(range(1, 51)) and c.r_first == r[:3]
    c.drop_after(2)
    assert c.r_first == r[:2] and abs(c.r0 - (r[0] + r[1]) / 2) < 1e-15


def test_a_state_file_without_rewards():
    h = [0.3 + 0.7 * math.exp(-t / 30.0) for t in range(1, 201)]
    old = _OrigEntropyTrigger(_orig_parse_trigger("entropy"))
    for s, x in enumerate(h[:50], start=1):
        old.update(s, x)
    text = old.to_text()
    assert not old.fired
    assert _raises(ValueError, agn.EntropyTrigger.from_text, text, agn.parse_trigger("entropy:reward_share=0.1"))
    new = agn.EntropyTrigger.from_text(text, agn.parse_trigger("entropy"))       # without reward_share: as before
    for s, x in enumerate(h[50:], start=51):
        assert repr(new.update(s, x)) == repr(old.update(s, x))
    assert old.fired
    t2 = agn.EntropyTrigger.from_text(old.to_text(), agn.parse_trigger("entropy:reward_share=0.1"))   # fired already: kept
    assert t2.fired_step == old.fired_step and t2.update(201, 0.3, 0.4)[0]
    assert agn.EntropyTrigger.from_text(_OrigEntropyTrigger(_orig_parse_trigger("entropy")).to_text(),
                                        agn.parse_trigger("entropy:reward_share=0.1")).last_step is None   # a fresh file


def test_options_and_reward_needed():
    o = agn.parse_trigger("entropy:reward_share=0.1")
    assert o["reward_share"] == 0.1 and agn.parse_trigger("entropy")["reward_share"] == 0.0
    for bad in ("entropy:reward_share=-0.1", "entropy:reward_share=1", "entropy:reward_share=2", "entropy:reward=0.1"):
        assert _raises(ValueError, agn.parse_trigger, bad), bad
    trig = agn.EntropyTrigger(o)
    assert _raises(ValueError, trig.update, 1, 1.0)                               # the reward test needs the reward
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy:force=5,reward_share=0.1"))
    assert [trig.update(s, 1.0, 0.3)[0] for s in range(1, 7)] == [False] * 4 + [True, True]   # force (tests only) fires anyway


def test_the_launchers_spec():
    line = next(x for x in open(_LAUNCHER) if x.startswith("TRIG="))
    for env, want in (({}, "entropy:frac=0.05,window=20,ema=0.1,warm=3"),
                      ({"TRIGGER_REWARD_SHARE": "0.1"}, "entropy:frac=0.05,window=20,ema=0.1,warm=3,reward_share=0.1"),
                      ({"TRIGGER_FORCE": "2", "TRIGGER_REWARD_SHARE": "0.2"},
                       "entropy:frac=0.05,window=20,ema=0.1,warm=3,force=2,reward_share=0.2")):
        base = {k: v for k, v in os.environ.items() if k not in ("TRIGGER_FORCE", "TRIGGER_REWARD_SHARE")}
        out = subprocess.run(["bash", "-c", line + 'printf %s "$TRIG"'], env={**base, **env}, capture_output=True, text=True)
        assert out.stdout == want, (env, out.stdout, out.stderr)
        agn.parse_trigger(out.stdout)


if __name__ == "__main__":
    import sys

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"all {n} tests passed")
    sys.exit(0)
