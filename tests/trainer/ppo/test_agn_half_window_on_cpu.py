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
"""Tests of the plateau detector's half-window test (verl/trainer/ppo/agn.py, EntropyTrigger with half=1; numpy only).

    pytest tests/trainer/ppo/test_agn_half_window_on_cpu.py      or      python tests/trainer/ppo/test_agn_half_window_on_cpu.py

1. With half=0 the detector is the one of the branch two-round (ba1e2137), kept below as _OrigEntropyTrigger: the same
   firing, the same info at every step and the same state file, on random series and options, also across a resume.
2. With half=1 the fire step is the first step t > window at which both h_{t-window} - h_t < frac (h_0 - h_t) and
   h_{floor(t/2)} - h_t < zeta (h_0 - h_t) hold, by a computation written here, and never before the window test's own step.
3. zeta = sqrt(frac) / (1 + sqrt(frac)), the half-window share of an exponential fall when a share 1 - frac of it is done.
4. A resume gives the same result, and a resume from an older checkpoint (roll_back) gives the state of an uninterrupted run.
5. A state file without the series is refused with half=1; the options; the launcher's spec, detector file and overrides.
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


def direct(h, o):
    """Per step t (1-indexed): h_t, h_0, and whether the window test and the half-window test hold, written out here (not with
    the module's code): h_t is the EMA from h_1 = H_1, h_0 the mean of the first `warm` values, both tests from t = window + 1."""
    E, first, out = {}, [], {}
    zeta = math.sqrt(o["frac"]) / (1 + math.sqrt(o["frac"]))
    for t, x in enumerate(h, start=1):
        if len(first) < o["warm"]:
            first.append(x)
        h0 = sum(first) / len(first)
        E[t] = x if t == 1 else (1 - o["ema"]) * E[t - 1] + o["ema"] * x
        w_ok = t > o["window"] and E[t - o["window"]] - E[t] < o["frac"] * (h0 - E[t])
        h_ok = t > o["window"] and E[t // 2] - E[t] < zeta * (h0 - E[t])
        out[t] = (E[t], h0, w_ok, h_ok, E[t // 2] - E[t] if t >= 2 else float("nan"))
    return out


def first(d, k):
    return next((t for t in sorted(d) if d[t][k]), None)


def first_both(d):
    return next((t for t in sorted(d) if d[t][2] and d[t][3]), None)


# ---- tests ----------------------------------------------------------------------------------------------------------------


def test_half_0_is_the_old_detector():
    n_fired = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        spec = (f"entropy:frac={rng.uniform(0.01, 0.2):.3f},window={int(rng.integers(1, 40))},ema={rng.uniform(0.02, 1):.3f},"
                f"warm={int(rng.integers(1, 6))}" + (f",force={int(rng.integers(1, 300))}" if seed % 7 == 0 else ""))
        new_spec = spec + (",half=0" if seed % 2 == 0 else "")
        new = agn.EntropyTrigger(agn.parse_trigger(new_spec))
        old = _OrigEntropyTrigger(_orig_parse_trigger(spec))
        h = entropy_series(rng)
        if seed % 3 == 0:
            h = h[:50] + [x + 0.002 * k for k, x in enumerate(h[50:])]                # an entropy that rises again
        for s, x in enumerate(h, start=1):
            if s in (37, 151):                                                     # a resume, across the two classes
                new, old = agn.EntropyTrigger.from_text(old.to_text(), new.o), _OrigEntropyTrigger.from_text(new.to_text(), old.o)
            fn, i_new = new.update(s, x)
            fo, i_old = old.update(s, x)
            assert fn == fo and repr(i_new) == repr(i_old), (seed, s)
            if s % 50 == 0:
                assert new.to_text() == old.to_text(), (seed, s)
        assert not new.uses_half and new.series == []
        n_fired += new.fired
    assert n_fired > 30


def test_half_1_against_a_direct_computation():
    kinds = {"at the window test": 0, "later": 0, "never": 0}
    for seed in range(120):
        rng = np.random.default_rng(1000 + seed)
        if seed % 4 == 0:
            o = agn.parse_trigger(f"entropy:frac={rng.uniform(0.02, 0.15):.3f},window={int(rng.integers(5, 30))},"
                                  f"ema={rng.uniform(0.05, 0.5):.3f},warm={int(rng.integers(1, 5))},half=1")
        else:
            o = agn.parse_trigger("entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1")
        h = entropy_series(rng, tau=1500.0 if seed % 10 == 9 else None)          # some still falling at step 400
        d = direct(h, o)
        tw, tb = first(d, 2), first_both(d)
        trig = agn.EntropyTrigger(o)
        for s, x in enumerate(h, start=1):
            fired, info = trig.update(s, x)
            e, h0, _, _, hd = d[s]
            assert abs(info["ema"] - e) < 1e-12 and abs(info["h0"] - h0) < 1e-12, (seed, s)
            assert (math.isnan(hd) and math.isnan(info["half_drop"])) or abs(info["half_drop"] - hd) < 1e-12, (seed, s)
            want = hd / (h0 - e) if (h0 - e > 0 and hd == hd) else float("nan")
            assert (math.isnan(want) and math.isnan(info["half_share"])) or abs(info["half_share"] - want) < 1e-9, (seed, s)
            assert fired == (tb is not None and s >= tb), (seed, s, tb)
        assert trig.fired_step == tb, (seed, tb, trig.fired_step)
        assert tb is None or (tw is not None and tb >= tw)                          # never before the window test
        assert [r[0] for r in trig.series] == list(range(1, len(h) + 1))
        kinds["never" if tb is None else ("at the window test" if tb == tw else "later")] += 1
    assert all(v >= 3 for v in kinds.values()), kinds


def test_zeta():
    for f in (0.01, 0.05, 0.1, 0.2):
        z = agn.EntropyTrigger(agn.parse_trigger(f"entropy:frac={f},half=1")).zeta
        assert abs(z - math.sqrt(f) / (1 + math.sqrt(f))) < 1e-15
        x = math.sqrt(f)                    # e^{-t/(2 tau)} when e^{-t/tau} = f: a share 1 - f of the fall done
        assert abs((x - x * x) / (1 - x * x) - z) < 1e-12
    assert abs(agn.EntropyTrigger(agn.parse_trigger("entropy:half=1")).zeta - 0.18274399763) < 1e-10


def test_the_half_window_test_holds_back_the_window_test():
    # a fall that pauses for 30 steps from step 40: the window test holds during the pause, the half-window test only once
    # the fall has ended
    h = [0.3 + 0.7 * math.exp(-t / 25.0) for t in range(1, 401)]
    h = h[:40] + [h[40]] * 30 + h[40:370]
    o = agn.parse_trigger("entropy:half=1")
    d = direct(h, o)
    tw, tb = first(d, 2), first_both(d)
    assert tw is not None and 40 < tw <= 70 and tb is not None and tb > 100, (tw, tb)
    a, b = agn.EntropyTrigger(o), agn.EntropyTrigger(agn.parse_trigger("entropy"))
    for s, x in enumerate(h, start=1):
        a.update(s, x)
        b.update(s, x)
    assert a.fired_step == tb and b.fired_step == tw


def test_resume_keeps_the_state():
    rng = np.random.default_rng(7)
    h = entropy_series(rng)
    o = agn.parse_trigger("entropy:half=1")
    a, b = agn.EntropyTrigger(o), agn.EntropyTrigger(o)
    for s, x in enumerate(h, start=1):
        if s in (2, 23, 90, 160, 301):
            b = agn.EntropyTrigger.from_text(b.to_text(), o)
        (fa, ia), (fb, ib) = a.update(s, x), b.update(s, x)
        assert fa == fb and repr(ia) == repr(ib), s
    assert a.fired and a.to_text() == b.to_text()
    assert repr(a.update(5, 0.1)) == repr(a.update(5, 0.1))                       # an old step is ignored
    d = json.loads(a.to_text())
    assert [r[0] for r in d["series"]] == list(range(1, len(h) + 1)) and d["opts"]["half"] == 1


def test_roll_back_is_exact():
    o = agn.parse_trigger("entropy:half=1")
    n_cleared = 0
    for seed in range(40):
        rng = np.random.default_rng(500 + seed)
        h = entropy_series(rng, n=300)
        a = agn.EntropyTrigger(o)
        for s, x in enumerate(h, start=1):
            a.update(s, x)
        k = int(rng.integers(30, 300))
        c = int(rng.integers(1, k)) if seed % 5 else int(rng.integers(1, 3))        # sometimes back into the first steps
        b = agn.EntropyTrigger(o)
        for s, x in enumerate(h[:k], start=1):
            b.update(s, x)
        b = agn.EntropyTrigger.from_text(b.to_text(), o)
        was = b.fired_step
        b.roll_back(c)
        n_cleared += was is not None and was > c
        assert b.last_step == c and (b.fired_step is None or b.fired_step <= c)
        ref = agn.EntropyTrigger(o)                                                 # the state an uninterrupted run had at c
        for s, x in enumerate(h[:c], start=1):
            ref.update(s, x)
        assert b.to_text() == ref.to_text(), (seed, k, c)
        for s in range(c + 1, len(h) + 1):
            b.update(s, h[s - 1])
        assert b.to_text() == a.to_text() and b.fired_step == a.fired_step, (seed, k, c)
    assert n_cleared >= 5, n_cleared
    t = agn.EntropyTrigger(o)
    for s, x in enumerate([1.0, 0.9, 0.8], start=1):
        t.update(s, x)
    before = t.to_text()
    t.roll_back(3)
    t.roll_back(10)
    assert t.to_text() == before                                                    # nothing after the step: unchanged
    assert _raises(ValueError, agn.EntropyTrigger(agn.parse_trigger("entropy")).roll_back, 3)   # half=0 cannot roll back


def test_a_state_file_without_the_series():
    h = [0.3 + 0.7 * math.exp(-t / 30.0) for t in range(1, 201)]
    old = _OrigEntropyTrigger(_orig_parse_trigger("entropy"))
    for s, x in enumerate(h[:50], start=1):
        old.update(s, x)
    text = old.to_text()
    assert _raises(ValueError, agn.EntropyTrigger.from_text, text, agn.parse_trigger("entropy:half=1"))
    new = agn.EntropyTrigger.from_text(text, agn.parse_trigger("entropy"))          # half=0: as before
    for s, x in enumerate(h[50:], start=51):
        assert repr(new.update(s, x)) == repr(old.update(s, x))
    assert old.fired
    assert _raises(ValueError, agn.EntropyTrigger.from_text, old.to_text(), agn.parse_trigger("entropy:half=1"))
    fresh = _OrigEntropyTrigger(_orig_parse_trigger("entropy")).to_text()
    assert agn.EntropyTrigger.from_text(fresh, agn.parse_trigger("entropy:half=1")).last_step is None   # a fresh file


def test_options():
    assert agn.parse_trigger("entropy")["half"] == 0 and agn.parse_trigger("entropy:half=1")["half"] == 1
    assert agn.parse_trigger("entropy:half=1.0")["half"] == 1 and isinstance(agn.parse_trigger("entropy:half=1.0")["half"], int)
    for bad in ("entropy:half=2", "entropy:half=0.5", "entropy:half=-1", "entropy:halfwindow=1", "entropy:zeta=0.2"):
        assert _raises(ValueError, agn.parse_trigger, bad), bad
    trig = agn.EntropyTrigger(agn.parse_trigger("entropy:force=5,half=1"))
    assert [trig.update(s, 1.0)[0] for s in range(1, 7)] == [False] * 4 + [True, True]   # force (tests only) fires anyway
    assert json.loads(agn.EntropyTrigger(agn.parse_trigger("entropy:half=0")).to_text())["opts"] == \
        {"frac": 0.05, "window": 20, "ema": 0.1, "warm": 3, "force": 0}             # half=0: the file of ba1e2137


def _bash_lines(names):
    """The launcher's lines that set TRIGGER_HALF and TRIG, run in bash."""
    lines = [x for x in open(_LAUNCHER) if x.startswith(names)]
    assert len(lines) == len(names), lines
    return "".join(lines)


def test_the_launchers_spec():
    code = _bash_lines(("TRIGGER_HALF=", "case \"$TRIGGER_HALF\"", "TRIG="))
    base = {k: v for k, v in os.environ.items() if k not in ("TRIGGER_FORCE", "TRIGGER_HALF")}
    for env, want in (({}, "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1"),
                      ({"TRIGGER_HALF": "0"}, "entropy:frac=0.05,window=20,ema=0.1,warm=3,half=0"),
                      ({"TRIGGER_FORCE": "2"}, "entropy:frac=0.05,window=20,ema=0.1,warm=3,force=2,half=1")):
        out = subprocess.run(["bash", "-c", "set -euo pipefail\n" + code + 'printf %s "$TRIG"'], env={**base, **env},
                             capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout == want, (env, out.stdout, out.stderr)
        agn.parse_trigger(out.stdout)
    for bad in ("2", "yes", "1 "):
        out = subprocess.run(["bash", "-c", "set -euo pipefail\n" + code], env={**base, "TRIGGER_HALF": bad},
                             capture_output=True, text=True)
        assert out.returncode == 1 and "TRIGGER_HALF must be 0 or 1" in out.stdout, (bad, out.stdout)


def test_the_launchers_detector_file_and_overrides():
    """The launcher, run to the trainer with a stand-in interpreter: the detector file, the refusals, EXTRA_OVERRIDES."""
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
            base = {k: v for k, v in os.environ.items() if not k.startswith(("GRPO_", "TRIGGER_", "EXTRA_OVERRIDES"))}
            e = {**base, "MODEL": model, "TRAIN": os.path.join(tmp, "train.parquet"), "VAL": os.path.join(tmp, "val.parquet"),
                 "OUT": os.path.join(tmp, out), "ALGO": "drgrpo", "STAGE": "base", "PYTHON": stub, **env}
            return subprocess.run(["bash", _LAUNCHER], env=e, capture_output=True, text=True).stdout

        o = run("a")
        assert "STUB TRIGGER entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1" in o, o
        assert open(os.path.join(tmp, "a", "detector")).read() == "half=1\n"
        last = o.split("STUB ARGS ")[1].split("\n")[0].split()[-1]
        assert "EXTRA_OVERRIDES" not in o and last.startswith("actor_rollout_ref.actor.optim.override_optimizer_config="), last
        o = run("a", TRIGGER_HALF="0")
        assert "holds a run whose detector is half=1; it cannot continue with TRIGGER_HALF=0" in o and "STUB" not in o, o
        o = run("a", EXTRA_OVERRIDES="actor_rollout_ref.rollout.gpu_memory_utilization=0.4 a.b=1")
        assert "    EXTRA_OVERRIDES: actor_rollout_ref.rollout.gpu_memory_utilization=0.4 a.b=1" in o, o
        assert o.split("STUB ARGS ")[1].split("\n")[0].endswith("actor_rollout_ref.rollout.gpu_memory_utilization=0.4 a.b=1")
        os.makedirs(os.path.join(tmp, "old"))                      # a folder of an earlier release: a stage file, no detector
        open(os.path.join(tmp, "old", "stage"), "w").write("drgrpo:base\n")
        open(os.path.join(tmp, "old", "sampler"), "w").write("two_round\n")
        o = run("old")
        assert "holds a run whose detector is half=0; it cannot continue with TRIGGER_HALF=1" in o and "STUB" not in o, o
        o = run("old", TRIGGER_HALF="0")
        assert "STUB TRIGGER entropy:frac=0.05,window=20,ema=0.1,warm=3,half=0" in o, o
        assert open(os.path.join(tmp, "old", "detector")).read() == "half=0\n"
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
