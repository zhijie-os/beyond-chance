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
"""Tests of the two ablation options (numpy only).

    pytest tests/trainer/ppo/test_agn_ablation_on_cpu.py      or      python tests/trainer/ppo/test_agn_ablation_on_cpu.py

1. The detector's at=N (verl/trainer/ppo/agn.py): the switch at step N exactly, also where its own tests would fire earlier
   or later; parsing; at and force refused together; the state file keeps at=N and is the old one without it.
2. correction_on: GRPO_AG_CORRECTION unset or 1 keeps the correction, 0 switches it off, another value is refused.
3. The launcher (examples/agn/run_agn.sh) with a stand-in interpreter: TRIGGER_AT in the spec, its refusals; CORRECTION=0 in
   the AGN stage gives LrMultAdamW no second_moment and the trainer GRPO_AG_CORRECTION=0, writes OUT/correction, and a folder
   keeps it; CORRECTION=1 (the default) is the paper's AGN stage.
4. The trainer (verl/trainer/ppo/v1/trainer_base.py, read as text: it needs torch to import): every function that computes the
   factor (noise_ema) reads GRPO_AG_CORRECTION, the two-round path sets the factor to 1 before it writes it, and the factor
   writer, run on its own, refuses any factor other than 1 while GRPO_AG_CORRECTION=0. On 12-18 the switch was only in the
   emulation's path (_agn), and the two-round path (_agn_two_round) wrote the correction's factor.
"""

import importlib.util
import json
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


def _series(n, seed, fall=0.08):
    """An entropy series that falls and then flattens, with noise: the detector's own tests fire on it."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    return 0.4 + 0.6 * np.exp(-fall * t) + 0.004 * rng.standard_normal(n)


def _fire(opts, h):
    trig = agn.EntropyTrigger(opts)
    for step, x in enumerate(h, 1):
        trig.update(step, x)
        if trig.fired:
            return trig.fired_step, trig
    return None, trig


def test_parse_at():
    o = agn.parse_trigger("entropy:frac=0.05,window=20,ema=0.1,warm=3,at=68,half=1")
    assert o["at"] == 68 and isinstance(o["at"], int) and o["force"] == 0 and o["half"] == 1
    assert agn.parse_trigger("entropy")["at"] == 0
    assert _raises(ValueError, agn.parse_trigger, "entropy:at=-1")
    assert _raises(ValueError, agn.parse_trigger, "entropy:at=5,force=2")


def test_at_switches_exactly_there():
    for half in (0, 1):
        for seed in range(6):
            h = _series(300, seed)
            base = agn.parse_trigger(f"entropy:frac=0.05,window=20,ema=0.1,warm=3,half={half}")
            natural, _ = _fire(base, h)
            assert natural is not None and natural > 21, (half, seed, natural)
            for at in (1, 2, natural - 5, natural, natural + 7, 150, 299):
                got, trig = _fire({**base, "at": at}, h)
                assert got == at, (half, seed, natural, at, got)


def test_at_state_file():
    base = agn.parse_trigger("entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1")
    h = _series(120, 3)
    t1 = agn.EntropyTrigger({**base, "at": 50})
    for step in range(1, 31):
        t1.update(step, h[step - 1])
    d = json.loads(t1.to_text())
    assert d["opts"]["at"] == 50 and d["fired_step"] is None
    t2 = agn.EntropyTrigger.from_text(t1.to_text(), {**base, "at": 50})   # a resume
    for step in range(31, 121):
        t2.update(step, h[step - 1])
    assert t2.fired_step == 50
    t3 = agn.EntropyTrigger(base)                                          # without at: the file has no at key, as before
    t3.update(1, h[0])
    assert "at" not in json.loads(t3.to_text())["opts"]


def test_correction_on():
    assert agn.correction_on(None) is True and agn.correction_on("1") is True and agn.correction_on(" 1 ") is True
    assert agn.correction_on("0") is False and agn.correction_on(" 0") is False
    for bad in ("2", "", "no", "off"):
        assert _raises(ValueError, agn.correction_on, bad), bad


def _setup(tmp):
    model = os.path.join(tmp, "Qwen3-test")
    os.makedirs(model)
    open(os.path.join(model, "config.json"), "w").write("{}")
    for f in ("train.parquet", "val.parquet"):
        open(os.path.join(tmp, f), "w").write("x")
    stub = os.path.join(tmp, "stub.sh")      # prints its arguments and the AGN variables, trains nothing
    open(stub, "w").write('#!/bin/bash\necho "STUB ARGS $*"\necho "STUB TRIGGER ${GRPO_AG_TRIGGER:-none}"\n'
                          'echo "STUB CORRECTION ${GRPO_AG_CORRECTION:-unset}"\necho "STUB ADAPTIVE ${GRPO_ADAPTIVE_G:-unset}"\n')
    os.chmod(stub, 0o755)

    def run(out, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith(("GRPO_", "TRIGGER_", "EXTRA_OVERRIDES", "CORRECTION"))}
        e = {**base, "MODEL": model, "TRAIN": os.path.join(tmp, "train.parquet"), "VAL": os.path.join(tmp, "val.parquet"),
             "OUT": os.path.join(tmp, out), "ALGO": "drgrpo", "STAGE": "base", "PYTHON": stub, **env}
        return subprocess.run(["bash", _LAUNCHER], env=e, capture_output=True, text=True).stdout
    return run


def _at_switch(tmp, out, T=5):
    """A folder whose base stage stopped at its fire step T, as the launcher leaves it."""
    d = os.path.join(tmp, out)
    os.makedirs(os.path.join(d, "ckpt", f"global_step_{T}"))
    open(os.path.join(d, "stage"), "w").write("drgrpo:base\n")
    open(os.path.join(d, "sampler"), "w").write("two_round\n")
    open(os.path.join(d, "detector"), "w").write("half=1\n")
    open(os.path.join(d, "ckpt", "latest_checkpointed_iteration.txt"), "w").write(f"{T}")
    json.dump({"opts": {}, "fired_step": T, "last_step": T}, open(os.path.join(d, "ckpt", "ag_trigger.json"), "w"))
    open(os.path.join(d, "ckpt", "lr_mult.txt"), "w").write(f"{T} 1.0 0.25 0.25 ema units=1\n")   # the base stage's EMAs at T
    return d


def _override(o):
    return [a for a in o.split("STUB ARGS ")[1].split("\n")[0].split() if a.startswith("actor_rollout_ref.actor.optim.override_optimizer_config=")]


def test_the_launchers_trigger_at():
    tmp = tempfile.mkdtemp()
    try:
        run = _setup(tmp)
        o = run("a", TRIGGER_AT="68")
        assert "STUB TRIGGER entropy:frac=0.05,window=20,ema=0.1,warm=3,at=68,half=1" in o, o
        agn.parse_trigger(o.split("STUB TRIGGER ")[1].split("\n")[0])
        for bad in ("0", "-3", "x", "5.5"):
            o = run(f"b{bad}", TRIGGER_AT=bad)
            assert "TRIGGER_AT must be a step >= 1" in o and "STUB" not in o, (bad, o)
        o = run("c", TRIGGER_AT="68", TRIGGER_FORCE="2")
        assert "TRIGGER_AT and TRIGGER_FORCE cannot both be set" in o and "STUB" not in o, o
        o = run("d")
        assert "STUB TRIGGER entropy:frac=0.05,window=20,ema=0.1,warm=3,half=1" in o, o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_launchers_correction():
    tmp = tempfile.mkdtemp()
    try:
        run = _setup(tmp)
        d = _at_switch(tmp, "off")
        o = run("off", STAGE="agn", CORRECTION="0")
        assert "STUB CORRECTION 0" in o and "two_round=1" in o.split("STUB ADAPTIVE ")[1].split("\n")[0], o
        ov = _override(o)
        assert len(ov) == 1 and "lr_mult_file:" in ov[0] and "second_moment" not in ov[0], ov
        assert open(os.path.join(d, "correction")).read() == "correction=0\n"
        o = run("off", STAGE="agn")                                     # the folder keeps CORRECTION=0
        assert "holds a run with correction=0; it cannot continue with CORRECTION=1" in o and "STUB" not in o, o
        d = _at_switch(tmp, "on")
        o = run("on", STAGE="agn")                                      # the default: the paper's AGN stage
        assert "STUB CORRECTION unset" in o, o
        ov = _override(o)
        assert len(ov) == 1 and ov[0].endswith(",second_moment:True}"), ov
        assert open(os.path.join(d, "correction")).read() == "correction=1\n"
        o = run("base0", CORRECTION="0")                                # the base stage: no correction to switch off
        assert "STUB CORRECTION unset" in o and "second_moment" not in _override(o)[0], o
        assert not os.path.exists(os.path.join(tmp, "base0", "correction"))
        o = run("bad", CORRECTION="2")
        assert "CORRECTION must be 0 or 1" in o and "STUB" not in o, o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_TRAINER = os.path.join(_REPO, "verl", "trainer", "ppo", "v1", "trainer_base.py")


def _trainer_functions():
    import ast

    src = open(_TRAINER).read()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef):
            out.setdefault(node.name, []).append(ast.get_source_segment(src, node))
    return out


def test_every_agn_path_reads_the_switch():
    fns = _trainer_functions()
    users = sorted({name for name, segs in fns.items() for seg in segs if "noise_ema(" in seg})
    assert "_agn" in users and "_agn_two_round" in users, users
    for name in users:
        for seg in fns[name]:
            assert "correction_on(" in seg, f"{name} computes the factor without reading GRPO_AG_CORRECTION"
    (seg,) = fns["_agn_two_round"]
    i = seg.index('if not correction_on(os.environ.get("GRPO_AG_CORRECTION")):')
    j = seg.index("factor = 1.0", i)
    k = seg.index("self._agn_write_factor(", j)
    assert i < j < k
    (seg,) = fns["_agn_write_factor"]
    assert "correction_on(" in seg and "raise RuntimeError" in seg, seg


def _writer():
    import textwrap

    (seg,) = _trainer_functions()["_agn_write_factor"]
    line = "from verl.trainer.ppo.agn import EMULATION_UNITS, correction_on"
    assert seg.count(line) == 1, seg
    ns = {"os": os, "EMULATION_UNITS": agn.EMULATION_UNITS, "correction_on": agn.correction_on}
    exec(textwrap.dedent(seg).replace(line, "pass"), ns)
    return ns["_agn_write_factor"]


def test_the_writer_refuses_a_factor_with_the_correction_off():
    write = _writer()
    tmp = tempfile.mkdtemp()
    old = os.environ.pop("GRPO_AG_CORRECTION", None)
    try:
        f = os.path.join(tmp, "ck", "lr_mult.txt")
        state = (2.0e3, 4.0e3)
        for val in (None, "1"):
            os.environ.pop("GRPO_AG_CORRECTION", None)
            if val is not None:
                os.environ["GRPO_AG_CORRECTION"] = val
            write(f, 69, 0.996, state, units=1.0)
            assert open(f).read().split()[:2] == ["69", "0.996000"], open(f).read()
        os.environ["GRPO_AG_CORRECTION"] = "0"
        assert _raises(RuntimeError, write, f, 70, 0.995, state, 1.0)
        assert open(f).read().split()[:2] == ["69", "0.996000"], open(f).read()      # nothing was written
        write(f, 70, 1.0, state, units=1.0)
        assert open(f).read().split()[:2] == ["70", "1.000000"], open(f).read()
        os.environ["GRPO_AG_CORRECTION"] = "yes"
        assert _raises(ValueError, write, f, 71, 1.0, state, 1.0)
    finally:
        os.environ.pop("GRPO_AG_CORRECTION", None)
        if old is not None:
            os.environ["GRPO_AG_CORRECTION"] = old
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
