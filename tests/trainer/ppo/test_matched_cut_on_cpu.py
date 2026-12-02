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
"""Tests of the matched cut's schedule: its reader in verl/trainer/ppo/agn.py and examples/agn/matched_cut.py (numpy only).

    pytest tests/trainer/ppo/test_matched_cut_on_cpu.py        or        python tests/trainer/ppo/test_matched_cut_on_cpu.py
"""

import contextlib
import importlib.util
import io
import math
import os
import pprint
import tempfile

import numpy as np

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *parts))   # loaded from its file: no torch or ray
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


agn = _load("agn", "verl", "trainer", "ppo", "agn.py")
tool = _load("matched_cut", "examples", "agn", "matched_cut.py")

T, LAST = 20, 40          # the fire step and the last step of the made-up runs


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def run_tool(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = tool.main([str(a) for a in argv])
    return code, out.getvalue()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def metrics_line(step, **metrics):
    """A line of verl's console logger: "step:<n> - <key>:<value> - ..." with pprint's format of each value."""
    return " - ".join([f"step:{step}"] + [f"continual/{k}:{pprint.pformat(v)}" for k, v in metrics.items()]) + "\n"


def ratio_of(step):
    return 0.2 + 0.5 * ((step * 7919) % 97) / 97.0


def agn_log(first=T + 1, last=LAST, base_steps=T, warm=False):
    """The log of a run that continued its base stage with AGN: the base stage's lines (factor 1; the warm rule of the paper's
    Dr. GRPO runs logs AGN's metrics with ag_on 0), then AGN's, with the EMA metrics put before the per-update ones."""
    lines = []
    for s in range(1, base_steps + 1):
        if warm:
            lines.append(metrics_line(s, ag_noise_var_ratio=1.0, ag_lr_mult_step=1.0, ag_on=0))
        else:
            lines.append(metrics_line(s, feed_energy=100.0 + s, trigger_lr_mult=1.0))
    for s in range(first, last + 1):
        r = ratio_of(s)
        lines.append(metrics_line(s, ag_noise_var_ratio_ema=0.9, ag_lr_mult=0.95, ag_noise_var_ratio=r,
                                  ag_lr_mult_step=float(np.sqrt(r)), ag_on=1))
    return "".join(lines)


def test_read_lr_schedule_and_the_tools_reader_agree():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "good.txt")
        write(good, "# a comment\n\n21 0.5\n 22   0.75 \n23 1.25e-1\n")
        assert agn.read_lr_schedule(good) == tool.read_schedule(good) == {21: 0.5, 22: 0.75, 23: 0.125}
        bad = ["21 0.5 x\n", "21\n", "x 0.5\n", "21.0 0.5\n", "21 abc\n", "21 0.5\n21 0.6\n", "21 0\n", "21 -0.5\n",
               "21 nan\n", "21 inf\n", "", "# only a comment\n"]
        for i, text in enumerate(bad):
            path = os.path.join(d, f"bad{i}.txt")
            write(path, text)
            assert raises(lambda p=path: agn.read_lr_schedule(p)), text
            assert raises(lambda p=path: tool.read_schedule(p)), text
        missing = os.path.join(d, "missing.txt")
        assert raises(lambda: agn.read_lr_schedule(missing), OSError) and raises(lambda: tool.read_schedule(missing), OSError)


def test_lr_schedule_factor_and_matched_cut_factor():
    sched = {21: 0.5, 22: 0.7}
    assert agn.lr_schedule_factor(sched, 21) == 0.5 and agn.lr_schedule_factor(sched, 22) == 0.7
    assert raises(lambda: agn.lr_schedule_factor(sched, 23))
    assert agn.matched_cut_factor(sched, 21, None) == 1.0                 # the detector has not fired
    assert agn.matched_cut_factor(sched, 20, 20) == 1.0                   # the fire step itself is the base algorithm's
    assert agn.matched_cut_factor(sched, 21, 20) == 0.5 and agn.matched_cut_factor(sched, 22, 20) == 0.7
    assert raises(lambda: agn.matched_cut_factor(sched, 23, 20))          # a step the schedule does not hold
    assert agn.matched_cut_factor(sched, 15, 19) == 1.0
    assert raises(lambda: agn.matched_cut_factor(sched, 21, 19))          # the schedule of a run that switched at another step


def test_build_writes_sqrt_of_each_logged_ratio():
    with tempfile.TemporaryDirectory() as d:
        log, out = os.path.join(d, "train.log"), os.path.join(d, "lr_schedule.txt")
        text = agn_log()
        # a step logged twice (a run continued from its last save): the last line stands
        text = text.replace(metrics_line(25, ag_noise_var_ratio_ema=0.9, ag_lr_mult=0.95, ag_noise_var_ratio=ratio_of(25),
                                         ag_lr_mult_step=float(np.sqrt(ratio_of(25))), ag_on=1),
                            metrics_line(25, ag_noise_var_ratio=0.9, ag_lr_mult_step=float(np.sqrt(0.9)), ag_on=1)
                            + metrics_line(25, ag_noise_var_ratio=ratio_of(25), ag_lr_mult_step=float(np.sqrt(ratio_of(25))),
                                           ag_on=1))
        # numpy 2 prints a numpy float as np.float64(...)
        text = text.replace(f"continual/ag_noise_var_ratio:{ratio_of(30)!r}",
                            f"continual/ag_noise_var_ratio:np.float64({ratio_of(30)!r})")
        write(log, text)
        code, msg = run_tool("build", "--agn-log", log, "--first", T + 1, "--last", LAST, "--dry-run")
        assert code == 0 and "not written" in msg and not os.path.exists(out)
        code, msg = run_tool("build", "--agn-log", log, "--first", T + 1, "--last", LAST, "--out", out)
        assert code == 0 and "written" in msg, msg
        sched = agn.read_lr_schedule(out)
        assert sched == {s: math.sqrt(ratio_of(s)) for s in range(T + 1, LAST + 1)}     # exact: the factors are written in full
        code, msg = run_tool("build", "--agn-log", log, "--first", T + 1, "--last", LAST, "--out", out)
        assert code == 0 and "unchanged" in msg                         # a run started again builds the same schedule
        changed = open(out).read().replace(f"{T + 1} {math.sqrt(ratio_of(T + 1))!r}", f"{T + 1} 0.5")
        write(out, changed)
        code, msg = run_tool("build", "--agn-log", log, "--first", T + 1, "--last", LAST, "--out", out)
        assert code == 1 and open(out).read() == changed                # another schedule is left as it is


def test_build_refuses_a_log_it_cannot_use():
    def refused(text, first=T + 1, last=LAST):
        with tempfile.TemporaryDirectory() as d:
            log, out = os.path.join(d, "train.log"), os.path.join(d, "lr_schedule.txt")
            write(log, text)
            code, msg = run_tool("build", "--agn-log", log, "--first", first, "--last", last, "--out", out)
            return code == 1 and msg.startswith("ERROR") and not os.path.exists(out)

    good = agn_log()
    line_30 = [x for x in good.splitlines(keepends=True) if x.startswith("step:30 ")][0]
    assert refused(good.replace(line_30, ""))                                                  # a step missing
    assert refused(good, last=LAST + 1)                                                        # the AGN run has not reached it
    assert refused(good.replace(line_30, line_30.replace("ag_on:1", "ag_on:0")))               # AGN not on
    assert refused(good.replace(line_30, metrics_line(30, ag_noise_var_ratio=0.0, ag_lr_mult_step=0.0, ag_on=1)))
    assert refused(good.replace(line_30, metrics_line(30, ag_noise_var_ratio=float("nan"), ag_on=1)))
    assert refused(good.replace(line_30, metrics_line(30, ag_noise_var_ratio=0.25, ag_lr_mult_step=0.6, ag_on=1)))  # root
    assert refused(good, first=T)                                       # step T is the base stage's: no ratio
    assert refused(agn_log(warm=True), first=T)                         # the warm rule's step T: AGN not on
    assert refused(good, first=T + 2)                                   # AGN was on at step T + 1, before the first step
    assert refused(good, first=LAST, last=LAST - 1)
    code, msg = run_tool("build", "--agn-log", "/nonexistent/train.log", "--first", T + 1, "--last", LAST, "--out", "x")
    assert code == 1
    with tempfile.TemporaryDirectory() as d:                            # the paper's Dr. GRPO runs: the warm rule before τ
        log, out = os.path.join(d, "train.log"), os.path.join(d, "lr_schedule.txt")
        write(log, agn_log(warm=True))
        assert run_tool("build", "--agn-log", log, "--first", T + 1, "--last", LAST, "--out", out)[0] == 0


def test_check_compares_the_applied_factors_after_the_base_stage():
    with tempfile.TemporaryDirectory() as d:
        agn_path, sched_path, log = os.path.join(d, "agn.log"), os.path.join(d, "lr_schedule.txt"), os.path.join(d, "train.log")
        write(agn_path, agn_log())
        assert run_tool("build", "--agn-log", agn_path, "--first", T + 1, "--last", LAST, "--out", sched_path)[0] == 0
        sched = agn.read_lr_schedule(sched_path)
        base = "".join(metrics_line(s, feed_energy=100.0 + s, trigger_lr_mult=1.0) for s in range(1, T + 1))

        def matched(factors):
            return base + "".join(metrics_line(s, feed_energy=50.0, trigger_lr_mult=f) for s, f in factors)

        right = [(s, sched[s]) for s in range(T + 1, LAST + 1)]

        def verdict(text):
            write(log, text)
            return run_tool("check", "--schedule", sched_path, "--log", log)

        code, msg = verdict(matched(right))
        assert code == 0 and msg.startswith("OK"), msg                  # the base stage's factor 1 is not compared
        assert verdict(matched([(s, f * (1 + 1e-6)) if s == 30 else (s, f) for s, f in right]))[0] == 1
        assert verdict(matched([(s, f) for s, f in right if s != 30]))[0] == 1
        assert verdict(matched(right[:-1]))[0] == 1                     # the run has not reached the last step
        assert verdict(matched(right + [(LAST + 1, 1.0)]))[0] == 1      # a step after the schedule
        assert verdict(matched([(T + 5, 1.0)] + right))[0] == 0         # continued from a save: the last line stands
        assert run_tool("check", "--schedule", os.path.join(d, "missing.txt"), "--log", log)[0] == 1
        assert run_tool("check", "--schedule", sched_path, "--log", os.path.join(d, "missing.log"))[0] == 1


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"all {n} tests passed")
