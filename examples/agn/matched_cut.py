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
"""The schedule of the matched cut (Algorithm 4 of the paper; examples/agn/README.md, "The matched cut").

The matched cut is the base algorithm whose learning rate at update t > tau is multiplied by sqrt(b_t). b_t = S^AGN / S^base
is the ratio that the AGN run continuing the same base stage logged at update t (continual/ag_noise_var_ratio, and its square
root continual/ag_lr_mult_step). examples/agn/run_agn.sh STAGE=matched runs both commands.

    python3 examples/agn/matched_cut.py build --agn-log <AGN run>/train.log --first <tau + 1> --last <STEPS> --out <file>
        writes "<step> <factor>" per line for every step from first to last, factor = sqrt(b_t). The trainer reads the file
        (GRPO_MATCHED_CUT_SCHEDULE). Stops unless every step is in the log with AGN on, a ratio > 0 and a square root equal to
        the logged continual/ag_lr_mult_step, and AGN was not on at step first - 1. If <file> exists it must hold the same
        schedule (a run started again builds it again). A different file is an error and is left as it is. --dry-run prints
        the summary and writes nothing.
    python3 examples/agn/matched_cut.py check --schedule <file> --log <matched cut run>/train.log
        compares the factor the matched cut applied at each step (continual/trigger_lr_mult) with the schedule. Steps before
        the schedule's first step (the base stage) are not compared. Exit 1 unless every step of the schedule is logged with
        its factor and no later step is logged.

A step that is in a log twice (a run continued from its last save) counts with its last line. Standard library only.
"""

import argparse
import math
import os
import re
import sys

STEP = re.compile(r"(?:^| )step:(\d+) ")
NUM = r":(?:np\.float(?:64|32)\()?(-?(?:[0-9.]+(?:[eE][+-]?[0-9]+)?|nan|inf))"
RATIO, ROOT, ON, APPLIED = "ag_noise_var_ratio", "ag_lr_mult_step", "ag_on", "trigger_lr_mult"
PATTERNS = {k: re.compile(r"(?:^| )" + re.escape("continual/" + k) + NUM) for k in (RATIO, ROOT, ON, APPLIED)}
TOL_ROOT = 1e-6        # sqrt(logged ratio) against the logged root
TOL_APPLIED = 1e-9     # the factor the matched cut logged against the schedule


def read_log(path, keys):
    """{step: {key: value or None}} of a train.log for the metrics `keys`. The last line of a repeated step stands."""
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = STEP.search(line)
            if not m:
                continue
            vals = {}
            for k in keys:
                v = PATTERNS[k].search(line)
                vals[k] = float(v.group(1)) if v else None
            if any(v is not None for v in vals.values()):
                out[int(m.group(1))] = vals
    return out


def schedule_of(agn_log, first, last):
    """[(step, factor)] for first..last from the AGN run's log, and the list of problems (empty when the schedule is usable)."""
    log = read_log(agn_log, (RATIO, ROOT, ON))
    rows, bad = [], []
    if log.get(first - 1, {}).get(ON) == 1.0:
        bad.append(f"step {first - 1}: AGN was on, so the AGN run switched before step {first}")
    for step in range(first, last + 1):
        vals = log.get(step, {})
        ratio, root, on = vals.get(RATIO), vals.get(ROOT), vals.get(ON)
        if ratio is None:
            bad.append(f"step {step}: no continual/{RATIO} in the log")
            continue
        if not (math.isfinite(ratio) and ratio > 0.0):
            bad.append(f"step {step}: the ratio {ratio} is not a finite number > 0")
            continue
        if on is not None and on != 1.0:
            bad.append(f"step {step}: continual/{ON} is {on}, AGN was not on")
        factor = math.sqrt(ratio)
        if root is not None and abs(factor - root) > TOL_ROOT:
            bad.append(f"step {step}: sqrt(ratio) {factor!r} differs from the logged continual/{ROOT} {root!r}")
        rows.append((step, factor))
    return rows, bad


def text_of(rows, agn_log, first, last):
    name = os.path.basename(os.path.dirname(os.path.abspath(agn_log)))
    head = (f"# the matched cut's learning-rate factor per step: sqrt(continual/{RATIO}) of the AGN run {name}\n"
            f"# steps {first}-{last}; written by examples/agn/matched_cut.py\n")
    return head + "".join(f"{step} {factor!r}\n" for step, factor in rows)


def summary(rows):
    r = [f * f for _, f in rows]
    k = min(40, len(rows))
    return (f"{len(rows)} steps ({rows[0][0]}-{rows[-1][0]}); b_t mean {sum(r) / len(r):.3f}, first {k} steps "
            f"{sum(r[:k]) / k:.3f}, last {k} steps {sum(r[-k:]) / k:.3f}; factor {min(f for _, f in rows):.3f} to "
            f"{max(f for _, f in rows):.3f}")


def _schedule_line(path, n, line):
    parts = line.split()
    if len(parts) == 2:
        try:
            return int(parts[0]), float(parts[1])
        except ValueError:
            pass
    raise ValueError(f"{path}, line {n}: expected '<step> <factor>', got {line!r}")


def read_schedule(path):
    """{step: factor} of a schedule file, by the rules of the trainer's reader (verl/trainer/ppo/agn.py, read_lr_schedule)."""
    sched = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            step, factor = _schedule_line(path, n, line)
            if step in sched:
                raise ValueError(f"{path}, line {n}: step {step} is listed twice")
            if not (math.isfinite(factor) and factor > 0.0):
                raise ValueError(f"{path}, line {n}: factor {line.split()[1]} is not a finite number > 0")
            sched[step] = factor
    if not sched:
        raise ValueError(f"{path}: no '<step> <factor>' line")
    return sched


def cmd_build(a):
    if a.first > a.last:
        print(f"ERROR: --first {a.first} is after --last {a.last}")
        return 1
    if not os.path.isfile(a.agn_log):
        print(f"ERROR: no AGN log at {a.agn_log}")
        return 1
    rows, bad = schedule_of(a.agn_log, a.first, a.last)
    if bad:
        print(f"ERROR: no schedule from {a.agn_log}: {len(bad)} problem(s), the first: {bad[0]}")
        return 1
    text = text_of(rows, a.agn_log, a.first, a.last)
    if a.dry_run:
        print(f"schedule (not written): {summary(rows)}")
        return 0
    if not a.out:
        print("ERROR: build needs --out <file> or --dry-run")
        return 1
    if os.path.exists(a.out):
        try:
            same = read_schedule(a.out) == dict(rows)
        except (OSError, ValueError):
            same = False
        if not same:
            print(f"ERROR: {a.out} exists and holds another schedule than {a.agn_log} gives now; it is left as it is")
            return 1
        print(f"schedule unchanged at {a.out}: {summary(rows)}")
        return 0
    tmp = f"{a.out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, a.out)
    print(f"schedule written to {a.out}: {summary(rows)}")
    return 0


def cmd_check(a):
    try:
        sched = read_schedule(a.schedule)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1
    if not os.path.isfile(a.log):
        print(f"ERROR: no log at {a.log}")
        return 1
    first, last = min(sched), max(sched)
    log = {s: v[APPLIED] for s, v in read_log(a.log, (APPLIED,)).items() if s >= first}
    missing = [s for s in sorted(sched) if s not in log]
    extra = [s for s in sorted(log) if s not in sched]
    diffs = {s: abs(log[s] - sched[s]) for s in sorted(log) if s in sched}
    wrong = [s for s, d in diffs.items() if not d <= TOL_APPLIED]
    worst = max(diffs.values(), default=0.0)
    ok = not missing and not extra and not wrong
    print(f"{'OK' if ok else 'MISMATCH'}: {len(diffs) - len(wrong)} of the schedule's {len(sched)} steps ({first}-{last}) are "
          f"logged with its factor (largest difference {worst:.1e})"
          + (f"; steps not logged: {missing[:5]}{' ...' if len(missing) > 5 else ''}" if missing else "")
          + (f"; steps with another factor: {wrong[:5]}" if wrong else "")
          + (f"; steps after the schedule: {extra[:5]}" if extra else ""))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the schedule from the AGN run's log")
    b.add_argument("--agn-log", required=True)
    b.add_argument("--first", type=int, required=True, help="the step after the AGN run's switch step tau")
    b.add_argument("--last", type=int, required=True)
    b.add_argument("--out", default=None)
    b.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("check", help="compare the factors the matched cut logged with the schedule")
    c.add_argument("--schedule", required=True)
    c.add_argument("--log", required=True)
    a = ap.parse_args(argv)
    return cmd_build(a) if a.cmd == "build" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
