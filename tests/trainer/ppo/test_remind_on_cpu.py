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
"""Tests of ReMind, the replay baseline (numpy only, under a minute).
    pytest tests/trainer/ppo/test_remind_on_cpu.py      or      python tests/trainer/ppo/test_remind_on_cpu.py
1. The queue's logic (verl/trainer/ppo/remind.py): the options, the enqueue with p_add, the cadence, the count and the FIFO
   order of the reviews, retained and regressed prompts, a prompt both reviewed and fresh, a repeated step and a resume, and
   the rows mastery is judged on. These seven are the research repository's tests of the same code (continual/e1/test_remind.py,
   md5 ab9e199c261f23fedaa50300b2608270), unchanged but for the module they load.
2. The trainer's methods (verl/trainer/ppo/v1/trainer_base.py, taken from its text and run with stand-ins for torch, the
   dataloader and verl's collate): the review rows spliced into the last rows of the fetched batch at every 5th step, the
   prompts' identities, the queue's update against the queue run by hand on the same steps, the state file, a resume, the
   metrics, the refusals of _remind_check, and nothing without GRPO_REMIND. The call sites are in their places.
3. The launcher (examples/agn/run_agn.sh) with a stand-in interpreter: STAGE=remind's variables, settings and refusals.
"""
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import types
import uuid
import zlib

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_spec = importlib.util.spec_from_file_location("remind", os.path.join(_REPO, "verl", "trainer", "ppo", "remind.py"))
_rm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rm)                     # from its file: no torch or ray needed
ReviewQueue, parse_remind, mastery_rows, REMIND_DEFAULTS = _rm.ReviewQueue, _rm.parse_remind, _rm.mastery_rows, _rm.REMIND_DEFAULTS
_LAUNCHER = os.path.join(_REPO, "examples", "agn", "run_agn.sh")
_TRAINER = os.path.join(_REPO, "verl", "trainer", "ppo", "v1", "trainer_base.py")


# ---- 1. the queue's logic (the research repository's seven tests) --------------------------------------------------------------

BATCH = 64


def _fresh(step, n=BATCH, offset=0):
    """uid -> prompt id for a batch of n fresh prompts (ids offset.., uids unique per step)."""
    return {f"s{step}u{i}": offset + i for i in range(n)}


def test_parse_remind_defaults_and_overrides():
    assert parse_remind("") == REMIND_DEFAULTS == {"r": 0.10, "f": 5, "p_add": 0.25, "seed": 0}
    assert parse_remind("1") == REMIND_DEFAULTS
    o = parse_remind("r=0.2, f=1, p_add=0.5, seed=3")
    assert o == {"r": 0.2, "f": 1, "p_add": 0.5, "seed": 3} and isinstance(o["f"], int) and isinstance(o["seed"], int)
    for bad in ("k=8", "r=0", "f=0", "p_add=2"):
        try:
            parse_remind(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_no_review_before_anything_is_mastered_and_enqueue_follows_p_add():
    q = ReviewQueue(parse_remind("p_add=1"))
    assert q.plan(5, BATCH) == [] and len(q) == 0
    fresh = _fresh(1)
    mastered = {u: (p % 2 == 0) for u, p in fresh.items()}           # 32 of 64 mastered
    info = q.update(1, fresh, {}, mastered)
    assert info["mastered_fresh"] == 32 and info["enqueued"] == 32 and info["queue"] == 32 and info["reviews"] == 0
    assert q.queue == [p for p in range(BATCH) if p % 2 == 0]        # FIFO, in uid order
    q0 = ReviewQueue(parse_remind("p_add=0"))
    assert q0.update(1, fresh, {}, mastered)["enqueued"] == 0 and len(q0) == 0
    # p_add = 0.25 over many prompts: about a quarter, deterministic in (seed, step), never a duplicate
    q1 = ReviewQueue(parse_remind(""))
    big = _fresh(1, n=4000)
    info = q1.update(1, big, {}, {u: True for u in big})
    assert 900 <= info["enqueued"] <= 1100, info
    assert len(set(q1.queue)) == len(q1.queue)
    q2 = ReviewQueue(parse_remind(""))
    q2.update(1, big, {}, {u: True for u in big})
    assert q2.queue == q1.queue
    n1 = len(q1.queue)
    info2 = q1.update(2, big, {}, {u: True for u in big})                    # seen mastered again: the unqueued ones get a new draw,
    assert 0 < info2["enqueued"] < 4000 - n1 and len(set(q1.queue)) == len(q1.queue)   # the queued ones are never added twice


def test_review_cadence_count_and_fifo_order():
    q = ReviewQueue(parse_remind("p_add=1"))
    q.update(1, _fresh(1, n=20), {}, {u: True for u in _fresh(1, n=20)})    # queue = 0..19
    assert q.n_reviews(BATCH) == 6
    for step in (2, 3, 4):
        assert q.plan(step, BATCH) == []                                      # not a review step
    ids = q.plan(5, BATCH)
    assert ids == [0, 1, 2, 3, 4, 5]
    assert q.plan(5, BATCH) == ids                                            # peeked, not popped: the same plan within the step
    assert len(q) == 20
    # a smaller queue gives min(floor(r x batch), |queue|)
    q3 = ReviewQueue(parse_remind("p_add=1"))
    q3.update(1, _fresh(1, n=4), {}, {u: True for u in _fresh(1, n=4)})
    assert q3.plan(5, BATCH) == [0, 1, 2, 3]
    assert ReviewQueue(parse_remind("r=0.02")).n_reviews(BATCH) == 1 and ReviewQueue(parse_remind("r=0.20")).n_reviews(BATCH) == 12


def test_retained_leave_and_regressed_go_to_the_tail():
    q = ReviewQueue(parse_remind("p_add=1"))
    q.update(1, _fresh(1, n=20), {}, {u: True for u in _fresh(1, n=20)})    # queue = 0..19
    ids = q.plan(5, BATCH)                                                    # 0..5 under review
    review = {f"r{p}": p for p in ids}
    fresh = _fresh(5, n=BATCH - len(ids), offset=100)                        # fresh prompts, none mastered
    mastered = {**{f"r{p}": (p in (0, 2, 4)) for p in ids}, **{u: False for u in fresh}}
    info = q.update(5, fresh, review, mastered)
    assert info == {"reviews": 6, "retained": 3, "regressed": 3, "enqueued": 0, "mastered_fresh": 0, "fresh": 58, "queue": 17}
    assert q.queue == list(range(6, 20)) + [1, 3, 5]                           # retained out, regressed at the tail in review order
    assert q.in_review == {}
    assert q.n == {"reviews": 6, "retained": 3, "regressed": 3, "enqueued": 20, "mastered_fresh": 20, "fresh": 78}
    # the next review step takes the new head
    assert q.plan(10, BATCH) == [6, 7, 8, 9, 10, 11]


def test_a_reviewed_prompt_is_not_also_enqueued_as_fresh_in_the_same_step():
    q = ReviewQueue(parse_remind("p_add=1"))
    q.update(1, _fresh(1, n=8), {}, {u: True for u in _fresh(1, n=8)})       # queue 0..7
    ids = q.plan(5, BATCH)                                                    # 0..5
    review = {f"r{p}": p for p in ids}
    fresh = {"dup": 3, **_fresh(5, n=10, offset=50)}                          # prompt 3 also drawn fresh this step, mastered
    mastered = {**{u: True for u in review}, **{u: True for u in fresh}}
    info = q.update(5, fresh, review, mastered)
    assert 3 not in q.queue and info["retained"] == 6                        # retained in review: out, and not re-added as fresh
    assert q.queue == [6, 7] + list(range(50, 60))


def test_update_ignores_a_repeated_step_and_resume_replans_the_same_reviews():
    q = ReviewQueue(parse_remind("p_add=1"))
    q.update(1, _fresh(1, n=20), {}, {u: True for u in _fresh(1, n=20)})
    ids = q.plan(5, BATCH)
    text = q.to_text()                                                        # the state file written before the step's rewards
    q.update(5, {}, {f"r{p}": p for p in ids}, {f"r{p}": False for p in ids})
    assert q.queue == list(range(6, 20)) + ids
    again = q.update(5, {}, {}, {})                                           # the same step again: no change, last info returned
    assert again["regressed"] == 6 and q.queue == list(range(6, 20)) + ids
    # a crash between the plan and the update: the restored queue still holds the reviews and plans the same ones
    q2 = ReviewQueue.from_text(text)
    assert len(q2) == 20 and q2.plan(5, BATCH) == ids and q2.o == q.o
    # the trainer's resume rule (reviews planned at or after the resumed step are dropped from in_review) keeps the plan identical
    q2.in_review = {s: v for s, v in q2.in_review.items() if s < 5}
    assert q2.plan(5, BATCH) == ids
    q3 = ReviewQueue.from_text(q.to_text())
    assert q3.queue == q.queue and q3.n == q.n and q3.last_step == 5


def test_mastery_rows_uses_all_rows_up_to_k_and_the_warm_rules_seeded_rows_beyond():
    rng = np.random.default_rng(0)
    uids = np.array([f"p{i}" for i in range(3) for _ in range(8)] + ["big"] * 32 + ["pad"], dtype=object)
    ok = np.array([True] * (24 + 32) + [False])
    correct = rng.random(len(uids)) < 0.5
    correct[:8] = True                                                        # p0 mastered
    rows = mastery_rows(uids, correct, ok, 8, seed=17)
    assert set(rows) == {"p0", "p1", "p2", "big"}                             # the padding row is not a group
    assert rows["p0"].all() and len(rows["p0"]) == 8 and len(rows["big"]) == 8
    # the 8 of 32 are the first 8 of adaptive_g_plan's permutation for (seed, uid): the warm rule's rows, not the first 8 in order
    big_rows = [i for i, u in enumerate(uids) if u == "big"]
    perm = np.random.default_rng([17 & 0xFFFFFFFF, zlib.crc32(b"big")]).permutation(32)
    expect = [bool(correct[big_rows[i]]) for i in perm[:8]]
    assert list(rows["big"]) == expect
    # another seed draws another 8 (exchangeable), and a group of exactly K uses every row
    assert len(mastery_rows(uids, correct, ok, 8, seed=18)["big"]) == 8
    assert list(mastery_rows(uids, correct, ok, 8, seed=18)["p1"]) == [bool(c) for c in correct[8:16]]


# ---- 2. the trainer's methods ------------------------------------------------------------------------------------------------

class _T:
    """A stand-in for a torch tensor over numpy: the operations the trainer's ReMind methods use."""

    def __init__(self, a):
        self.a = np.asarray(a)

    dtype = property(lambda self: self.a.dtype)

    def __getitem__(self, k):
        return _T(self.a[k])

    def __len__(self):
        return len(self.a)

    def sum(self, dim=None):
        return _T(self.a.sum(axis=dim))

    def float(self):
        return _T(self.a.astype(np.float32))

    def __gt__(self, o):
        return _T(self.a > o)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def to(self, dtype):
        return _T(self.a.astype(dtype))


_torch = types.SimpleNamespace(Tensor=_T, cat=lambda xs, dim=0: _T(np.concatenate([x.a for x in xs], axis=dim)),
                               utils=types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object)))


def _collate(rows):
    """verl's collate_fn as the splice sees it: tensors stacked, everything else an object array."""
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = _T(np.stack([v.a for v in vals])) if isinstance(vals[0], _T) else np.array(vals, dtype=object)
    return out


class _Data:
    """The training set: a row has its question, a tensor field and verl's index."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"raw_prompt": f"question {i}", "input_ids": _T([i, i + 1]), "index": int(i)}


class _Loader:
    """The dataloader: 64 rows per fetch, drop_last, a new order each pass (the trainer re-iterates at StopIteration)."""

    def __init__(self, ds, bsz=64, seed=0):
        self.ds, self.bsz, self.rng = ds, bsz, np.random.default_rng(seed)

    def __iter__(self):
        order = self.rng.permutation(len(self.ds))
        for b in range(len(self.ds) // self.bsz):
            yield _collate([self.ds[int(i)] for i in order[b * self.bsz:(b + 1) * self.bsz]])


class _Cfg(types.SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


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


_METHODS = ("_fetch_one_gen_batch", "_remind", "_remind_check", "_remind_splice", "_remind_record", "_remind_update")


def _trainer_parts():
    """The trainer's ReMind methods and its _PositionedDataset, taken from its text, run against the stand-ins."""
    src = open(_TRAINER).read()
    tree = ast.parse(src)
    funcs, pos = {}, None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _METHODS:
            funcs[node.name] = ast.get_source_segment(src, node)
        if isinstance(node, ast.ClassDef) and node.name == "_PositionedDataset":
            pos = ast.get_source_segment(src, node)
    assert set(funcs) == set(_METHODS) and pos, sorted(funcs)
    ns = {"os": os, "np": np, "torch": _torch, "uuid": uuid, "collate_fn": _collate,
          "tu": types.SimpleNamespace(get_tensordict=lambda d: d), "TensorDict": dict,
          "ReviewQueue": ReviewQueue, "parse_remind": parse_remind, "mastery_rows": mastery_rows}
    exec(pos, ns)
    body = {}
    for name, seg in funcs.items():
        code = re.sub(r"(?m)^(\s*)from verl\.trainer\.ppo\.remind import .*$", r"\1pass", textwrap.dedent(seg))
        exec(code, ns)
        body[name] = ns[name]
    return type("Trainer", (), body), ns["_PositionedDataset"]


def _trainer(cls, pos_cls, step, n_train=640, wrap=True, **over):
    t = cls()
    t.config = _Cfg(data=_Cfg(train_batch_size=64, gen_batch_size=None),
                    actor_rollout_ref=_Cfg(rollout=_Cfg(n=8)), algorithm=_Cfg(filter_groups=None))
    for path, val in over.items():
        obj = t.config
        *head, last = path.split(".")
        for h in head:
            obj = getattr(obj, h)
        setattr(obj, last, val)
    t.global_steps, t.trainer_mode, t.parameter_sync_step = step, "sync", 1
    t.train_dataset = pos_cls(_Data(n_train)) if wrap else _Data(n_train)
    t.train_dataloader, t.train_dataloader_it = _Loader(t.train_dataset), None
    return t


def _scores(batch_rows, p_of, rng, G=8, L=5):
    """The step's generated data: G answers per prompt, a 0/1 reward on the last token, two padding rows at the end."""
    uids, prompts = [], []
    for u, q in zip(batch_rows["uid"], batch_rows["raw_prompt"]):
        uids += [u] * G
        prompts += [int(q.split()[1])] * G
    right = np.array([rng.random() < p_of(p) for p in prompts], dtype=np.float32)
    sc = np.zeros((len(uids) + 2, L), dtype=np.float32)
    sc[: len(uids), -1] = right
    data = types.SimpleNamespace(non_tensor_batch={"uid": np.array(uids + ["pad", "pad"], dtype=object)},
                                 batch={"token_level_scores": _T(sc)})
    tags = [{"is_padding": False}] * len(uids) + [{"is_padding": True}] * 2
    return data, types.SimpleNamespace(tags=tags), right, uids, prompts


def test_trainer_methods():
    cls, pos_cls = _trainer_parts()
    rng = np.random.default_rng(1)
    p_of = lambda p: 0.97 if p % 3 == 0 else 0.4                     # a third of the prompts are nearly always mastered
    tmp = tempfile.mkdtemp()
    try:
        state = os.path.join(tmp, "ckpt", "remind.json")
        with _Env(GRPO_REMIND="r=0.10,f=5,p_add=0.25,seed=3", GRPO_REMIND_FILE=state, GRPO_REMIND_K="8"):
            t = _trainer(cls, pos_cls, 1)
            ref = ReviewQueue(parse_remind("r=0.10,f=5,p_add=0.25,seed=3"))   # the same queue, run by hand from the same steps
            saved, review_steps = None, []
            for step in range(1, 21):
                t.global_steps = step
                planned = ref.plan(step, 64)
                b = t._fetch_one_gen_batch()
                assert "ds_pos" not in b and len(b["uid"]) == 64 and len(set(b["uid"])) == 64
                pos = [int(q.split()[1]) for q in b["raw_prompt"]]
                if planned:
                    review_steps.append(step)
                    assert step % 5 == 0 and pos[64 - len(planned):] == planned, (step, planned, pos[-6:])
                    assert list(b["input_ids"].a[64 - len(planned):, 0]) == planned     # every field of a review row is its prompt's
                else:
                    assert step % 5 != 0 or len(ref) == 0
                data, batch, right, uids, prompts = _scores(b, p_of, rng)
                metrics = {}
                t._remind_update(data, batch, metrics)
                # the queue by hand: the same fresh / review / mastered maps
                by_uid = {}
                for u, p, r in zip(uids, prompts, right):
                    by_uid.setdefault(u, (p, []))[1].append(r)
                mastered = {u: bool(all(rs)) for u, (p, rs) in by_uid.items()}
                n_rev = len(planned)
                fresh = {u: p for u, (p, _) in list(by_uid.items())[: 64 - n_rev]}
                review = {u: p for u, (p, _) in list(by_uid.items())[64 - n_rev:]}
                info = ref.update(step, fresh, review, mastered)
                assert t._remind_q.queue == ref.queue and t._remind_q.n == ref.n, step
                assert metrics == {"continual/remind_queue": info["queue"], "continual/remind_reviews": info["reviews"],
                                   "continual/remind_retained": info["retained"], "continual/remind_regressed": info["regressed"],
                                   "continual/remind_enqueued": info["enqueued"],
                                   "continual/remind_mastered_fresh": info["mastered_fresh"],
                                   "continual/remind_dropped_fresh": n_rev}, (step, metrics)
                on_file = json.load(open(state))
                assert on_file["queue"] == ref.queue and on_file["last_step"] == step
                if step == 12:
                    saved = open(state).read()
            assert review_steps == [5, 10, 15, 20] and ref.n["reviews"] == 24 and ref.n["regressed"] > 0     # 6 every 5 steps
            # a resume at step 13 from the file of step 12: the same queue, and the same plan at step 15
            open(state, "w").write(saved)
            t2 = _trainer(cls, pos_cls, 13)
            q2 = t2._remind()
            ref2 = ReviewQueue.from_text(saved)
            assert q2.queue == ref2.queue and q2.last_step == 12 and q2.plan(15, 64) == ref2.plan(15, 64)
        # the refusals: every setting named
        bad = [({"GRPO_ADAPTIVE_G": "screen=4"}, {}, "no AGN or VIP variable"),
               ({"GRPO_VIP": "budget=512"}, {}, "no AGN or VIP variable"),
               ({}, {"data.gen_batch_size": 1}, "one dataloader fetch per update"),
               ({}, {"algorithm.filter_groups": _Cfg(enable=True)}, "no filter of groups"),
               ({}, {"actor_rollout_ref.rollout.n": 4}, "at least K = 8 answers")]
        for env, over, msg in bad:
            with _Env(GRPO_REMIND="1", **env):
                t = _trainer(cls, pos_cls, 1, **over)
                try:
                    t._remind()
                except ValueError as e:
                    assert msg in str(e), (msg, str(e))
                else:
                    raise AssertionError(f"accepted {env} {over}")
        with _Env(GRPO_REMIND="1"):
            t = _trainer(cls, pos_cls, 1)
            t.trainer_mode = "async"
            try:
                t._remind()
            except ValueError as e:
                assert "the sync trainer" in str(e)
            else:
                raise AssertionError("accepted the async trainer")
            t = _trainer(cls, pos_cls, 1, wrap=False)                    # an unwrapped dataset: the splice stops at once
            t.global_steps = 1
            try:
                t._fetch_one_gen_batch()
            except RuntimeError as e:
                assert "no ds_pos field" in str(e)
            else:
                raise AssertionError("accepted a batch without ds_pos")
        # without GRPO_REMIND nothing changes: the batch as fetched, with its uids
        with _Env():
            t = _trainer(cls, pos_cls, 5, wrap=False)
            b = t._fetch_one_gen_batch()
            assert t._remind() is None and len(b["uid"]) == 64 and "ds_pos" not in b and not hasattr(t, "_remind_q")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_trainer_call_sites():
    src = open(_TRAINER).read()
    tree = ast.parse(src)
    seg = {n.name: ast.get_source_segment(src, n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    f = seg["_fetch_one_gen_batch"]
    assert f.index("self._remind_splice(batch_dict)") < f.index('batch_dict["uid"] =') < f.index("self._remind_record(batch_dict, n_review)")
    c = seg["_compute_advantage"]
    assert c.index('data.non_tensor_batch["uid"] =') < c.index("self._remind_update(data, batch, metrics)") < c.index("self._agn(data, batch, metrics)")
    d = seg["_init_dataloader"]
    assert d.index("self.train_dataset = create_rl_dataset(") < d.index("self.train_dataset = _PositionedDataset(self.train_dataset)") \
        < d.index("self.val_dataset = create_rl_dataset(") < d.index("StatefulDataLoader(")


# ---- 3. the launcher ---------------------------------------------------------------------------------------------------------

def _launcher_setup(tmp):
    model = os.path.join(tmp, "Qwen3-0.6B-Base")
    os.makedirs(model)
    open(os.path.join(model, "config.json"), "w").write("{}")
    for f in ("train.parquet", "val.parquet"):
        open(os.path.join(tmp, f), "w").write("x")
    stub = os.path.join(tmp, "stub.sh")      # prints its arguments and the variables, trains nothing
    open(stub, "w").write('#!/bin/bash\necho "STUB ARGS $*"\nenv | grep -E "^GRPO_" | sort | sed "s/^/STUB ENV /"\n')
    os.chmod(stub, 0o755)

    def run(out, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith(("GRPO_", "TRIGGER_", "EXTRA_OVERRIDES", "SAMPLER", "REMIND_"))}
        e = {**base, "MODEL": model, "TRAIN": os.path.join(tmp, "train.parquet"), "VAL": os.path.join(tmp, "val.parquet"),
             "OUT": os.path.join(tmp, out), "ALGO": "drgrpo", "STAGE": "remind", "PYTHON": stub, **env}
        e = {k: v for k, v in e.items() if v is not None}
        return subprocess.run(["bash", _LAUNCHER], env=e, capture_output=True, text=True).stdout
    return run


def _env_of(o):
    return dict(line[len("STUB ENV "):].split("=", 1) for line in o.splitlines() if line.startswith("STUB ENV "))


def _args_of(o):
    return o.split("STUB ARGS ")[1].split("\n")[0].split()


def test_the_launchers_remind_stage():
    tmp = tempfile.mkdtemp()
    try:
        run = _launcher_setup(tmp)
        o = run("r")
        env = _env_of(o)
        out = os.path.realpath(os.path.join(tmp, "r"))
        assert env == {"GRPO_REMIND": "r=0.10,f=5,p_add=0.25,seed=0", "GRPO_REMIND_FILE": os.path.join(out, "ckpt", "remind.json"),
                       "GRPO_REMIND_K": "8"}, env
        assert parse_remind(env["GRPO_REMIND"]) == {"r": 0.10, "f": 5, "p_add": 0.25, "seed": 0}
        args = _args_of(o)
        assert "actor_rollout_ref.rollout.n=8" in args and not [a for a in args if "optim.optimizer" in a or "override_optimizer" in a]
        assert "data.train_batch_size=64" in args and "actor_rollout_ref.actor.optim.lr=3e-6" in args
        assert open(os.path.join(out, "stage")).read() == "drgrpo:remind\n"
        assert "8 answers per prompt, with ReMind's review queue (r=0.10,f=5,p_add=0.25)" in o
        o = run("r")                                                    # the same line again: continues
        assert "STUB ARGS" in o, o
        o = run("s", SEED="3", REMIND_SPEC="r=0.20,f=2,p_add=1")
        assert _env_of(o)["GRPO_REMIND"] == "r=0.20,f=2,p_add=1,seed=3", o
        for out_name, env_over, msg in [("a", {"ALGO": "ppo"}, "STAGE=remind runs on Dr. GRPO only"),
                                        ("b", {"REMIND_SPEC": "r=0.1,seed=4"}, "the queue's seed is SEED")]:
            o = run(out_name, **env_over)
            assert msg in o and "STUB" not in o, (out_name, o)
        d = os.path.join(tmp, "base_folder")
        os.makedirs(d)
        open(os.path.join(d, "stage"), "w").write("drgrpo:base\n")
        o = run("base_folder")
        assert "cannot continue as 'drgrpo:remind'" in o and "STUB" not in o, o
        o = run("plain0", STAGE="plain")                                # the other stages carry no ReMind variable
        assert "STUB ARGS" in o and not [k for k in _env_of(o) if k.startswith("GRPO_REMIND")], o
        o = run("base0", STAGE="base", REMIND_SPEC="r=0.2")
        assert "GRPO_AG_TRIGGER" in _env_of(o) and not [k for k in _env_of(o) if k.startswith("GRPO_REMIND")], o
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
