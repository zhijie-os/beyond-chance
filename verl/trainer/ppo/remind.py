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
"""ReMind, the replay baseline of Qin, Yang, Si, Gu, Fu and Lin, "Learning to Solve, Forgetting to Retain: Correct-Set Turnover
in RLVR" (arXiv 2606.03087, section 3.3), as a baseline for the AGN paper. The pure logic: the options, the rows a prompt's
mastery is judged on, and the review queue. The trainer's glue is in verl/trainer/ppo/v1/trainer_base.py (_remind and the
methods after it); the launcher's STAGE=remind turns it on (examples/agn/run_agn.sh).

The rule. A prompt is mastered at a step when all K of its answers there are right (K = 8, the base algorithm's group). A fresh
prompt observed mastered and not already queued is appended to the queue with probability p_add (one draw per prompt,
deterministic in (seed, step)). Every f steps the queue's head, min(floor(r x batch), |queue|) prompts, replaces the last rows
of the step's fetched batch; those prompts are rolled out and trained like any other. After the step, a reviewed prompt still
mastered leaves the queue, a regressed one goes to its tail. Their defaults: r = 0.10, f = 5, p_add = 0.25.

Two choices the paper leaves open, stated: the replaced fresh prompts are the last rows of the fetched batch (they return with
the sampler's next pass), and a prompt observed mastered again on a later pass draws again. The state (queue, counters, the
planned reviews) is written to a file each step, and a resumed run continues from it.

The code is the research repository's (verl/trainer/ppo/prompt_weights.py, 2026-11-02, its ReMind part), moved here unchanged.
"""
import numpy as np


def _groups_in_order(uids, ok):
    """uid -> row indices (in batch order) of the ok rows."""
    rows = {}
    for i, (u, o) in enumerate(zip(uids, ok)):
        if o:
            rows.setdefault(u, []).append(i)
    return rows


REMIND_DEFAULTS = {"r": 0.10, "f": 5, "p_add": 0.25, "seed": 0}


def parse_remind(spec):
    """'r=0.10,f=5,p_add=0.25[,seed=0]' or '' / '1' -> dict over REMIND_DEFAULTS; unknown keys refused."""
    out = dict(REMIND_DEFAULTS)
    spec = (spec or "").strip()
    if spec in ("", "1", "default"):
        return out
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        k, sep, v = part.partition("=")
        if not sep or k not in out:
            raise ValueError(f"ReMind option must be one of {sorted(out)} as k=v, got {part!r}")
        out[k] = float(v)
    out["f"], out["seed"] = int(out["f"]), int(out["seed"])
    if not (0 < out["r"] <= 1 and out["f"] >= 1 and 0 <= out["p_add"] <= 1):
        raise ValueError(f"bad ReMind options {out}")
    return out


def mastery_rows(uids, correct, ok, ref_g, seed):
    """uid -> bool array of the rows mastery is judged on: the ok rows of the group when there are at most ref_g of them, else the
    first ref_g of the seeded per-group permutation adaptive_g_plan uses (so an emulation batch is judged on the warm rule's rows,
    never on the batch's own length-sorted order)."""
    import zlib
    out = {}
    for u, rows in _groups_in_order(uids, ok).items():
        if len(rows) > ref_g:
            rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(str(u).encode())])
            rows = [rows[i] for i in rng.permutation(len(rows))][:ref_g]
        out[u] = np.asarray([bool(correct[i]) for i in rows], dtype=bool)
    return out


class ReviewQueue:
    """ReMind's queue. plan(step, batch) -> the prompt ids to review at this step (peeked, in FIFO order; [] on a non-review step or
    with an empty queue); update(step, fresh, review, mastered) -> info, where fresh / review map uid -> prompt id for the step's
    fresh and reviewed prompts and mastered maps uid -> bool. Ids are whatever identifies a training prompt across steps (here the
    dataset position). Deterministic given (seed, step)."""

    def __init__(self, opts):
        self.o = dict(opts)
        self.queue = []            # prompt ids, head first
        self.in_review = {}        # step -> ids planned for review at that step (popped in update)
        self.last_step = None
        self.n = {"reviews": 0, "retained": 0, "regressed": 0, "enqueued": 0, "mastered_fresh": 0, "fresh": 0}
        self.last_info = {}

    def __len__(self):
        return len(self.queue)

    def n_reviews(self, batch):
        return int(self.o["r"] * int(batch))

    def plan(self, step, batch):
        step = int(step)
        if step in self.in_review:
            return list(self.in_review[step])
        if step % self.o["f"] != 0 or not self.queue:
            return []
        ids = list(self.queue[: min(self.n_reviews(batch), len(self.queue))])
        self.in_review[step] = ids
        return list(ids)

    def update(self, step, fresh, review, mastered):
        step = int(step)
        if self.last_step is not None and step <= self.last_step:
            return dict(self.last_info)
        self.last_step = step
        planned = self.in_review.pop(step, [])
        queued = set(self.queue)
        # 1. the reviews: retained -> out of the queue; regressed -> the tail
        seen, retained, regressed = set(), 0, 0
        for uid, pid in review.items():
            if pid in seen:
                continue
            seen.add(pid)
            if pid in queued:
                self.queue.remove(pid)
                queued.discard(pid)
            if mastered.get(uid, False):
                retained += 1
            else:
                regressed += 1
                self.queue.append(pid)
                queued.add(pid)
        # a planned review whose rows never came back (a chunk lost to a crash) simply stays where it was in the queue
        del planned
        # 2. the fresh stream: newly mastered and not queued -> enqueue with p_add (one draw per prompt, deterministic in step)
        rng = np.random.default_rng([int(self.o["seed"]) & 0xFFFFFFFF, step & 0xFFFFFFFF])
        enq, mastered_fresh = 0, 0
        for uid, pid in sorted(fresh.items(), key=lambda kv: (kv[1], str(kv[0]))):   # by prompt id: stable across a resume's new uids
            if not mastered.get(uid, False):
                continue
            mastered_fresh += 1
            if pid in queued or pid in seen:
                continue
            if rng.random() < self.o["p_add"]:
                self.queue.append(pid)
                queued.add(pid)
                enq += 1
        self.n["reviews"] += len(review); self.n["retained"] += retained; self.n["regressed"] += regressed
        self.n["enqueued"] += enq; self.n["mastered_fresh"] += mastered_fresh; self.n["fresh"] += len(fresh)
        self.last_info = {"reviews": len(review), "retained": retained, "regressed": regressed, "enqueued": enq,
                          "mastered_fresh": mastered_fresh, "fresh": len(fresh), "queue": len(self.queue)}
        return dict(self.last_info)

    def to_text(self):
        import json
        return json.dumps({"opts": self.o, "queue": list(self.queue), "in_review": {str(k): v for k, v in self.in_review.items()},
                           "last_step": self.last_step, "n": self.n})

    @classmethod
    def from_text(cls, text, opts=None):
        import json
        d = json.loads(text)
        q = cls(opts if opts is not None else d["opts"])
        q.queue = list(d["queue"])
        q.in_review = {int(k): list(v) for k, v in d.get("in_review", {}).items()}
        q.last_step = d["last_step"]
        q.n.update(d.get("n", {}))
        return q
