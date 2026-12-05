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
"""AdamW whose step is scaled, per update, by a factor the trainer writes to a file: AGN's second-moment correction
(verl/trainer/ppo/agn.py, part 3).

AdamW divides its step by the square root of its second-moment estimate v, and v follows the noise of the gradient. AGN lowers
that noise, so with v left alone its step would grow and keep the same step noise. The trainer keeps the beta_2-EMAs of the
sums of squared advantages of AGN's update and of the base algorithm's update on the same batch, and writes
"<step> <factor> <ema_agn> <ema_base> ema" to `lr_mult_file` at every update, factor = sqrt(ema_agn / ema_base). This
optimizer reads the first two fields at every step() and multiplies the learning rate of each parameter group by the factor
for that step only.

Selected through the optimizer config, with no change to the workers:
    actor_rollout_ref.actor.optim.optimizer_impl=verl.trainer.ppo.refnorm_adamw
    actor_rollout_ref.actor.optim.optimizer=LrMultAdamW
    actor_rollout_ref.actor.optim.override_optimizer_config={lr_mult_file:/path/to/lr_mult.txt}
The trainer writes the file when GRPO_AG_LR_MULT_FILE names the same path. A factor is used once: the file's step must be later
than the step whose factor was last applied (the first step() after construction takes whatever the file holds, so a run
resumed from a checkpoint at step 201 takes "201 ..." although this object's own count restarts at 0). A missing file, or a
file that still holds the step already applied, means factor 1; this is printed once and counted in `stale`. The scheduler's
learning rate is restored after each step, so warm-up and decay schedules are unchanged. The decoupled weight decay is scaled
with the step (lr x wd). Everything else is torch.optim.AdamW: the same state and the same FSDP and offload behaviour (the
counters here are not part of state_dict and need not be).

second_moment=True (AGN with the two-round sampler; line 22 of Algorithm 1, 23 of Algorithms 2 and 3): AdamW's step with
the second moment v_t E^base / E^AGN in place of v_t, f = sqrt(E^AGN / E^base) the file's factor. AdamW's update is
lr m / (sqrt(v) + eps) + lr wd theta, so the step takes the learning rate lr f and the epsilon eps f, and the weight decay
wd / f: lr f m / (sqrt(v) + f eps) = lr m / (sqrt(v / f^2) + eps), and the decay lr wd theta is the base algorithm's.
Without it (the default, and the matched cut) only the learning rate is multiplied.
"""

import torch


class LrMultAdamW(torch.optim.AdamW):
    def __init__(self, params, lr_mult_file=None, log_every=20, second_moment=False, **kwargs):
        super().__init__(params, **kwargs)
        self.lr_mult_file = str(lr_mult_file) if lr_mult_file else None
        self.log_every = int(log_every)
        self.second_moment = bool(second_moment)   # True: the factor rescales the second moment (see the module's docstring)
        self.calls = 0          # step() calls on this object (restarts at 0 on a resume; the file's step does not)
        self.consumed = None    # the trainer step whose factor was last applied
        self.last_mult = 1.0
        self.stale = 0          # steps at which no new factor was found (factor 1 used)
        self._warned = False

    def read_file(self):
        """(step, factor) as written by the trainer, or None when the file is missing or unreadable."""
        if not self.lr_mult_file:
            return None
        try:
            with open(self.lr_mult_file) as f:
                step, val = f.read().split()[:2]
            return int(step), float(val)
        except (OSError, ValueError):
            return None

    def read_mult(self):
        """(factor, ok): the factor for this update, consumed, or (1.0, False) when there is no new one."""
        if not self.lr_mult_file:
            return 1.0, True
        got = self.read_file()
        if got is None or (self.consumed is not None and got[0] <= self.consumed):
            return 1.0, False
        if self.consumed is None:
            what = " (second_moment: AdamW's step with v E^base / E^AGN)" if self.second_moment else ""
            print(f"[agn] LrMultAdamW: {self.lr_mult_file}: first factor at trainer step {got[0]}: {got[1]:.3f}{what}", flush=True)
        self.consumed = got[0]
        return got[1], True

    @torch.no_grad()
    def step(self, closure=None):
        self.calls += 1
        mult, ok = self.read_mult()
        if not ok:
            self.stale += 1
            if not self._warned:
                print(f"[agn] LrMultAdamW: no factor for step {self.calls} in {self.lr_mult_file} "
                      f"(file holds step {self.consumed}): factor 1 used", flush=True)
                self._warned = True
        self.last_mult = mult
        saved = [g["lr"] for g in self.param_groups]
        saved_sm = [(g["eps"], g["weight_decay"]) for g in self.param_groups] if self.second_moment else None
        if self.second_moment and not mult > 0.0:
            raise ValueError(f"LrMultAdamW(second_moment=True): factor {mult} from {self.lr_mult_file} is not > 0")
        for g in self.param_groups:
            g["lr"] = g["lr"] * mult
            if self.second_moment:
                g["eps"] = g["eps"] * mult
                g["weight_decay"] = g["weight_decay"] / mult
        try:
            loss = super().step(closure)
        finally:
            for g, lr0 in zip(self.param_groups, saved):
                g["lr"] = lr0
            if saved_sm is not None:
                for g, (eps0, wd0) in zip(self.param_groups, saved_sm):
                    g["eps"], g["weight_decay"] = eps0, wd0
        if self.log_every > 0 and self.calls % self.log_every == 0:
            print(f"[agn] LrMultAdamW: step {self.calls} (trainer step {self.consumed}): factor {mult:.3f} on lr {saved[0]:.3g} "
                  f"({self.stale} steps without a factor so far)", flush=True)
        return loss
