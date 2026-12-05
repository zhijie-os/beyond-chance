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
"""Tests of verl/trainer/ppo/refnorm_adamw.py (torch on the CPU).

    pytest tests/trainer/ppo/test_refnorm_adamw_on_cpu.py    or    python tests/trainer/ppo/test_refnorm_adamw_on_cpu.py

LrMultAdamW against AdamW written out by hand, over a few steps whose factors change:
  * second_moment=True (the two-round sampler): the step with the second moment v / f^2, and AdamW's epsilon and weight
    decay as the base algorithm's;
  * the default (the emulation, the matched cut): the learning rate multiplied by f, the decay with it.
"""

import importlib.util
import os
import tempfile

import torch

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "verl", "trainer", "ppo",
                     "refnorm_adamw.py")
_spec = importlib.util.spec_from_file_location("refnorm_adamw", _PATH)
refnorm_adamw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refnorm_adamw)

LR, BETAS, EPS, WD = 3e-3, (0.9, 0.999), 1e-3, 0.1
FACTORS = [1.0, 0.8, 0.625, 1.25, 0.5]                # at most 6 decimals: the trainer writes the factor as %.6f


def data(seed=0, n=7):
    g = torch.Generator().manual_seed(seed)
    w0 = torch.randn(n, generator=g, dtype=torch.float64)
    grads = [1e-3 * torch.randn(n, generator=g, dtype=torch.float64) for _ in FACTORS]   # sqrt(v) near eps: eps matters
    return w0, grads


def by_hand(w0, grads, second_moment, eps=EPS, wd=WD):
    w, m, v = w0.clone(), torch.zeros_like(w0), torch.zeros_like(w0)
    b1, b2 = BETAS
    for t, (g, f) in enumerate(zip(grads, FACTORS), start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)
        if second_moment:
            w = w * (1 - LR * wd) - LR * m_hat / (torch.sqrt(v_hat / f ** 2) + eps)
        else:
            w = w * (1 - LR * f * wd) - LR * f * m_hat / (torch.sqrt(v_hat) + eps)
    return w


def with_optimizer(w0, grads, second_moment, foreach, eps=EPS, wd=WD):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lr_mult.txt")
        w = torch.nn.Parameter(w0.clone())
        opt = refnorm_adamw.LrMultAdamW([w], lr_mult_file=path, log_every=0, second_moment=second_moment, lr=LR,
                                        betas=BETAS, eps=eps, weight_decay=wd, foreach=foreach)
        for t, (g, f) in enumerate(zip(grads, FACTORS), start=1):
            with open(path, "w") as fh:
                fh.write(f"{t} {f:.6f} 1.000000e+00 1.000000e+00 ema units=1\n")
            w.grad = g.clone()
            opt.step()
            group = opt.param_groups[0]
            assert (group["lr"], group["eps"], group["weight_decay"]) == (LR, eps, wd)      # restored after the step
        assert opt.stale == 0
        return w.detach()


def test_second_moment_step_is_adamw_with_the_base_second_moment():
    w0, grads = data()
    for foreach in (False, True):
        assert torch.allclose(with_optimizer(w0, grads, True, foreach), by_hand(w0, grads, True), rtol=0, atol=1e-12)


def test_default_step_multiplies_the_learning_rate():
    w0, grads = data(1)
    for foreach in (False, True):
        assert torch.allclose(with_optimizer(w0, grads, False, foreach), by_hand(w0, grads, False), rtol=0, atol=1e-12)


def test_the_two_steps_differ_only_through_epsilon_and_the_decay():
    w0, grads = data(2)
    assert not torch.allclose(with_optimizer(w0, grads, True, False), with_optimizer(w0, grads, False, False), atol=1e-9)
    a = with_optimizer(w0, grads, True, False, eps=0.0, wd=0.0)
    b = with_optimizer(w0, grads, False, False, eps=0.0, wd=0.0)
    assert torch.allclose(a, b, rtol=1e-12, atol=0)


def test_a_factor_that_is_not_positive_is_refused():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lr_mult.txt")
        with open(path, "w") as fh:
            fh.write("1 0.000000 0.0 1.0 ema units=1\n")
        w = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
        opt = refnorm_adamw.LrMultAdamW([w], lr_mult_file=path, second_moment=True, lr=LR, eps=EPS, weight_decay=WD)
        w.grad = torch.ones(3, dtype=torch.float64)
        try:
            opt.step()
            raise AssertionError("a factor of 0 was taken")
        except ValueError:
            pass
        assert (opt.param_groups[0]["lr"], opt.param_groups[0]["eps"], opt.param_groups[0]["weight_decay"]) == (LR, EPS, WD)


if __name__ == "__main__":
    import sys

    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"all {n} tests passed")
    sys.exit(0)
