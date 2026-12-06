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
"""The answer checker of the paper's runs: the reward in training and at every check.

verl hook (examples/agn/grpo_v1_overrides.sh sets it):
    reward.custom_reward_function.path=examples/agn/score.py
    reward.custom_reward_function.name=compute_score

Rules:
  * Extraction order: \\boxed{...}  ->  a '#### ...' line  ->  'answer is' / 'Answer:'  ->  the last number.
  * POLICY selects which marker wins when the model answers more than once: "last" (used in the runs) or "first".
  * Numeric items (data sources gsm8k or synthetic): numeric equality after normalisation ($, commas, units, a trailing '.').
  * MATH items (data sources containing math, hendrycks, aime, amc or olympiad): math_verify equivalence when it is installed
    (pip install math-verify; it was installed for the runs), else a conservative comparison of normalised strings.
  * The reward is 0.0 or 1.0. No credit for format.
"""
from __future__ import annotations

import math
import re

POLICY = "last"          # "last" | "first"  -- frozen choice, see docstring
WINDOW = None            # characters from the end to search; None = whole text

_NUMERIC_SOURCES = ("gsm8k", "synthetic", "synth")
_MATH_SOURCES = ("math", "hendrycks", "aime", "amc", "olympiad")

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_HASH_RE = re.compile(r"####\s*([^\n]*)")
_ANSWER_RE = re.compile(r"(?:final answer|the answer|answer)\s*(?:is|:|=)\s*\$?\s*([^\n]*)", re.IGNORECASE)
_UNITS_RE = re.compile(r"\b(dollars?|cents?|units?|km|cm|mm|kg|g|m|meters?|hours?|minutes?|days?|years?|percent)\b", re.IGNORECASE)


# ----------------------------------------------------------------------------- extraction
def _boxed_spans(text: str) -> list[tuple[int, str]]:
    """All \\boxed{...} contents with balanced braces, as (start_index, content)."""
    out = []
    i = 0
    while True:
        j = text.find("\\boxed", i)
        if j < 0:
            break
        k = text.find("{", j)
        if k < 0:
            break
        depth, m = 0, k
        while m < len(text):
            c = text[m]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        if depth == 0:
            out.append((j, text[k + 1 : m]))
            i = m + 1
        else:
            break
    return out


def _hash_spans(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(1)) for m in _HASH_RE.finditer(text)]


def _answer_spans(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(1)) for m in _ANSWER_RE.finditer(text)]


def _first_number(s: str) -> str | None:
    m = _NUM_RE.search(s)
    return m.group(0) if m else None


def extract_answer(text: str, policy: str = POLICY, window: int | None = WINDOW, numeric: bool = True):
    """Return (raw_answer_string_or_None, tier). tier in {'boxed','hash','answer','lastnum',None}."""
    if window and len(text) > window:
        text = text[-window:]
    pick = (lambda spans: spans[-1]) if policy == "last" else (lambda spans: spans[0])

    candidates = []  # (position, tier, raw)
    for pos, content in _boxed_spans(text):
        candidates.append((pos, "boxed", content))
    for pos, line in _hash_spans(text):
        raw = _first_number(line) if numeric else line.strip()
        if raw:
            candidates.append((pos, "hash", raw))
    if candidates:
        # markers only: choose by policy among boxed/hash occurrences
        candidates.sort(key=lambda c: c[0])
        pos, tier, raw = pick(candidates)
        return raw.strip(), tier

    for pos, line in _answer_spans(text):
        raw = _first_number(line) if numeric else line.strip()
        if raw:
            candidates.append((pos, "answer", raw))
    if candidates:
        candidates.sort(key=lambda c: c[0])
        pos, tier, raw = pick(candidates)
        return raw.strip(), tier

    if numeric:
        nums = _NUM_RE.findall(text)
        if nums:
            return nums[-1], "lastnum"
    return None, None


# ----------------------------------------------------------------------------- normalization / comparison
def normalize_numeric(s: str | None) -> str | None:
    if s is None:
        return None
    s = str(s).strip()
    s = s.replace("$", "").replace(",", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = _UNITS_RE.sub("", s).strip().rstrip(".").strip()
    s = s.replace("\\(", "").replace("\\)", "").replace("{", "").replace("}", "")
    m = _NUM_RE.search(s)
    if not m:
        return None
    try:
        v = float(m.group(0))
    except ValueError:
        return None
    if not math.isfinite(v):
        return None   # a 300+ digit run (degenerate base-model output) parses to inf; no numeric answer, never a crash
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else repr(v)


def numeric_equal(a: str | None, b: str | None) -> bool:
    a, b = normalize_numeric(a), normalize_numeric(b)
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    except ValueError:
        return a == b


def normalize_latex(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("^{\\circ}", ""), ("^\\circ", ""),
                 ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""), ("$", ""), ("\\%", "%")):
        s = s.replace(a, b)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = s.replace(" ", "").rstrip(".")
    return s


def math_equal(pred: str | None, gt: str) -> bool:
    if pred is None:
        return False
    if _NUM_RE.fullmatch(normalize_latex(gt)):        # purely numeric ground truth
        return numeric_equal(pred, gt)
    try:
        from math_verify import parse, verify  # pip install math-verify

        g = parse(f"${gt}$")
        p = parse(f"${pred}$")
        if verify(g, p):
            return True
    except Exception:
        pass
    return normalize_latex(pred) == normalize_latex(gt)


# ----------------------------------------------------------------------------- public API
def score_detail(data_source: str | None, solution_str: str, ground_truth: str, policy: str = POLICY) -> dict:
    ds = (data_source or "").lower()
    numeric = any(k in ds for k in _NUMERIC_SOURCES) or not any(k in ds for k in _MATH_SOURCES)
    pred, tier = extract_answer(solution_str, policy=policy, numeric=numeric)
    if numeric:
        ok = numeric_equal(pred, ground_truth)
    else:
        ok = math_equal(pred, ground_truth)
    return {"score": 1.0 if ok else 0.0, "pred": pred, "tier": tier, "numeric": numeric}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    """verl custom reward entry point. Returns 1.0 for a correct final answer, else 0.0."""
    try:
        return score_detail(data_source, solution_str, str(ground_truth))["score"]
    except Exception:
        return 0.0
