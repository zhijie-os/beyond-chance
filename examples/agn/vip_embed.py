#!/usr/bin/env python3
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
"""The embeddings of the training prompts for VIP (verl/trainer/ppo/vip.py; examples/agn/run_agn.sh STAGE=vip VIP_EMBED=...):
all-MiniLM-L6-v2, the encoder of the paper's predictor, on the question of every row of a verl training parquet.

    python examples/agn/vip_embed.py --train train.parquet --model ~/models/all-MiniLM-L6-v2 --out train_embed.npz

- Ids: <data_source>_<extra_info.index>, as the trainer and the checks name the prompts. They must be unique.
- Text: the prompt's user message without the instruction that ends every prompt of the MATH files (--instruction, by
  default " Let's think step by step and output the final answer within \\boxed{}."), so that the distances are between the
  questions. The script stops if a prompt does not end with it.
- The encoder: the model folder's sentence-transformers recipe, checked in its modules.json and 1_Pooling/config.json: the
  BERT encoder, the mean of its last hidden states over the tokens, then unit length, with at most max_seq_length word pieces
  (sentence_bert_config.json; 256 for all-MiniLM-L6-v2). It runs with transformers alone, in float32 on the CPU.
- Output (refuses to overwrite): ids, emb (float32, one row per id, in the training file's row order), and meta (json): the
  model folder and the md5 of its files, the training file and its md5, this script's md5, the instruction, the rows, the
  dimension, the length limit and how many questions it cut, and the versions of torch and transformers.
About a minute on a few CPU cores for 3,504 questions.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

INSTRUCTION = " Let's think step by step and output the final answer within \\boxed{}."


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_and_questions(df, instruction=INSTRUCTION):
    """The pure part: (ids, questions) of a verl training dataframe, in its row order."""
    ids, texts = [], []
    tail = instruction.strip()
    for i, r in enumerate(df.itertuples(index=False)):
        r = r._asdict()
        prompt = r["prompt"]
        if len(prompt) < 1 or prompt[0]["role"] != "user":
            raise ValueError(f"row {i}: the prompt's first message is not the user's")
        text = str(prompt[0]["content"]).rstrip()
        if not text.endswith(tail):
            raise ValueError(f"row {i}: the prompt does not end with the instruction {tail!r}: ...{text[-80:]!r}")
        q = text[: -len(tail)].strip()
        if not q:
            raise ValueError(f"row {i}: the question is empty once the instruction is removed")
        ids.append(f"{r['data_source']}_{int(r['extra_info']['index'])}")
        texts.append(q)
    if len(set(ids)) != len(ids):
        raise ValueError("the ids (<data_source>_<extra_info.index>) of the training file are not unique")
    return ids, texts


def check_recipe(model_dir):
    """The model folder's sentence-transformers recipe must be the encoder, mean pooling and unit length. Returns the length
    limit (max_seq_length)."""
    mods = json.load(open(os.path.join(model_dir, "modules.json")))
    kinds = [m["type"].rsplit(".", 1)[-1] for m in mods]
    if kinds != ["Transformer", "Pooling", "Normalize"]:
        raise ValueError(f"{model_dir}: modules {kinds}, not Transformer, Pooling, Normalize")
    pool_dir = [m["path"] for m in mods if m["type"].endswith("Pooling")][0]
    pool = json.load(open(os.path.join(model_dir, pool_dir, "config.json")))
    on = sorted(k for k, v in pool.items() if k.startswith("pooling_mode") and v)
    if on != ["pooling_mode_mean_tokens"]:
        raise ValueError(f"{model_dir}: pooling modes {on}, not the mean of the tokens alone")
    return int(json.load(open(os.path.join(model_dir, "sentence_bert_config.json")))["max_seq_length"])


def embed(texts, model_dir, batch_size=64):
    """Mean of the last hidden states over the tokens (attention mask), then unit length, as sentence-transformers' Pooling
    (mean) and Normalize. Returns (emb float32, max_len, cut: how many texts had more word pieces than max_len)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    max_len = check_recipe(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).float().eval()
    cut = sum(len(tok(t, add_special_tokens=True)["input_ids"]) > max_len for t in texts)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, p=2, dim=1).float().numpy())
    return np.concatenate(out).astype(np.float32), max_len, int(cut)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", required=True, help="the verl training parquet")
    ap.add_argument("--model", required=True, help="the folder of sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", required=True, help="the .npz to write (refused if it exists)")
    ap.add_argument("--instruction", default=INSTRUCTION)
    ap.add_argument("--threads", type=int, default=None, help="torch's CPU threads (default: torch's own)")
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f"STOP: {args.out} exists")
    if not args.out.endswith(".npz"):
        sys.exit("STOP: --out must end with .npz")
    import pandas as pd
    import torch
    import transformers

    if args.threads:
        torch.set_num_threads(args.threads)
    df = pd.read_parquet(args.train)
    ids, texts = ids_and_questions(df, args.instruction)
    emb, max_len, cut = embed(texts, args.model)
    norms = np.linalg.norm(emb, axis=1)
    if not (np.isfinite(emb).all() and np.allclose(norms, 1.0, atol=1e-4)):
        sys.exit("STOP: the embeddings are not finite unit vectors")
    files = sorted(f for f in os.listdir(args.model) if os.path.isfile(os.path.join(args.model, f)))
    meta = {"model": os.path.basename(os.path.normpath(args.model)), "model_dir": os.path.abspath(args.model),
            "model_md5": {f: md5_of(os.path.join(args.model, f)) for f in files},
            "train": os.path.abspath(args.train), "train_md5": md5_of(args.train), "script_md5": md5_of(os.path.abspath(__file__)),
            "instruction": args.instruction, "rows": len(ids), "dim": int(emb.shape[1]), "max_seq_length": max_len,
            "questions_cut": cut, "torch": torch.__version__, "transformers": transformers.__version__}
    tmp = args.out[: -len(".npz")] + f".partial.{os.getpid()}.npz"
    np.savez(tmp, ids=np.array(ids), emb=emb, meta=np.array(json.dumps(meta)))
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(ids)} prompts x {emb.shape[1]} dimensions (model {meta['model']}, {cut} questions longer "
          f"than {max_len} word pieces were cut); md5 {md5_of(args.out)}; training file md5 {meta['train_md5']}")
    print(f"  first ids: {ids[0]}, {ids[1]}; first question: {texts[0][:100]!r}")


if __name__ == "__main__":
    main()
