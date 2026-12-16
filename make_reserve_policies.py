#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Consignes de réserve pour generate_agentic.py --reserve-policies.

Continue le tirage déterministe de l'expérience 2 (generate_direct.sample_policy, même seed,
même pool aspect-polarité et mêmes phrases de style issus du SEUL train Rest14) à partir de
la tentative qui suit la dernière tentative de l'expérience 2. Les consignes produites sont
donc nouvelles et tirées par la même procédure que les 500 consignes principales.

  .\.venv\Scripts\python.exe make_reserve_policies.py --count 300 --out Output\synthetic\rest14_agentic_qwen2.5-7b\reserve_policies.jsonl
"""
import argparse
import json
import os

import generate_direct as gd

ap = argparse.ArgumentParser()
ap.add_argument("--direct-dir", default=os.path.join("Output", "synthetic", "rest14_direct_qwen2.5-7b"))
ap.add_argument("--count", type=int, default=300)
ap.add_argument("--out", required=True)
args = ap.parse_args()

if os.path.exists(args.out):
    raise SystemExit(f"{args.out} existe déjà : on ne le régénère pas (il est référencé par son SHA-256).")
with open(os.path.join(args.direct_dir, "run_config.json"), encoding="utf-8") as f:
    seed = json.load(f)["seed"]
attempts = gd.read_jsonl(os.path.join(args.direct_dir, "attempts.jsonl"))
start = max(a["attempt"] for a in attempts) + 1
pairs, ks, k_weights, styles, _ = gd.load_train()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for attempt in range(start, start + args.count):
        p = gd.sample_policy(attempt, seed, pairs, ks, k_weights, styles)
        f.write(json.dumps({"id": f"reserve_direct_attempt_{attempt:04d}", "sampler_attempt": attempt,
                            "sampler_seed": seed, "requested_terms": p["terms"],
                            "requested_polarities": p["polarities"], "style_sentence": p["style_sentence"],
                            "style_sentence_id": p["style_sentence_id"], "call_seed": p["call_seed"]},
                           ensure_ascii=False) + "\n")
print(f"{args.count} consignes de réserve (tentatives {start}..{start + args.count - 1}, seed {seed}) -> {args.out}")
