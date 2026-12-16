#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Batch des trois runs Tk-Instruct-base sur Rest14 / ATE (même protocole que les runs T5-Base).

  baseline : 3 041 avis réels                          (protocole de notre run T5 rest14-baseline-20ep)
  direct   : 3 041 réels + 500 synthétiques directs   (protocole de notre run T5 rest14-direct-500-20ep)
  agentic  : 3 041 réels + 500 synthétiques agentiques (protocole du binôme, commit 428705a, train_agentic.py)

Chaque run = entraînement depuis le checkpoint public (sans le CSV test) puis évaluation séparée
sur les 800 avis du test, via run_model.py. Chaque lancement écrit dans un nouveau dossier
<out_root>/<tag>/<run>/ ; un run qui échoue est consigné et les runs suivants continuent.
Un checkpoint complet est sauvegardé à chaque époque (les 2 derniers sont gardés) : après un
plantage, --resume --tag <dossier du lot> reprend chaque run non terminé à son dernier checkpoint.

Exemples (PowerShell, depuis la racine du dépôt) :
  .\.venv\Scripts\python.exe run_tk_instruct_rest14.py --preview
  .\.venv\Scripts\python.exe run_tk_instruct_rest14.py
  .\.venv\Scripts\python.exe run_tk_instruct_rest14.py --only agentic
  .\.venv\Scripts\python.exe run_tk_instruct_rest14.py --only agentic --resume --tag 20261216-070207
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import pandas as pd

from train_agentic import run_and_log  # réutilise le lanceur/journal du binôme

REPO = os.path.abspath(os.path.dirname(__file__))
MODEL = "allenai/tk-instruct-base-def-pos"
TRAIN_CSV = os.path.join("Dataset", "SemEval14", "Train", "Restaurants_Train.csv")
TEST_CSV = os.path.join("Dataset", "SemEval14", "Test", "Restaurants_Test.csv")
DIRECT_CSV = os.path.join("Output", "rest14_direct_mixed_3541.csv")
# Emplacement prévu par README_EXPERIENCE3.md / build_agentic_dataset.py (non versionné : .gitignore)
AGENTIC_CSV = os.path.join("Output", "rest14_agentic", "data", "rest14_agentic_mixed_3541.csv")

# Hyperparamètres identiques aux runs T5 (vérifiés dans les training_args.bin des checkpoints
# t5-base-rest14-baseline-20ep et -direct-500-20ep, et dans train_agentic.py).
HPARAMS = {
    "inst_type": 2,
    "set_instruction_key": 1,
    "num_train_epochs": 20,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "evaluation_strategy": "no",
    "save_strategy": "epoch",  # la sauvegarde ne modifie pas la trajectoire d'entraînement
}
# Fichiers écrits par Trainer._save_checkpoint (trainer_state.json en dernier) : un checkpoint
# n'est utilisable pour la reprise que s'ils sont tous présents et non vides.
CKPT_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
SEEDS = {
    "trainer_seed": 42,  # valeur par défaut de Seq2SeqTrainingArguments (run_model.py ne la change pas)
    "train_shuffle_random_state": 1999,  # DatasetLoader: train_df.sample(frac=sample_size, random_state=1999)
}


def runs_definition(agentic_csv):
    return {
        "baseline": {"name": "tk-rest14-baseline-20ep", "train_csv": TRAIN_CSV, "rows": 3041,
                     "source": "Protocole du run T5 rest14-baseline-20ep (notre côté)"},
        "direct": {"name": "tk-rest14-direct-500-20ep", "train_csv": DIRECT_CSV, "rows": 3541,
                   "source": "Protocole du run T5 rest14-direct-500-20ep (notre côté, generate_direct.py)"},
        "agentic": {"name": "tk-rest14-agentic-500-20ep", "train_csv": agentic_csv, "rows": 3541,
                    "source": "Protocole du binôme (commit 428705a : generate_agentic.py, "
                              "build_agentic_dataset.py, train_agentic.py)"},
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def complete_checkpoints(model_dir):
    """Checkpoints Trainer complets (checkpoint-N), du plus récent au plus ancien."""
    out = []
    if os.path.isdir(model_dir):
        for name in os.listdir(model_dir):
            m = re.fullmatch(r"checkpoint-(\d+)", name)
            path = os.path.join(model_dir, name)
            if not m:
                continue
            files = [os.path.join(path, f) for f in CKPT_FILES]
            has_weights = any(os.path.isfile(os.path.join(path, w)) for w in ("model.safetensors", "pytorch_model.bin"))
            if has_weights and all(os.path.isfile(f) and os.path.getsize(f) > 0 for f in files):
                out.append((int(m.group(1)), path))
    return [p for _, p in sorted(out, reverse=True)]


def final_model_ok(model_dir):
    return all(os.path.isfile(os.path.join(model_dir, f)) for f in ("model.safetensors", "config.json"))


def build_commands(run, run_dir, args, resume_ckpt=None):
    ckpt_root = os.path.join(run_dir, "checkpoints")
    pred_dir = os.path.join(run_dir, "predictions")
    # même règle de nommage que run_model.py
    checkpoint = os.path.join(ckpt_root, "ate", f"{args.model.replace('/', '')}-{run['name']}")
    run_model = os.path.join(REPO, "run_model.py")
    train = [sys.executable, run_model, "-mode", "train", "-task", "ate",
             "-model_checkpoint", args.model, "-experiment_name", run["name"],
             "-output_dir", ckpt_root, "-id_tr_data_path", abspath(run["train_csv"])]
    # Volontairement PAS de -id_te_data_path à l'entraînement.
    for key in HPARAMS:
        value = args.epochs if key == "num_train_epochs" else HPARAMS[key]
        train += [f"-{key}", str(value)]
    train += ["-save_total_limit", str(args.save_total_limit)]
    if args.sample_size != 1.0:
        train += ["-sample_size", str(args.sample_size)]
    if resume_ckpt:
        train += ["-resume_from_checkpoint", resume_ckpt]
    evaluate = [sys.executable, run_model, "-mode", "eval", "-task", "ate",
                "-model_checkpoint", checkpoint, "-experiment_name", run["name"],
                "-inst_type", str(HPARAMS["inst_type"]),
                "-set_instruction_key", str(HPARAMS["set_instruction_key"]),
                "-id_te_data_path", abspath(TEST_CSV), "-output_path", pred_dir,
                "-per_device_eval_batch_size", str(HPARAMS["per_device_eval_batch_size"])]
    return train, evaluate, checkpoint, pred_dir


def preflight(run, check_rows):
    path = abspath(run["train_csv"])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV d'entraînement absent : {path}")
    df = pd.read_csv(path)
    if not {"raw_text", "aspectTerms"}.issubset(df.columns):
        raise ValueError(f"Colonnes ATE absentes dans {path}")
    if check_rows and len(df) != run["rows"]:
        raise ValueError(f"{path} : {run['rows']} lignes attendues, {len(df)} trouvées")
    test = pd.read_csv(abspath(TEST_CSV))
    if len(test) != 800:
        raise ValueError(f"Le test doit contenir 800 avis, trouvé {len(test)}")
    test_texts = set(test["raw_text"].astype(str))
    # Le split officiel SemEval-2014 contient déjà 1 phrase commune train/test ("... exotic martinis
    # on the blackboard."), présente dans tous les runs T5 : on ne signale que les fuites en plus.
    official = set(pd.read_csv(abspath(TRAIN_CSV))["raw_text"].astype(str)) & test_texts
    overlap = (set(df["raw_text"].astype(str)) & test_texts) - official
    if overlap:
        raise ValueError(f"Fuite potentielle : {len(overlap)} textes du test présents dans le train "
                         f"(hors doublon officiel SemEval) : {sorted(overlap)[:3]}")
    return len(df)


def parse_metrics(eval_text):
    metrics = {}
    for key, pat in {"precision": r"Precision:\s*([0-9.]+)", "recall": r"Recall:\s*([0-9.]+)",
                     "f1": r"F1-Score:\s*([0-9.]+)"}.items():
        found = re.findall(pat, eval_text)
        if not found:
            raise ValueError(f"Métrique {key} introuvable dans le log d'évaluation")
        metrics[key] = float(found[-1])
    return metrics


def unload_ollama():
    """Libère la VRAM si Ollama garde un modèle chargé (sans effet si Ollama est arrêté)."""
    try:
        import requests
        url = "http://127.0.0.1:11434"
        loaded = requests.get(f"{url}/api/ps", timeout=3).json().get("models", [])
        for m in loaded:
            requests.post(f"{url}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        # Le déchargement est asynchrone : sous Windows, entraîner pendant que Qwen occupe encore
        # la VRAM déborde en mémoire partagée et ralentit l'entraînement d'un facteur ~10.
        for _ in range(60):
            if not requests.get(f"{url}/api/ps", timeout=3).json().get("models"):
                break
            time.sleep(1)
        if loaded:
            print("Ollama : modèle(s) déchargé(s) du GPU :", ", ".join(m["name"] for m in loaded))
    except Exception:
        pass


def write_summary(batch_dir, results):
    with open(os.path.join(batch_dir, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    rows = [{"run": r["run"], "status": r["status"], "precision": r.get("metrics", {}).get("precision"),
             "recall": r.get("metrics", {}).get("recall"), "f1": r.get("metrics", {}).get("f1"),
             "duration_min": r.get("duration_min"), "error": r.get("error"),
             "train_log": r.get("train_log"), "eval_log": r.get("eval_log")} for r in results]
    pd.DataFrame(rows).to_csv(os.path.join(batch_dir, "batch_summary.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="affiche les commandes et les contrôles sans rien lancer")
    ap.add_argument("--only", nargs="+", choices=["baseline", "direct", "agentic"],
                    default=["baseline", "direct", "agentic"], help="sous-ensemble de runs (ex. --only agentic)")
    ap.add_argument("--agentic-csv", default=AGENTIC_CSV, help="CSV mixte agentique de 3 541 lignes")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=HPARAMS["num_train_epochs"])
    ap.add_argument("--sample-size", type=float, default=1.0, help="fraction du train (essai court uniquement)")
    ap.add_argument("--out-root", default=os.path.join("Output", "tk_instruct_rest14"))
    ap.add_argument("--tag", default=None, help="nom du dossier de lot (défaut : horodatage)")
    ap.add_argument("--resume", action="store_true",
                    help="reprendre le lot --tag existant : runs déjà réussis sautés, les autres repartent "
                         "de leur dernier checkpoint complet")
    ap.add_argument("--save-total-limit", type=int, default=2, help="nombre de checkpoints d'époque conservés")
    args = ap.parse_args()

    smoke = args.sample_size != 1.0 or args.epochs != HPARAMS["num_train_epochs"]
    runs = runs_definition(args.agentic_csv)
    tag = args.tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_dir = abspath(os.path.join(args.out_root, tag))

    if args.preview:
        print(f"Modèle : {args.model} | lot : {batch_dir}\n")
        for key in args.only:
            run = runs[key]
            train, evaluate, ckpt, _ = build_commands(run, os.path.join(batch_dir, run["name"]), args)
            try:
                status = f"OK ({preflight(run, not smoke)} lignes)"
            except Exception as exc:
                status = f"MANQUANT/INVALIDE -> {exc}"
            print(f"=== {key} : {run['name']}\n    origine : {run['source']}\n    données : {status}")
            print("    train :", subprocess.list2cmdline(train))
            print("    eval  :", subprocess.list2cmdline(evaluate), "\n")
        return

    if args.resume:
        if not args.tag or not os.path.isdir(batch_dir):
            sys.exit(f"--resume demande --tag <dossier de lot existant> (introuvable : {batch_dir})")
    elif os.path.exists(batch_dir):
        sys.exit(f"Le dossier de lot existe déjà : {batch_dir} (choisis un autre --tag, ou --resume)")
    else:
        os.makedirs(batch_dir)
    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA indisponible : vérifie le Python de .venv.")
    git_rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    print(f"GPU : {torch.cuda.get_device_name(0)} | lot : {batch_dir}")

    results = []
    summary_path = os.path.join(batch_dir, "batch_summary.json")
    if args.resume and os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            results = [r for r in json.load(f) if r["run"] not in args.only]
    for key in args.only:
        run = runs[key]
        run_dir = os.path.join(batch_dir, run["name"])
        logs_dir = os.path.join(run_dir, "logs")
        previous = None
        if args.resume and os.path.isfile(os.path.join(run_dir, "result.json")):
            with open(os.path.join(run_dir, "result.json"), encoding="utf-8") as f:
                previous = json.load(f)
            if previous.get("status") == "success":
                print(f"\n##### Run {key} déjà réussi : sauté")
                results.append(previous)
                continue
        os.makedirs(logs_dir, exist_ok=args.resume)
        _, _, checkpoint, _ = build_commands(run, run_dir, args)
        ckpts = complete_checkpoints(checkpoint) if args.resume else []
        resume_ckpt = ckpts[0] if ckpts else None
        if args.resume:
            # garde les logs de la tentative précédente (run_and_log écrase le fichier)
            n = 1 + len([x for x in os.listdir(logs_dir) if re.fullmatch(r"train\.attempt\d+\.log", x)])
            for name in ("train.log", "eval.log"):
                if os.path.isfile(os.path.join(logs_dir, name)):
                    shutil.move(os.path.join(logs_dir, name),
                                os.path.join(logs_dir, name.replace(".log", f".attempt{n}.log")))
        train, evaluate, checkpoint, pred_dir = build_commands(run, run_dir, args, resume_ckpt)
        rec = {"run": key, "experiment_name": run["name"], "source": run["source"], "model": args.model,
               "train_csv": abspath(run["train_csv"]), "test_csv": abspath(TEST_CSV),
               "hyperparameters": {**HPARAMS, "num_train_epochs": args.epochs, "sample_size": args.sample_size},
               "seeds": SEEDS, "smoke_test": smoke, "git_commit": git_rev,
               "train_command": subprocess.list2cmdline(train), "eval_command": subprocess.list2cmdline(evaluate),
               "train_log": os.path.join(run_dir, "logs", "train.log"),
               "eval_log": os.path.join(run_dir, "logs", "eval.log"),
               "checkpoint": checkpoint, "started_utc": utc_now(), "status": "running",
               "resumed_from": resume_ckpt,
               "previous_attempts": (previous or {}).get("previous_attempts", []) + ([
                   {k: previous.get(k) for k in ("started_utc", "finished_utc", "duration_min", "status",
                                                 "error", "resumed_from")}] if previous else [])}
        print(f"\n##### Run {key} ({run['name']}) — {rec['started_utc']}")
        if args.resume:
            print("    reprise depuis :", resume_ckpt or "AUCUN checkpoint complet -> repart de zéro")
        t0 = time.time()
        try:
            rec["train_rows"] = preflight(run, not smoke)
            unload_ollama()
            run_and_log(train, rec["train_log"], REPO)
            if not final_model_ok(checkpoint):
                raise FileNotFoundError(f"Modèle final attendu absent après entraînement : {checkpoint}")
            os.makedirs(pred_dir, exist_ok=True)
            rec["metrics"] = parse_metrics(run_and_log(evaluate, rec["eval_log"], REPO))
            rec["predictions_csv"] = os.path.join(pred_dir, f"{run['name']}_id_test.csv")
            rec["prediction_rows"] = len(pd.read_csv(rec["predictions_csv"]))
            rec["status"] = "success"
        except Exception as exc:
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
            rec["traceback"] = traceback.format_exc()[-3000:]
            print(f"!!! Run {key} en échec : {rec['error'][:500]}\n    -> on passe au run suivant")
            print(f"    Pour reprendre : run_tk_instruct_rest14.py --only {key} --resume --tag {os.path.basename(batch_dir)}")
        rec["finished_utc"] = utc_now()
        rec["duration_min"] = round((time.time() - t0) / 60, 1)
        with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        results.append(rec)
        write_summary(batch_dir, results)

    print("\n===== Récapitulatif =====")
    for r in results:
        m = r.get("metrics", {})
        line = (f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}" if m else r.get("error", "")[:200])
        print(f"{r['run']:8s} {r['status']:8s} {r['duration_min']:6.1f} min  {line}")
    print("Résumé :", os.path.join(batch_dir, "batch_summary.csv"))
    sys.exit(0 if all(r["status"] == "success" for r in results) else 1)


if __name__ == "__main__":
    main()
