#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Expérience 3 — T5-Base / Rest14 / ATE, train = 3 041 avis réels + 500 avis agentiques.

Un seul run, reprenable :
  * entraînement depuis le checkpoint public t5-base via run_model.py, SANS le CSV test ;
  * checkpoint Trainer complet à chaque époque (poids + optimiseur + scheduler + RNG),
    on garde les 2 derniers (save_total_limit) ;
  * --resume repart du dernier checkpoint COMPLET du même dossier de run ;
  * évaluation séparée sur les 800 avis du test une fois le modèle final sauvegardé.

Protocole (vérifié dans les training_args.bin des runs T5 rest14-baseline-20ep et
rest14-direct-500-20ep) : 20 époques, batch 16/16, lr 5e-5, weight decay 0,01, warmup 0,1,
inst_type 2, set_instruction_key 1, fp32, seed Trainer 42.

PowerShell, depuis la racine du dépôt :
  .\.venv\Scripts\python.exe run_t5_agentic_rest14.py --preview
  .\.venv\Scripts\python.exe run_t5_agentic_rest14.py
  .\.venv\Scripts\python.exe run_t5_agentic_rest14.py --resume
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

REPO = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO)

EXPERIMENT = "rest14-agentic-500-20ep"
MODEL = "t5-base"
TRAIN_CSV = os.path.join("Dataset", "SemEval14", "Train", "Restaurants_Train.csv")
TEST_CSV = os.path.join("Dataset", "SemEval14", "Test", "Restaurants_Test.csv")
MIXED_CSV = os.path.join("Output", "rest14_agentic", "data", "rest14_agentic_mixed_3541.csv")
RUN_DIR = os.path.join("Output", "rest14_agentic", "t5-base-" + EXPERIMENT)
N_REAL, N_SYNTH, N_TEST = 3041, 500, 800
EXPECTED_COLUMNS = ["sentenceId", "raw_text", "aspectTerms", "aspectCategories"]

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
}
# Non configurables dans run_model.py, valeurs effectives des runs T5 précédents :
FIXED = {"trainer_seed": 42, "fp16": False, "bf16": False, "train_shuffle_random_state": 1999,
         "optimizer": "adamw_torch", "lr_scheduler": "linear"}
CKPT_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ap(p):
    return os.path.abspath(p if os.path.isabs(p) else os.path.join(REPO, p))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_key(s):
    s = str(s).lower().replace("’", "'")
    return re.sub(r"[\s.!?;,]+$", "", re.sub(r"\s+", " ", s).strip())


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- données
def check_data(mixed_csv):
    """Contrôles du CSV mixte. Lève ValueError en cas de problème, sinon renvoie un rapport."""
    from InstructABSA.data_prep import DatasetLoader

    mixed = pd.read_csv(mixed_csv)
    real = pd.read_csv(ap(TRAIN_CSV))
    test = pd.read_csv(ap(TEST_CSV))
    problems = []
    if list(mixed.columns) != EXPECTED_COLUMNS:
        problems.append(f"colonnes {list(mixed.columns)} != {EXPECTED_COLUMNS}")
    if len(mixed) != N_REAL + N_SYNTH:
        problems.append(f"{len(mixed)} lignes au lieu de {N_REAL + N_SYNTH}")
    if len(test) != N_TEST:
        problems.append(f"test : {len(test)} lignes au lieu de {N_TEST}")
    real_part = mixed.iloc[:N_REAL].reset_index(drop=True)
    synth = mixed.iloc[N_REAL:].reset_index(drop=True)
    same_real = real_part[["raw_text", "aspectTerms"]].equals(real[["raw_text", "aspectTerms"]]) and \
        real_part["sentenceId"].astype(str).tolist() == real["sentenceId"].astype(str).tolist()
    if not same_real:
        problems.append("les 3 041 premières lignes ne sont pas identiques au train officiel")
    if not synth["sentenceId"].astype(str).str.fullmatch(r"synth_agentic_\d{4}").all():
        problems.append("identifiants synthétiques inattendus (synth_agentic_XXXX attendu)")
    if synth["raw_text"].map(norm_key).duplicated().any():
        problems.append("doublons parmi les avis synthétiques")
    # Labels via le vrai chargeur ATE du dépôt
    conv = DatasetLoader().create_data_in_ate_format(synth.copy(), "term", "raw_text", "aspectTerms", "", "")
    bad_labels = int((conv["labels"].fillna("").str.strip() == "").sum())
    if bad_labels:
        problems.append(f"{bad_labels} avis synthétiques sans label ATE")
    missing_terms = 0
    for text, label in zip(conv["raw_text"], conv["labels"]):
        for term in str(label).split(", "):
            if not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text):
                missing_terms += 1
    if missing_terms:
        problems.append(f"{missing_terms} termes synthétiques absents de leur phrase")
    # Fuites vers le test (texte exact et texte normalisé)
    test_exact = set(test["raw_text"].astype(str))
    test_norm = {norm_key(t) for t in test_exact}
    official_dup = set(real["raw_text"].astype(str)) & test_exact  # doublon du split officiel
    leaks_real, tolerated = [], []
    for i, t in enumerate(real_part["raw_text"].astype(str)):
        if t in test_exact or norm_key(t) in test_norm:
            (tolerated if t in official_dup else leaks_real).append({"row": i, "text": t})
    leaks_synth = [{"row": N_REAL + i, "id": sid, "text": t}
                   for i, (sid, t) in enumerate(zip(synth["sentenceId"], synth["raw_text"].astype(str)))
                   if t in test_exact or norm_key(t) in test_norm]
    if leaks_real:
        problems.append(f"{len(leaks_real)} lignes réelles recouvrant le test hors doublon officiel")
    if leaks_synth:
        problems.append(f"{len(leaks_synth)} avis synthétiques identiques à un avis du test")
    report = {
        "mixed_csv": os.path.abspath(mixed_csv), "mixed_csv_sha256": sha256_file(mixed_csv),
        "rows": len(mixed), "real_rows": len(real_part), "synthetic_rows": len(synth),
        "columns": list(mixed.columns), "real_rows_identical_to_official_train": bool(same_real),
        "train_csv_sha256": sha256_file(ap(TRAIN_CSV)), "test_csv_sha256": sha256_file(ap(TEST_CSV)),
        "synthetic_aspects": int(conv["labels"].str.count(", ").add(1).sum()),
        "test_overlap_tolerated_official_duplicate": tolerated,
        "test_overlap_real_unexpected": leaks_real, "test_overlap_synthetic": leaks_synth,
        "problems": problems,
    }
    if problems:
        raise ValueError("Contrôle des données en échec : " + " ; ".join(problems))
    return report


# --------------------------------------------------------------------------- GPU / Ollama
def unload_ollama(log):
    try:
        import requests
        url = "http://127.0.0.1:11434"
        loaded = requests.get(f"{url}/api/ps", timeout=3).json().get("models", [])
        for m in loaded:
            requests.post(f"{url}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        for _ in range(60):  # déchargement asynchrone : attendre que la VRAM soit libérée
            if not requests.get(f"{url}/api/ps", timeout=3).json().get("models"):
                break
            time.sleep(1)
        log("Ollama : " + (("déchargé : " + ", ".join(m["name"] for m in loaded)) if loaded else "aucun modèle chargé"))
    except Exception:
        log("Ollama : non joignable (rien à décharger)")


# --------------------------------------------------------------------------- checkpoints
def complete_checkpoints(model_dir):
    """Checkpoints Trainer complets, du plus récent au plus ancien.
    trainer_state.json est écrit en dernier par Trainer._save_checkpoint."""
    out = []
    if os.path.isdir(model_dir):
        for name in os.listdir(model_dir):
            m = re.fullmatch(r"checkpoint-(\d+)", name)
            path = os.path.join(model_dir, name)
            if not m:
                continue
            has_weights = any(os.path.isfile(os.path.join(path, w)) for w in ("model.safetensors", "pytorch_model.bin"))
            if has_weights and all(os.path.isfile(os.path.join(path, f)) and os.path.getsize(os.path.join(path, f)) > 0
                                   for f in CKPT_FILES):
                out.append((int(m.group(1)), path))
    return [p for _, p in sorted(out, reverse=True)]


def final_model_ok(model_dir):
    return all(os.path.isfile(os.path.join(model_dir, f)) for f in
               ("model.safetensors", "config.json", "spiece.model", "tokenizer_config.json"))


# --------------------------------------------------------------------------- commandes
def build_commands(run_dir, args, resume_ckpt=None):
    model_root = os.path.join(run_dir, "model")
    model_dir = os.path.join(model_root, "ate", f"{MODEL.replace('/', '')}-{EXPERIMENT}")
    run_model = os.path.join(REPO, "run_model.py")
    train = [sys.executable, run_model, "-mode", "train", "-task", "ate", "-model_checkpoint", MODEL,
             "-experiment_name", EXPERIMENT, "-output_dir", model_root,
             "-id_tr_data_path", os.path.join(run_dir, "data", os.path.basename(args.mixed_csv))]
    # Volontairement AUCUN -id_te_data_path à l'entraînement.
    for k, v in HPARAMS.items():
        train += [f"-{k}", str(args.epochs if k == "num_train_epochs" else v)]
    train += ["-save_strategy", "epoch", "-save_total_limit", str(args.save_total_limit)]
    if args.sample_size != 1.0:
        train += ["-sample_size", str(args.sample_size)]
    if resume_ckpt:
        train += ["-resume_from_checkpoint", resume_ckpt]
    evaluate = [sys.executable, run_model, "-mode", "eval", "-task", "ate", "-model_checkpoint", model_dir,
                "-experiment_name", EXPERIMENT, "-inst_type", "2", "-set_instruction_key", "1",
                "-id_te_data_path", ap(TEST_CSV), "-output_path", os.path.join(run_dir, "predictions"),
                "-per_device_eval_batch_size", "16"]
    return train, evaluate, model_dir


def run_logged(cmd, log_path, log):
    line = subprocess.list2cmdline(cmd)
    log("Commande : " + line)
    with open(os.path.join(os.path.dirname(log_path), "commands.txt"), "a", encoding="utf-8") as f:
        f.write(f"[{utc_now()}] {line}\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== {utc_now()} COMMAND: {line}\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        f.write(f"\n===== {utc_now()} EXIT CODE: {rc}\n")
    if rc != 0:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-40:])
        raise RuntimeError(f"Commande échouée (code {rc}), voir {log_path}\n{tail}")
    with open(log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preview", action="store_true", help="contrôles + commandes, sans rien lancer")
    p.add_argument("--resume", action="store_true", help="reprendre le run existant au dernier checkpoint complet")
    p.add_argument("--status", action="store_true", help="état du run, progression, dernier checkpoint complet")
    p.add_argument("--mixed-csv", default=MIXED_CSV)
    p.add_argument("--run-dir", default=RUN_DIR)
    p.add_argument("--epochs", type=float, default=HPARAMS["num_train_epochs"])
    p.add_argument("--sample-size", type=float, default=1.0, help="essai court uniquement")
    p.add_argument("--save-total-limit", type=int, default=2)
    args = p.parse_args()
    args.mixed_csv, run_dir = ap(args.mixed_csv), ap(args.run_dir)
    logs = os.path.join(run_dir, "logs")
    fingerprint = {"model": MODEL, "experiment": EXPERIMENT, "hyperparameters": HPARAMS, "fixed": FIXED,
                   "num_train_epochs": args.epochs, "sample_size": args.sample_size}

    def log(msg):
        msg = f"[{utc_now()}] {msg}"
        print(msg, flush=True)
        if os.path.isdir(logs):
            with open(os.path.join(logs, "orchestrator.log"), "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    if args.status:
        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.isfile(cfg_path):
            sys.exit(f"Aucun run dans {run_dir}")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        _, _, model_dir = build_commands(run_dir, args)
        ck = complete_checkpoints(model_dir)
        print("Statut :", cfg.get("status"), "| tentatives :", len(cfg.get("attempts", [])))
        train_log = os.path.join(logs, "train.log")
        if os.path.isfile(train_log):
            with open(train_log, encoding="utf-8", errors="replace") as f:
                prog = re.findall(r"\d+/\d+ \[[^\]]*\]", f.read()[-20000:])
            print("Progression :", prog[-1] if prog else "—")
        print("Dernier checkpoint complet :", ck[0] if ck else "aucun")
        if os.path.isfile(os.path.join(ck[0], "trainer_state.json")) if ck else False:
            with open(os.path.join(ck[0], "trainer_state.json"), encoding="utf-8") as f:
                st = json.load(f)
            print(f"  -> époque {st['epoch']:.0f}, étape {st['global_step']}/{st['max_steps']}")
        if cfg.get("metrics"):
            print("Métriques :", cfg["metrics"])
        return

    if args.preview:
        try:
            rep = check_data(args.mixed_csv)
            print(f"Données OK : {rep['rows']} lignes ({rep['real_rows']} réelles + {rep['synthetic_rows']} "
                  f"synthétiques), SHA-256 {rep['mixed_csv_sha256']}")
            print(f"Doublon officiel train/test toléré : {len(rep['test_overlap_tolerated_official_duplicate'])} ligne ; "
                  f"recouvrement synthétique/test : {len(rep['test_overlap_synthetic'])}")
        except Exception as exc:
            print("Données NON PRÊTES :", exc)
        train, evaluate, model_dir = build_commands(run_dir, args)
        ck = complete_checkpoints(model_dir)
        print("Dossier du run :", run_dir, "(existe)" if os.path.exists(run_dir) else "(nouveau)")
        print("Dernier checkpoint complet :", ck[0] if ck else "aucun")
        print("train :", subprocess.list2cmdline(train))
        print("eval  :", subprocess.list2cmdline(evaluate))
        return

    cfg_path = os.path.join(run_dir, "config.json")
    if args.resume:
        if not os.path.isfile(cfg_path):
            sys.exit(f"--resume : aucun run à reprendre dans {run_dir}")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg["fingerprint"] != json.loads(json.dumps(fingerprint)):
            sys.exit("--resume : paramètres différents du run d'origine :\n"
                     f"  origine : {cfg['fingerprint']}\n  demandé : {fingerprint}")
        data_copy = os.path.join(run_dir, "data", os.path.basename(args.mixed_csv))
        if sha256_file(data_copy) != cfg["data_check"]["mixed_csv_sha256"]:
            sys.exit("--resume : la copie du CSV dans le dossier du run a changé (SHA-256 différent)")
        log("Reprise du run")
    else:
        if os.path.exists(run_dir) and os.listdir(run_dir):
            sys.exit(f"Le dossier {run_dir} existe déjà. Pour continuer ce run : --resume ; "
                     "pour un nouveau run : --run-dir <nouveau dossier>.")
        os.makedirs(logs, exist_ok=True)
        log("Nouveau run : contrôle des données")
        report = check_data(args.mixed_csv)
        os.makedirs(os.path.join(run_dir, "data"), exist_ok=True)
        data_copy = os.path.join(run_dir, "data", os.path.basename(args.mixed_csv))
        shutil.copy2(args.mixed_csv, data_copy)
        if sha256_file(data_copy) != report["mixed_csv_sha256"]:
            sys.exit("Copie du CSV corrompue")
        manifest = os.path.join(os.path.dirname(args.mixed_csv), "dataset_manifest.json")
        if os.path.isfile(manifest):
            shutil.copy2(manifest, os.path.join(run_dir, "data", "dataset_manifest.json"))
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.splitlines()
        import torch, transformers
        cfg = {"created_utc": utc_now(), "fingerprint": fingerprint, "data_check": report,
               "git_commit": git, "git_modified_files": dirty, "save_total_limit": args.save_total_limit,
               "python": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "attempts": [], "status": "created"}
        write_json(cfg_path, cfg)
        write_json(os.path.join(run_dir, "data_check.json"), report)

    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA indisponible avec ce Python.")
    os.makedirs(logs, exist_ok=True)
    train_log, eval_log = os.path.join(logs, "train.log"), os.path.join(logs, "eval.log")

    try:
        if cfg.get("status") not in ("trained", "evaluated", "success"):
            _, _, model_dir = build_commands(run_dir, args)
            ck = complete_checkpoints(model_dir)
            resume_ckpt = ck[0] if (args.resume and ck) else None
            if args.resume and not ck:
                log("Aucun checkpoint complet : l'entraînement repart du début dans le même dossier")
            elif resume_ckpt:
                log(f"Reprise depuis {resume_ckpt}")
            train, _, model_dir = build_commands(run_dir, args, resume_ckpt)
            unload_ollama(log)
            cfg["attempts"].append({"started_utc": utc_now(), "resume_from": resume_ckpt,
                                    "command": subprocess.list2cmdline(train)})
            cfg["status"] = "training"
            write_json(cfg_path, cfg)
            t0 = time.time()
            run_logged(train, train_log, log)
            if not final_model_ok(model_dir):
                raise FileNotFoundError(f"Modèle final incomplet dans {model_dir}")
            cfg["attempts"][-1].update(finished_utc=utc_now(), duration_min=round((time.time() - t0) / 60, 1))
            cfg["status"] = "trained"
            cfg["model_dir"] = model_dir
            write_json(cfg_path, cfg)
            log(f"Modèle final sauvegardé : {model_dir}")

        # ---- évaluation séparée, après la sauvegarde du modèle
        _, evaluate, model_dir = build_commands(run_dir, args)
        os.makedirs(os.path.join(run_dir, "predictions"), exist_ok=True)
        unload_ollama(log)
        text = run_logged(evaluate, eval_log, log)
        last_eval = text.rsplit("COMMAND:", 1)[-1]
        metrics = {}
        for key, pat in {"precision": r"Precision:\s*([0-9.]+)", "recall": r"Recall:\s*([0-9.]+)",
                         "f1": r"F1-Score:\s*([0-9.]+)"}.items():
            found = re.findall(pat, last_eval)
            if not found:
                raise ValueError(f"Métrique {key} introuvable dans {eval_log}")
            metrics[key] = float(found[-1])
        pred_csv = os.path.join(run_dir, "predictions", f"{EXPERIMENT}_id_test.csv")
        pred = pd.read_csv(pred_csv, keep_default_na=False)
        if len(pred) != N_TEST:
            raise ValueError(f"Prédictions : {len(pred)} lignes au lieu de {N_TEST}")
        from InstructABSA.utils import T5Generator  # recalcul indépendant avec la métrique ATE du dépôt
        p_, r_, f_, _ = T5Generator.get_metrics(None, pred["labels"].astype(str), pred["pred_labels"].astype(str))
        if abs(f_ - metrics["f1"]) > 1e-9:
            raise ValueError(f"F1 recalculé ({f_}) différent du log ({metrics['f1']})")
        result = {"experiment": EXPERIMENT, "model": MODEL, "finished_utc": utc_now(), "metrics": metrics,
                  "metrics_percent": {k: round(v * 100, 2) for k, v in metrics.items()},
                  "reference_f1_percent": {"t5_baseline_real_only": 94.76, "t5_direct_500": 94.29},
                  "delta_f1_points_vs_baseline": round(metrics["f1"] * 100 - 94.76, 2),
                  "test_rows": len(pred), "predictions_csv": pred_csv, "model_dir": model_dir,
                  "mixed_csv_sha256": cfg["data_check"]["mixed_csv_sha256"],
                  "train_log": train_log, "eval_log": eval_log, "smoke_test": args.sample_size != 1.0
                  or args.epochs != HPARAMS["num_train_epochs"]}
        write_json(os.path.join(run_dir, "metrics.json"), result)
        cfg["status"] = "success"
        cfg["metrics"] = metrics
        write_json(cfg_path, cfg)
        log(f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}  F1={metrics['f1']:.4f}  "
            f"(écart vs baseline 94,76 : {result['delta_f1_points_vs_baseline']:+.2f} pt)")
        log("Résultats : " + os.path.join(run_dir, "metrics.json"))
    except Exception as exc:
        cfg["status"] = "failed" if cfg.get("status") != "trained" else "trained"
        cfg.setdefault("errors", []).append({"time": utc_now(), "error": f"{type(exc).__name__}: {exc}"[:4000]})
        write_json(cfg_path, cfg)
        log(f"ÉCHEC : {type(exc).__name__}: {str(exc)[:1500]}")
        log("Relance avec --resume pour reprendre au dernier checkpoint complet.")
        sys.exit(1)


if __name__ == "__main__":
    main()
