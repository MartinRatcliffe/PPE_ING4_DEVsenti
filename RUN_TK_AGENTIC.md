# Lancer le 3e entraînement Tk-Instruct (agentique) sur une autre machine

Run : `allenai/tk-instruct-base-def-pos`, 3 041 avis réels Rest14 + 500 avis agentiques
(`Output/rest14_agentic/data/rest14_agentic_mixed_3541.csv`, SHA-256
`a274fe9c52fc0bb231fc37e3058fb0d727ad0a1625648f62caf37700ac3d36df`), 20 époques, même protocole
que les runs Tk baseline (F1 94.25) et direct (F1 94.04).

## Installation (PowerShell, Windows, GPU NVIDIA)

```powershell
git clone https://github.com/MartinRatcliffe/PPE-Recherche.git
cd PPE-Recherche
git checkout experience3-tk-agentic
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-experience3.txt
```

Sous Linux, remplacer `.\.venv\Scripts\python.exe` par `.venv/bin/python`.

## Vérification puis lancement

```powershell
.\.venv\Scripts\python.exe run_tk_instruct_rest14.py --only agentic --preview   # doit afficher "données : OK (3541 lignes)"
.\.venv\Scripts\python.exe run_tk_instruct_rest14.py --only agentic --tag tk-agentic
```

Un checkpoint est sauvegardé à chaque époque. Si le run est interrompu :

```powershell
.\.venv\Scripts\python.exe run_tk_instruct_rest14.py --only agentic --resume --tag tk-agentic
```

Résultats : `Output/tk_instruct_rest14/tk-agentic/batch_summary.csv` (P/R/F1, métrique du dépôt),
logs dans `.../tk-rest14-agentic-500-20ep/logs/`, prédictions dans `.../predictions/`.
Le modèle (`.../checkpoints/ate/...`) n'est pas versionné : le copier à la main si besoin.
