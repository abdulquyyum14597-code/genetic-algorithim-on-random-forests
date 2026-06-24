# genetic-algorithim-on-random-forests

Evolutionary Feature Selection: a small example of automating feature selection
for a Random Forest regressor using a Genetic Algorithm.

This repository contains a compact script that runs a genetic search over
feature subsets on the scikit-learn diabetes dataset and evaluates performance
with a RandomForestRegressor.

Files:
- `from sklearn.py` — main runnable script (adapted for local execution).
- `requirements.txt` — Python dependencies.
- `.gitignore` — recommended ignores for Python projects.

Quick start
1. Create and activate a virtual environment

Windows (PowerShell):

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python "from sklearn.py"
```

Linux / macOS:

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python "from sklearn.py"
```

Notes:
- The script was adapted to run locally; Kaggle-only imports were commented out.
- If pushing to GitHub, ensure you have push access or use a personal access
	token (PAT) / SSH key as appropriate.

Contributing
- Open an issue or submit a PR with improvements; keep commits small and
	descriptive.

License
- MIT (or choose an appropriate license for your project)
