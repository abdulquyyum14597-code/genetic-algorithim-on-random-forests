# Genetic Algorithm Feature Selection for Random Forests

### Project Overview
This project is a Hybrid System that combines Evolutionary Optimization with Statistical Machine Learning. The main goal is to address the Bias-Variance tradeoff by automating the feature selection process. 

Giving a Random Forest too many useless columns causes it to overfit the data, resulting in High Variance. Instead of manually guessing which columns to drop, this project implements a Genetic Algorithm from scratch to evolve the optimal subset of features, ultimately minimizing the validation error.

### System Architecture
The system is built around the biological concepts of genotype and phenotype to cleanly separate the optimization logic from the machine learning evaluation:

* **Genotype (The Blueprint):** Represented as a list of binary bits (e.g., `[1, 0, 1, 1]`). A `1` signifies that a column is kept, and a `0` signifies that a column is dropped from the dataset.
* **Phenotype (The Expression):** The actual `RandomForestRegressor` trained specifically on the subset of features defined by that specific chromosome.

### The Evolutionary Loop
The population evolves over several generations using the following mechanisms:
1. **Evaluation:** Chromosomes are ranked based on their Mean Absolute Error (MAE) via a train/test split.
2. **Elitism:** The top two performers are cloned directly into the next generation.
3. **Crossover:** Parents are selected from the top performers, and segments of their binary arrays are combined to create children.
4. **Mutation:** A 10% probability is applied to randomly flip a bit in a child's chromosome to maintain genetic diversity and prevent local optimum traps.

---

### 📂 Repository Structure
- `genetic_rf.py` — The main runnable Python script (adapted for local execution from Kaggle).
- `requirements.txt` — Python dependencies (Scikit-Learn, etc.).
- `.gitignore` — Recommended ignores for Python projects.

### 🚀 Quick Start

**1. Create and activate a virtual environment**

*Windows (PowerShell):*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python genetic_rf.py
