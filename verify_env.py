# verify_env.py : run once after pip install
import sys

results = []

def check(label, code):
    try:
        exec(code)
        results.append(("OK", label))
    except Exception as e:
        results.append(("FAIL", f"{label}  →  {e}"))

# Python version
check("Python >= 3.10",
      "assert sys.version_info >= (3, 10), sys.version")

# Core
check("numpy",          "import numpy as np; np.zeros(3)")
check("pandas",         "import pandas as pd; pd.DataFrame()")
check("scipy.stats",    "from scipy import stats")

# ML
check("IsolationForest",       "from sklearn.ensemble import IsolationForest")
check("DecisionTreeClassifier","from sklearn.tree import DecisionTreeClassifier")
check("LogisticRegression",    "from sklearn.linear_model import LogisticRegression")
check("GaussianMixture",       "from sklearn.mixture import GaussianMixture")
check("StandardScaler",        "from sklearn.preprocessing import StandardScaler")

# Survival
check("CoxPHFitter",           "from lifelines import CoxPHFitter")
check("KaplanMeierFitter",     "from lifelines import KaplanMeierFitter")
check("WeibullFitter",         "from lifelines import WeibullFitter")

# Stats
check("statsmodels",           "import statsmodels.api as sm")

# Viz
check("matplotlib",            "import matplotlib; matplotlib.use('Agg')")
check("seaborn",               "import seaborn as sns")

# Export
check("openpyxl",              "import openpyxl")
check("xlsxwriter",            "import xlsxwriter")

# Data files
import os
for fname in ["data/train_FD004.txt", "data/test_FD004.txt", "data/RUL_FD004.txt"]:
    check(f"File: {fname}", f"assert os.path.exists('{fname}'), 'Missing'")

print("\n── SAMP Environment Verification ──\n")
for status, msg in results:
    icon = "✅" if status == "OK" else "❌"
    print(f"  {icon}  {msg}")

passed = sum(1 for s, _ in results if s == "OK")
print(f"\n  {passed}/{len(results)} checks passed\n")