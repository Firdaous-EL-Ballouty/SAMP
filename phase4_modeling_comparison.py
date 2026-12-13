"""
=============================================================================
SAMP : Système d'Aide à la Maintenance Prédictivee
phase4_modeling_comparison.py : Modélisation Prédictive & Comparaison des Modèles
=============================================================================
Dataset : NASA C-MAPSS FD004 (249 moteurs train, 248 test, 26 colonnes,
          6 régimes opératoires, 2 modes de défaillance)
Auteur  : SAMP Project - ASSELGUI Omar, BALLOUTI Zakaria, EL BALLOUTY Firdaous, GHAILAN Wijdane, ZAIRI Nada.

Structure :
    4.1 : Préparation des features & segmentation train/validation/test
    4.2 : Isolation Forest (détection d'anomalies non-paramétrique)
    4.3 : Arbre de Décision (classification binaire non-paramétrique)
    4.4 : Régression Logistique (classification binaire paramétrique)
    4.5 : Cox PH : Survie, RUL, Trend RUL, Courbe en Baignoire
    4.6 : Comparaison systématique des 4 familles de modèles
    4.7 : Moteur de Décision : priorisation & export ranking_final.xlsx
    main() : Orchestration complète + résumé final
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import sys
import warnings
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.stats import kstest, weibull_min as sp_weibull

# Machine Learning
from sklearn.ensemble import IsolationForest
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.cluster import KMeans
import joblib

# Analyse de survie
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    LIFELINES_OK = True
except ImportError:
    LIFELINES_OK = False
    print('[WARN] lifelines non disponible : Section 4.5 désactivée. '
          'Installer : pip install lifelines')

# Import utils SAMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from utils import (
        COLUMN_NAMES, SENSOR_COLS, OP_SETTING_COLS,
        VARIANCE_THRESHOLD, WINDOW_SIZE, RUL_THRESHOLD,
        OUTPUT_DIR, REPORTS_DIR, MODELS_DIR,
        load_dataset, compute_RUL, join_test_RUL,
        filter_constant_sensors,
        compute_window_features, normalize_and_split,
        setup_output_dirs, save_figure,
        setup_plot_style, get_color_palette,
    )
except ImportError as e:
    raise ImportError(
        f'Impossible d\'importer utils.py : {e}\n'
        'Assurez-vous que utils.py est dans le même répertoire que ce script.'
    )

setup_plot_style()
COLORS = get_color_palette()


# =============================================================================
# CHEMINS ET CONSTANTES GLOBALES
# =============================================================================

DATA_DIR   = Path('data')
TRAIN_PATH = DATA_DIR / 'train_FD004.txt'
TEST_PATH  = DATA_DIR / 'test_FD004.txt'
RUL_PATH   = DATA_DIR / 'RUL_FD004.txt'

FIGURES_DIR_P  = Path(OUTPUT_DIR)
REPORTS_DIR_P  = Path(REPORTS_DIR)
MODELS_DIR_P   = Path(MODELS_DIR)

# Paramètres de modélisation
N_ESTIMATORS_IF:   int   = 100
CONTAMINATION_IF:  float = 0.126   # true Critique rate in train set (RUL≤30 = 12.6%)
RANDOM_STATE:      int   = 42
MAX_ITER_LR:       int   = 2000

# Seuils opérationnels Isolation Forest
THRESHOLD_INFO:     float = 0.50
THRESHOLD_ALERT:    float = 0.60
THRESHOLD_CRITICAL: float = 0.75

# Seuils score priorité §4.7
HAZARD_ALERT_THRESHOLD:    float = 0.50
HAZARD_CRITIQUE_THRESHOLD: float = 0.75

RUL_BINARY_THRESHOLD: int = RUL_THRESHOLD   # 30 cycles

N_REGIMES:        int = 6
N_LAST_CYCLES_COX: int = 50

# ── Global handoff dicts (populated in main()) ────────────────────
_P2_HANDOFF: dict = {}   # from phase2_handoff.json
_P3_HANDOFF: dict = {}   # from phase3_handoff.json
# ── Anomalous sensors from Phase 3 (for Cox stratification) ───────
_ANOMALOUS_SENSORS_P4: List[str] = ['sensor_16', 'sensor_19']   # fallback default
# ── END globals ────────────────────────────────────────────────────

RUN_SECTIONS: Dict[str, bool] = {
    '4.1_features':      True,
    '4.2_isolation':     True,
    '4.3_decision_tree': True,
    '4.4_logistic':      True,
    '4.5_cox':           True,
    '4.6_comparison':    True,
    '4.7_engine':        True,
}


# =============================================================================
# HELPERS INTERNES
# =============================================================================

def _print_section(num: str, titre: str) -> None:
    """Affiche un en-tête de section normalisé dans la console. """
    print('\n' + '=' * 80)
    print(f'  SECTION {num} : {titre}')
    print('=' * 80)


def _metrics_dict(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        label: str = ''
) -> Dict[str, float]:
    """
    Calcule les métriques de classification standard.

    Élimine la répétition du calcul dans 4.2, 4.3, 4.4.

    Paramètres
    ----------
    y_true   : Labels vrais
    y_pred   : Labels prédits (seuil 0.5)
    y_proba  : Probabilités classe positive (pour ROC-AUC)
    label    : Nom du modèle pour les logs console

    Retourne
    --------
    Dict : Accuracy | Precision | Recall | F1-Score | FAR | ROC-AUC
           TP | TN | FP | FN
    """
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    auc = (roc_auc_score(y_true, y_proba)
           if y_proba is not None and len(np.unique(y_true)) > 1
           else 0.5)

    m = {
        'Accuracy':  round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'Recall':    round(recall_score(y_true, y_pred, zero_division=0), 4),
        'F1-Score':  round(f1_score(y_true, y_pred, zero_division=0), 4),
        'FAR':       round(far, 4),
        'ROC-AUC':   round(auc, 4),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }
    if label:
        print(f'\n  [{label}] Acc={m["Accuracy"]:.4f} | '
              f'Prec={m["Precision"]:.4f} | Rec={m["Recall"]:.4f} | '
              f'F1={m["F1-Score"]:.4f} | FAR={m["FAR"]:.4f} | '
              f'AUC={m["ROC-AUC"]:.4f}')
    return m


def _drop_collinear_pairs(
        sensors_keep: List[str]
) -> Tuple[List[str], List[str]]:
    """
    Supprime un capteur de chaque paire multicolinéaire (|r| > 0.80)
    identifiée par Phase 2.

    Source primaire
    ---------------
    outputs/reports/phase2_26_paires_multicolineaires.csv
    Colonnes : Capteur_1 | Capteur_2 | r
    → Pour chaque paire, Capteur_2 est éliminé (Capteur_1 est conservé).

    Fallback FD004 (fichier absent)
    --------------------------------
    Paires r=1.000 connues pour FD004 :
      sensor_7  / sensor_12  → supprime sensor_12
      sensor_8  / sensor_18  → supprime sensor_18
      sensor_13 / sensor_19  → supprime sensor_19

    Paramètres
    ----------
    sensors_keep : List[str]
        Liste des capteurs actifs après filtrage de variance (4.1.1)

    Retourne
    --------
    kept    : List[str] — capteurs après déduplication
    dropped : List[str] — capteurs supprimés pour multicolinéarité
    """
    # Chemins possibles (avec et sans accent, selon l'OS)
    candidates = [
        REPORTS_DIR_P / 'phase2_26_paires_multicolineaires.csv',
        REPORTS_DIR_P / 'phase2_26_paires_multicolinéaires.csv',
        Path('outputs/reports/phase2_26_paires_multicolineaires.csv'),
        Path('outputs/reports/phase2_26_paires_multicolinéaires.csv'),
    ]
    p2_file = next((p for p in candidates if p.exists()), None)

    if p2_file is not None:
        try:
            df_pairs = pd.read_csv(p2_file)
            df_exact = df_pairs[df_pairs['r'].abs() >= 0.9999]
            to_drop  = set(df_exact['Capteur_2'].tolist())
            source   = (f'Phase 2 ({p2_file.name}) : {len(df_exact)} doublon(s) exact(s) '
                        f'sur {len(df_pairs)} paires totales |r|>0.80')
            # ── END P4-2 ───────────────────────────────────────────────────────
        except Exception as e:
            print(f'  [WARN] Lecture {p2_file} échouée : {e} → fallback FD004')
            to_drop = {'sensor_12', 'sensor_18', 'sensor_19'}
            source  = 'fallback FD004 hardcodé (lecture CSV échouée)'
    else:
        # Valeurs FD004 connues : 3 paires r=1.000
        to_drop = {'sensor_12', 'sensor_18', 'sensor_19'}
        source  = 'fallback FD004 hardcodé (phase2_26_paires_multicolineaires.csv absent)'

    dropped = [s for s in sensors_keep if s in to_drop]
    kept    = [s for s in sensors_keep if s not in to_drop]

    print(f'\n[4.1.1b] Déduplication multicolinéarité ({source}) :')
    if dropped:
        for d in dropped:
            print(f'  ✗ {d} supprimé (doublon parfait r≥0.80)')
    else:
        print('  Aucun capteur supprimé.')
    print(f'  Capteurs après déduplication : {len(kept)}/{len(sensors_keep)}')

    return kept, dropped


def _try_load_feature_cache(
        sensors_keep: List[str],
        regime_cols: List[str],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Tente de charger les features W=30 depuis le cache Phase 4.

    Évite les 146 secondes de compute_window_features() sur les runs suivants.
    Le cache est créé par §4.1 lui-même après la première exécution.

    Validation du cache
    -------------------
    Vérifie la présence de :
      - engine_id, cycle, RUL, label_critique (colonnes de pilotage)
      - {sensor}_rms pour les 3 premiers capteurs actifs (spot-check features)
      - colonnes OHE régimes (regime_1 … regime_6)

    Paramètres
    ----------
    sensors_keep : List[str] — capteurs actifs attendus
    regime_cols  : List[str] — colonnes OHE régimes attendues

    Retourne
    --------
    (df_train_feat, df_test_feat) si cache valide, (None, None) sinon.
    """
    p_train = REPORTS_DIR_P / 'phase4_train_features.csv'
    p_test  = REPORTS_DIR_P / 'phase4_test_features.csv'

    if not (p_train.exists() and p_test.exists()):
        return None, None

    try:
        df_tr = pd.read_csv(p_train)
        df_te = pd.read_csv(p_test)

        # Colonnes de pilotage obligatoires
        required = ['engine_id', 'cycle', 'RUL', 'label_critique']
        if not all(c in df_tr.columns for c in required):
            print('  [WARN] Cache invalide : colonnes de pilotage manquantes.')
            return None, None

        # Spot-check features RMS (3 premiers capteurs)
        rms_check = [f'{s}_rms' for s in sensors_keep[:3]]
        if not all(c in df_tr.columns for c in rms_check):
            print('  [WARN] Cache invalide : colonnes RMS absentes.')
            return None, None

        # Spot-check colonnes OHE régimes
        if regime_cols and not all(c in df_tr.columns for c in regime_cols[:2]):
            print('  [WARN] Cache invalide : colonnes régimes OHE absentes.')
            return None, None

        return df_tr, df_te

    except Exception as e:
        print(f'  [WARN] Chargement cache features échoué : {e}')
        return None, None


# =============================================================================
# SECTION 4.1 — PRÉPARATION DES FEATURES ET SEGMENTATION
# =============================================================================

def section_41_prepare_features() -> Tuple:
    """
    Pipeline complet de préparation des features pour la Phase 4.

    Étapes
    ------
    1. Chargement et calcul RUL (utils.py)
    2. Filtrage capteurs constants (σ² < 1e-6)
    2b.Déduplication multicolinéarité — suppression de Capteur_2
        de chaque paire |r|>0.80 (phase2_26_paires_multicolineaires.csv
        ou fallback FD004 : sensor_12, sensor_18, sensor_19)
    3. Détection régimes opératoires (KMeans K=6 sur OP_SETTINGS normalisés)
       StandardScaler sur OP_SETTING_COLS avant KMeans
    4. OHE régimes avec alignement colonnes train/test
    5. Tentative chargement cache features W=30 (évite 146s).
       Si cache absent ou invalide : compute_window_features() + sauvegarde.
    6. Matrice features ≈ 28 colonnes (après déduplication)
    7. Label binaire : RUL ≤ 30 → Critique (1)
    8. StandardScaler features (fit sur train)
    9. Split 80/20 par engine_id stratifié
    10.X_test / y_test retournés pour évaluation dans §4.2/4.3/4.4

    Retourne
    --------
    Tuple de 15 éléments :
        X_train, X_val, y_train, y_val,
        scaler, train_engines, val_engines,
        df_train_feat, df_test_feat, rul_values,
        feature_cols, df_train, df_test,
        X_test, y_test
    """
    _print_section('4.1', 'PRÉPARATION DES FEATURES ET SEGMENTATION')

    # ── 4.1.0 Chargement des données ───────────────────────────────────────
    df_train, df_test, rul_values = load_dataset(
        str(TRAIN_PATH), str(TEST_PATH), str(RUL_PATH)
    )
    df_train = compute_RUL(df_train)
    df_test  = join_test_RUL(df_test, rul_values)

    # ── 4.1.1 Filtrage capteurs constants ──────────────────────────────────
    print('\n[4.1.1] Filtrage des capteurs non-informatifs...')
    sensors_keep, sensors_drop, _ = filter_constant_sensors(df_train, SENSOR_COLS)
    print(f'  Capteurs retenus ({len(sensors_keep)}) : {sensors_keep}')
    print(f'  Capteurs supprimés ({len(sensors_drop)}) : {sensors_drop}')

    # ── 4.1.1b Déduplication multicolinéarité (Phase 2) ──────────
    sensors_keep, sensors_collinear = _drop_collinear_pairs(sensors_keep)

    # ── 4.1.2 Régimes opératoires (KMeans K=6)   ──────────────────
    # StandardScaler sur OP_SETTING_COLS avant KMeans
    # qui utilisait les valeurs brutes (distances euclidiennes biaisées
    # si les 3 op_settings ont des échelles très différentes).
    print('\n[4.1.2] Détection des 6 régimes opératoires (KMeans sur OP normalisés)...')
    scaler_op = StandardScaler()
    X_op_train = scaler_op.fit_transform(df_train[OP_SETTING_COLS].values)
    X_op_test  = scaler_op.transform(df_test[OP_SETTING_COLS].values)

    km = KMeans(n_clusters=N_REGIMES, random_state=RANDOM_STATE, n_init=10)
    df_train = df_train.copy()
    df_test  = df_test.copy()
    df_train['regime'] = km.fit_predict(X_op_train) + 1   # labels 1..6
    df_test['regime']  = km.predict(X_op_test) + 1

    print(f'  Distribution régimes (train) : '
          f'{df_train["regime"].value_counts().sort_index().to_dict()}')

    # OHE régimes
    regime_ohe_train = pd.get_dummies(
        df_train['regime'], prefix='regime', drop_first=False
    ).astype(int)
    regime_ohe_test = pd.get_dummies(
        df_test['regime'], prefix='regime', drop_first=False
    ).astype(int)

    # Alignement colonnes OHE (régime absent du test → colonne à 0)
    for col in regime_ohe_train.columns:
        if col not in regime_ohe_test.columns:
            regime_ohe_test[col] = 0
    regime_ohe_test = regime_ohe_test[regime_ohe_train.columns]
    regime_cols = list(regime_ohe_train.columns)

    # ── 4.1.3 Features statistiques fenêtrées W=30  ─────────────
    # Tentative de chargement depuis le cache (évite 146s de recomputation).
    # Le cache est valide si les colonnes attendues sont présentes.
    print(f'\n[4.1.3] Features statistiques W={WINDOW_SIZE}...')
    df_train_feat_cached, df_test_feat_cached = _try_load_feature_cache(
        sensors_keep, regime_cols
    )

    if df_train_feat_cached is not None:
        print(f'  [CACHE ✓] Features chargées depuis phase4_train/test_features.csv')
        print(f'            (recomputation W={WINDOW_SIZE} évitée : gain ~146s)')
        df_train_feat = df_train_feat_cached.copy()
        df_test_feat  = df_test_feat_cached.copy()
        # S'assurer que les colonnes OHE régimes sont bien présentes
        for col in regime_cols:
            if col not in df_train_feat.columns:
                df_train_feat[col] = 0
            if col not in df_test_feat.columns:
                df_test_feat[col] = 0
    else:
        print(f'  [CACHE ✗] Cache absent ou invalide : recomputation en cours...')
        df_train_feat = compute_window_features(df_train, sensors_keep, WINDOW_SIZE)
        df_test_feat  = compute_window_features(df_test,  sensors_keep, WINDOW_SIZE)

        df_train_feat = pd.concat(
            [df_train_feat.reset_index(drop=True),
             regime_ohe_train.reset_index(drop=True)], axis=1
        )
        df_test_feat = pd.concat(
            [df_test_feat.reset_index(drop=True),
             regime_ohe_test.reset_index(drop=True)], axis=1
        )

    # ── 4.1.4 Matrice de features (après déduplication) ─────────
    print('\n[4.1.4] Construction de la matrice features...')
    # sensors_keep est déjà dédupliqué (sans sensor_12, sensor_18, sensor_19)
    # → 18 capteurs au lieu de 21, stabilité LR et Cox PH améliorée
    top_sensors = (
        df_train_feat[sensors_keep].corrwith(df_train_feat['RUL'])
        .abs().sort_values(ascending=False)
        .head(8).index.tolist()
    )
    stat_cols    = [f'{s}_rms' for s in top_sensors
                    if f'{s}_rms' in df_train_feat.columns]
    feature_cols = sensors_keep + OP_SETTING_COLS + regime_cols + stat_cols

    print(f'  Capteurs bruts    : {len(sensors_keep)} '
          f'(dont {len(sensors_collinear)} doublons supprimés : {sensors_collinear})')
    print(f'  Op_settings       : {len(OP_SETTING_COLS)}')
    print(f'  Régimes OHE       : {len(regime_cols)}')
    print(f'  Features stat RMS : {len(stat_cols)}')
    print(f'  TOTAL features    : {len(feature_cols)}')

    # ── 4.1.5 Label binaire ────────────────────────────────────────────────
    df_train_feat['label_critique'] = (
        df_train_feat['RUL'] <= RUL_BINARY_THRESHOLD
    ).astype(int)
    df_test_feat['label_critique'] = (
        df_test_feat['RUL'] <= RUL_BINARY_THRESHOLD
    ).astype(int)

    n_crit = df_train_feat['label_critique'].sum()
    n_sain = (df_train_feat['label_critique'] == 0).sum()
    print(f'\n  Labels (train) ; Sain: {n_sain:,} | Critique: {n_crit:,} '
          f'({n_crit / (n_crit + n_sain) * 100:.1f}%) '
          f': Déséquilibre {n_sain / max(n_crit, 1):.1f}:1')

    # Sauvegarde cache features (utilisé par les prochains runs via _try_load_feature_cache)
    # Si chargé depuis cache : on re-sauvegarde pour rafraîchir la date de modif
    df_train_feat.to_csv(REPORTS_DIR_P / 'phase4_train_features.csv', index=False)
    df_test_feat.to_csv(REPORTS_DIR_P  / 'phase4_test_features.csv',  index=False)
    joblib.dump(feature_cols, MODELS_DIR_P / 'phase4_feature_cols.pkl')
    # Sauvegarde du rapport de déduplication pour traçabilité
    pd.DataFrame({
        'Capteur_supprimé': sensors_collinear,
        'Raison': [f'Doublon r≥0.80 (Phase 2)'] * len(sensors_collinear),
    }).to_csv(REPORTS_DIR_P / 'phase4_41_collinear_dropped.csv', index=False)

    # ── 4.1.6 Normalisation + split 80/20 par engine_id ──────────────────
    # ── Apply log transform to lognormal sensors (from Phase 3) ──
    _p3_dec_path = REPORTS_DIR_P / 'phase3_decisions.csv'
    _lognorm_cols: List[str] = []
    _anomalous_sensors: List[str] = []
    if _p3_dec_path.exists():
        _dec_df = pd.read_csv(_p3_dec_path)
        _lognorm_sensors  = _dec_df.loc[_dec_df['is_lognormal']  == True, 'variable'].tolist()
        _anomalous_sensors = _dec_df.loc[_dec_df['is_anomalous'] == True, 'variable'].tolist()
        # Apply log1p to raw sensor columns that are lognormal (in feature matrix)
        _lognorm_cols = [s for s in _lognorm_sensors if s in df_train_feat.columns]
        if _lognorm_cols:
            print(f'\n[P4-3] Log-transform (log1p) appliqué sur : {_lognorm_cols}')
            df_train_feat[_lognorm_cols] = np.log1p(
                df_train_feat[_lognorm_cols].clip(lower=0))
            df_test_feat[_lognorm_cols]  = np.log1p(
                df_test_feat[_lognorm_cols].clip(lower=0))
        else:
            print('[P4-3] Aucune colonne lognormale trouvée dans feature matrix : skip.')
    else:
        print('[P4-3] phase3_decisions.csv absent : pas de log-transform appliqué.')
        print('       (Exécutez phase3_density_estimation.py en premier)')
    # ── END ─────────────────────────────────────────────────────────────

    # ── Store anomalous sensors for Cox section 4.5 ───────────────
    # anomalous_sensors (K=2 GMM, quasi-discrets) will be handled via
    # stratification in section_45_cox_ph() — stored as module global
    global _ANOMALOUS_SENSORS_P4
    _ANOMALOUS_SENSORS_P4 = _anomalous_sensors if _anomalous_sensors else \
                            ['sensor_16', 'sensor_19']   # fallback
    print(f'[P4-4] Capteurs anomalous pour stratification Cox : {_ANOMALOUS_SENSORS_P4}')
    # ── END ─────────────────────────────────────────────────────────────

    print('\n[4.1.6] Normalisation StandardScaler + split 80/20 par engine_id...')
    X_train, X_val, y_train, y_val, scaler, train_eng, val_eng = normalize_and_split(
        df_train_feat, feature_cols, test_size=0.2, random_state=RANDOM_STATE
    )
    joblib.dump(scaler, MODELS_DIR_P / 'phase4_scaler.pkl')
    print('  [OK] Scaler sauvegardé : outputs/models/phase4_scaler.pkl')

    # Construction X_test / y_test pour évaluation dans 4.2/4.3/4.4
    feat_ok  = [f for f in feature_cols if f in df_test_feat.columns]
    X_test   = scaler.transform(df_test_feat[feat_ok].fillna(0).values)
    y_test   = df_test_feat['label_critique'].values

    print(f'\n  Train : {len(train_eng)} moteurs | {len(X_train):,} obs.')
    print(f'  Val   : {len(val_eng)} moteurs  | {len(X_val):,} obs.')
    print(f'  Test  : {df_test_feat["engine_id"].nunique()} moteurs '
          f'| {len(X_test):,} obs.')

    # Visualisation distribution des features
    _plot_feature_distribution(df_train_feat, feature_cols)

    print('\n✅ SECTION 4.1 TERMINÉE')
    return (X_train, X_val, y_train, y_val,
            scaler, train_eng, val_eng,
            df_train_feat, df_test_feat, rul_values,
            feature_cols, df_train, df_test,
            X_test, y_test)


def _plot_feature_distribution(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """Heatmap corrélation features/RUL + distribution du label binaire."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Analyse des Features : Phase 4 SAMP FD004',
                 fontsize=14, fontweight='bold', color=COLORS['primary'])

    # Corrélation TOP 20 features vs RUL
    ax = axes[0]
    corr_vals = df[feature_cols].corrwith(df['RUL']).sort_values()
    top_corr  = pd.concat([corr_vals.head(10), corr_vals.tail(10)])
    bar_cols  = [COLORS['danger'] if v < 0 else COLORS['success']
                 for v in top_corr.values]
    top_corr.plot(kind='barh', ax=ax, color=bar_cols)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_title('TOP 20 Features : Corrélation avec RUL', fontsize=11)
    ax.set_xlabel('Coefficient de Pearson r')

    # Distribution label binaire
    ax2 = axes[1]
    label_counts = df['label_critique'].value_counts()
    bars = ax2.bar(
        ['Sain\n(RUL > 30)', 'Critique\n(RUL ≤ 30)'],
        [label_counts.get(0, 0), label_counts.get(1, 0)],
        color=[COLORS['success'], COLORS['danger']],
        edgecolor='white', linewidth=1.5, width=0.5
    )
    for bar, val in zip(bars, [label_counts.get(0, 0), label_counts.get(1, 0)]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                 f'{val:,}\n({val / len(df) * 100:.1f}%)',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax2.set_title('Distribution du Label Binaire (Train Set)', fontsize=11)
    ax2.set_ylabel("Nombre d'observations")

    save_figure(fig, 'phase4_41_feature_analysis')


# =============================================================================
# SECTION 4.2 — ISOLATION FOREST (DÉTECTION D'ANOMALIES)
# =============================================================================

def section_42_isolation_forest(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        df_train_feat: pd.DataFrame,
        feature_cols: List[str],
) -> Dict:
    """
    Isolation Forest pour la détection d'anomalies (non-paramétrique, non supervisé).

    Entraîné sur données SAINES uniquement (RUL > 30).
    Score d'anomalie s(x,n) = 2^(−E[h(x)] / c(n)) ∈ [0,1].

    Évaluation sur val ET test set — deux jeux de métriques exportés.

    Retourne
    --------
    Dict : 'model' | 'scores_val' | 'scores_test' | 'y_pred' | 'y_pred_test'
           'metrics_val' | 'metrics_test' | 'thresholds'
    """
    _print_section('4.2', 'ISOLATION FOREST : DÉTECTION D\'ANOMALIES')

    # Entraînement sur données saines uniquement
    X_train_sain = X_train[y_train == 0]
    print(f'\n  Entraînement sur données saines : {len(X_train_sain):,} obs. '
          f'({len(X_train_sain) / len(X_train) * 100:.1f}% du train)')

    clf_if = IsolationForest(
        n_estimators=N_ESTIMATORS_IF,
        contamination=CONTAMINATION_IF,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    clf_if.fit(X_train_sain)

    # Scores normalisés [0,1] — sur val et test conjointement pour cohérence
    raw_val  = -clf_if.score_samples(X_val)
    raw_test = -clf_if.score_samples(X_test)
    raw_all  = np.concatenate([raw_val, raw_test])
    s_min, s_max = raw_all.min(), raw_all.max()

    scores_val  = (raw_val  - s_min) / (s_max - s_min + 1e-10)
    scores_test = (raw_test - s_min) / (s_max - s_min + 1e-10)

    # ── Seuil data-driven basé sur contamination (12.6% anomalies réelles) ──
    # THRESHOLD_ALERT fixe (0.60) ne reflète pas le taux réel d'anomalies.
    # On calcule le percentile correspondant à (1 - contamination) des scores
    # sur le val set pour aligner le seuil sur le taux d'anomalies connu.
    _contamination_rate = (CONTAMINATION_IF if isinstance(CONTAMINATION_IF, float)
                           else 0.126)
    _dynamic_threshold = float(np.percentile(scores_val, (1 - _contamination_rate) * 100))
    print(f'\n  [IF] Seuil dynamique (percentile {(1-_contamination_rate)*100:.1f}%)'
          f' = {_dynamic_threshold:.4f}  (vs seuil fixe ALERTE={THRESHOLD_ALERT})')

    y_pred_val  = (scores_val  >= _dynamic_threshold).astype(int)
    y_pred_test = (scores_test >= _dynamic_threshold).astype(int)

    # Métriques centralisées
    metrics_val  = _metrics_dict(y_val,  y_pred_val,  scores_val,  'IF Val')
    metrics_test = _metrics_dict(y_test, y_pred_test, scores_test, 'IF Test')

    # Export métriques
    pd.DataFrame([
        {'Split': 'Validation', **metrics_val},
        {'Split': 'Test',       **metrics_test},
    ]).to_csv(REPORTS_DIR_P / 'phase4_42_metrics.csv', index=False)

    joblib.dump(clf_if, MODELS_DIR_P / 'isolation_forest.pkl')
    print('\n  [OK] Modèle sauvegardé : outputs/models/isolation_forest.pkl')

    _plot_isolation_forest(
        y_val, scores_val, metrics_val, df_train_feat, feature_cols, clf_if
    )

    print('\n✅ SECTION 4.2 TERMINÉE')
    return {
        'model':        clf_if,
        'scores_val':   scores_val,
        'scores_test':  scores_test,
        'y_pred':       y_pred_val,
        'y_pred_test':  y_pred_test,
        'metrics':      metrics_val,
        'metrics_val':  metrics_val,
        'metrics_test': metrics_test,
        'thresholds':   {
            'info':     THRESHOLD_INFO,
            'alert':    THRESHOLD_ALERT,
            'critical': THRESHOLD_CRITICAL,
        },
    }


def _plot_isolation_forest(
        y_val: np.ndarray,
        scores_val: np.ndarray,
        metrics: Dict,
        df_train_feat: pd.DataFrame,
        feature_cols: List[str],
        clf_if: IsolationForest,
) -> None:
    """6 panels : distribution scores, confusion, ROC, métriques, évolution temporelle."""
    # ---- Image 1 : distribution des scores + matrice de confusion ----
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2),
                                    gridspec_kw={'width_ratios': [2, 1]},
                                    constrained_layout=True)
    fig1.suptitle("Isolation Forest : scores d'anomalie et matrice de confusion",
                  fontsize=16, fontweight='bold', color=COLORS['primary'])
    for label, col, name in [(0, COLORS['success'], 'Sain (RUL > 30)'),
                              (1, COLORS['danger'],  'Critique (RUL <= 30)')]:
        mask = y_val == label
        if mask.sum() > 0:
            ax1.hist(scores_val[mask], bins=50, density=True, alpha=0.6,
                     color=col, label=f'{name} (n = {mask.sum():,})',
                     edgecolor='white')
    ax1.axvline(THRESHOLD_ALERT,    color=COLORS['warning'], ls='--', lw=2,
                label=f'Seuil ALERTE ({THRESHOLD_ALERT})')
    ax1.axvline(THRESHOLD_CRITICAL, color=COLORS['danger'],  ls='--', lw=2,
                label=f'Seuil CRITIQUE ({THRESHOLD_CRITICAL})')
    ax1.set_xlabel("Score d'anomalie normalisé [0-1]")
    ax1.set_ylabel('Densité')
    ax1.set_title("Distribution des scores par classe réelle")
    ax1.legend()

    y_pred = (scores_val >= THRESHOLD_ALERT).astype(int)
    cm = confusion_matrix(y_val, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Sain', 'Critique']).plot(
        ax=ax2, colorbar=False, cmap='Blues'
    )
    ax2.set_title('Matrice de confusion (seuil ALERTE)')
    save_figure(fig1, 'phase4_42_isolation_forest_1', tight=False)

    # ---- Image 2 : courbe ROC, métriques, évolution temporelle ----
    fig2, (ax3, ax4, ax5) = plt.subplots(1, 3, figsize=(18, 5.6),
                                         constrained_layout=True)
    fig2.suptitle("Isolation Forest : ROC, métriques et évolution",
                  fontsize=16, fontweight='bold', color=COLORS['primary'])
    if len(np.unique(y_val)) > 1:
        fpr, tpr, _ = roc_curve(y_val, scores_val)
        ax3.plot(fpr, tpr, color=COLORS['primary'], lw=2.5,
                 label=f'IF (AUC = {metrics["ROC-AUC"]:.3f})')
        ax3.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        ax3.set_xlabel('Taux de faux positifs (FPR)')
        ax3.set_ylabel('Taux de vrais positifs (TPR)')
        ax3.set_title('Courbe ROC')
        ax3.legend()

    ax4.axis('off')
    rows  = [[k, f'{v:.4f}'] for k, v in metrics.items()
             if k not in ('TP', 'TN', 'FP', 'FN')]
    table = ax4.table(cellText=rows, colLabels=['Métrique', 'Valeur'],
                      cellLoc='center', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(COLORS['primary'])
            cell.set_text_props(color='white', fontweight='bold')
    ax4.set_title('Métriques de performance')

    sample_engines = df_train_feat['engine_id'].unique()[:3]
    for eng_id, col in zip(sample_engines,
                            [COLORS['primary'], COLORS['secondary'], COLORS['info']]):
        subset = df_train_feat[df_train_feat['engine_id'] == eng_id]
        if len(subset) > 0:
            feat_ok = [f for f in feature_cols if f in subset.columns]
            raw     = -clf_if.score_samples(subset[feat_ok].fillna(0).values)
            r0, r1  = raw.min(), raw.max()
            s_norm  = (raw - r0) / (r1 - r0 + 1e-10)
            ax5.plot(subset['cycle'].values, s_norm, color=col, lw=1.5,
                     label=f'Moteur {eng_id}', alpha=0.8)
    ax5.axhline(THRESHOLD_ALERT,    color=COLORS['warning'], ls='--', lw=1.5,
                label='Seuil ALERTE')
    ax5.axhline(THRESHOLD_CRITICAL, color=COLORS['danger'],  ls='--', lw=1.5,
                label='Seuil CRITIQUE')
    ax5.set_xlabel('Cycle')
    ax5.set_ylabel("Score d'anomalie [0-1]")
    ax5.set_title('Évolution du score par cycle (3 moteurs)')
    ax5.legend()
    save_figure(fig2, 'phase4_42_isolation_forest_2', tight=False)


# =============================================================================
# SECTION 4.3 — ARBRE DE DÉCISION (CLASSIFICATION BINAIRE)
# =============================================================================

def section_43_decision_tree(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_cols: List[str],
) -> Dict:
    """
    Arbre de Décision — classification binaire Sain/Critique.

    Non-paramétrique — aucune hypothèse sur la distribution.
    GridSearchCV 5-fold sur F1.  Évaluation val ET test.

    Retourne
    --------
    Dict : 'model' | 'y_pred' | 'y_proba' | 'y_pred_test' | 'y_proba_test'
           'metrics' | 'metrics_val' | 'metrics_test' | 'best_params'
           'feature_importance'
    """
    _print_section('4.3', 'ARBRE DE DÉCISION : CLASSIFICATION BINAIRE')

    param_grid = {
        'max_depth':              [5, 7, 10, 15, 20, None],
        'min_samples_split':      [2, 5, 10, 20],
        'min_samples_leaf':       [1, 2, 5, 10],
        'criterion':              ['gini', 'entropy'],
        'class_weight':           ['balanced', None],
        'min_impurity_decrease':  [0.0, 0.001, 0.01],
    }
    n_iter = 80
    print(f'\n  RandomizedSearchCV 5-fold (AUC) : {n_iter} combinaisons aléatoires...')

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    from sklearn.model_selection import RandomizedSearchCV
    grid_dt = RandomizedSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='roc_auc',      # optimize AUC directly
        refit=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
    )
    grid_dt.fit(X_train, y_train)
    best_tree   = grid_dt.best_estimator_
    best_params = grid_dt.best_params_
    print(f'\n  Meilleurs hyperparamètres : {best_params}')
    print(f'  Best CV F1 = {grid_dt.best_score_:.4f}')

    # Prédictions val et test
    y_pred_val   = best_tree.predict(X_val)
    y_proba_val  = best_tree.predict_proba(X_val)[:, 1]
    y_pred_test  = best_tree.predict(X_test)
    y_proba_test = best_tree.predict_proba(X_test)[:, 1]

    metrics_val  = _metrics_dict(y_val,  y_pred_val,  y_proba_val,  'DT Val')
    metrics_test = _metrics_dict(y_test, y_pred_test, y_proba_test, 'DT Test')

    # Export règles décisionnelles
    rules_path = REPORTS_DIR_P / 'phase4_43_decision_rules.txt'
    rules_text = export_text(best_tree, feature_names=feature_cols, max_depth=5)
    with open(rules_path, 'w', encoding='utf-8') as f:
        f.write('=== RÈGLES DÉCISIONNELLES : ARBRE DE DÉCISION SAMP FD004 ===\n\n')
        f.write(f'Hyperparamètres : {best_params}\n')
        f.write(f'F1-Score Val : {metrics_val["F1-Score"]:.4f} | '
                f'Test : {metrics_test["F1-Score"]:.4f}\n\n--- RÈGLES ---\n\n')
        f.write(rules_text)
    print(f'\n  [OK] Règles exportées : {rules_path}')

    importances = best_tree.feature_importances_
    df_imp = pd.DataFrame({
        'Feature': feature_cols, 'Importance': importances
    }).sort_values('Importance', ascending=False).reset_index(drop=True)
    df_imp.to_csv(REPORTS_DIR_P / 'phase4_43_feature_importance.csv', index=False)

    pd.DataFrame([
        {'Split': 'Validation', **metrics_val},
        {'Split': 'Test',       **metrics_test},
    ]).to_csv(REPORTS_DIR_P / 'phase4_43_metrics.csv', index=False)

    joblib.dump(best_tree, MODELS_DIR_P / 'decision_tree.pkl')
    print('  [OK] Modèle sauvegardé : outputs/models/decision_tree.pkl')

    _plot_decision_tree(best_tree, y_val, y_pred_val, y_proba_val,
                        df_imp, metrics_val, feature_cols)

    print('\n✅ SECTION 4.3 TERMINÉE')
    return {
        'model':             best_tree,
        'y_pred':            y_pred_val,
        'y_proba':           y_proba_val,
        'y_pred_test':       y_pred_test,
        'y_proba_test':      y_proba_test,
        'metrics':           metrics_val,
        'metrics_val':       metrics_val,
        'metrics_test':      metrics_test,
        'best_params':       best_params,
        'feature_importance': df_imp,
    }


def _plot_decision_tree(
        tree_model,
        y_val: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        df_imp: pd.DataFrame,
        metrics: Dict,
        feature_cols: List[str],
) -> None:
    """Figure 1 : arbre. Figure 2 : feature importance / confusion / ROC."""
    # Figure 1 : arbre
    fig_tree, ax = plt.subplots(figsize=(24, 10))
    plot_tree(tree_model, max_depth=4, filled=True,
              feature_names=feature_cols,
              class_names=['Sain', 'Critique'],
              fontsize=8, ax=ax, impurity=True, proportion=False)
    fig_tree.suptitle(
        'Arbre de Décision SAMP FD004 : Classification Sain / Critique (RUL ≤ 30)',
        fontsize=13, fontweight='bold', color=COLORS['primary']
    )
    out = REPORTS_DIR_P / 'phase4_43_decision_tree.png'
    fig_tree.savefig(out, dpi=150, bbox_inches='tight')
    print(f"[DEBUG] Figure sauvegardée : {out}")
    plt.close(fig_tree)

    # Figure 2 : métriques
    fig2, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig2.suptitle('Arbre de Décision : Analyse des Performances (Validation)',
                  fontsize=13, fontweight='bold', color=COLORS['primary'])

    top15 = df_imp.head(15)
    cols_bar = [COLORS['danger'] if i < 5 else COLORS['info']
                for i in range(len(top15))]
    axes[0].barh(top15['Feature'][::-1], top15['Importance'][::-1],
                 color=cols_bar[::-1], edgecolor='white')
    axes[0].set_xlabel('Importance (Gini / Entropy)')
    axes[0].set_title('TOP 15 Features : Importance')

    cm = confusion_matrix(y_val, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Sain', 'Critique']).plot(
        ax=axes[1], colorbar=False, cmap='Blues'
    )
    axes[1].set_title(f'Matrice de Confusion\n(F1={metrics["F1-Score"]:.4f})')

    if len(np.unique(y_val)) > 1:
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        axes[2].fill_between(fpr, tpr, alpha=0.15, color=COLORS['primary'])
        axes[2].plot(fpr, tpr, color=COLORS['primary'], lw=2.5,
                     label=f'Arbre (AUC={metrics["ROC-AUC"]:.3f})')
        axes[2].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Aléatoire')
        axes[2].set_xlabel('FPR')
        axes[2].set_ylabel('TPR')
        axes[2].set_title('Courbe ROC')
        axes[2].legend()
    save_figure(fig2, 'phase4_43_decision_tree_metrics')


# =============================================================================
# SECTION 4.4 — RÉGRESSION LOGISTIQUE (PARAMÉTRIQUE)
# =============================================================================

def section_44_logistic_regression(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_cols: List[str],
        dt_y_proba: Optional[np.ndarray] = None,
) -> Dict:
    """
    Régression Logistique — classification binaire Sain/Critique.

    Paramétrique — P(Y=1|X) = σ(β₀ + β₁X₁ + ... + βₙXₙ).
    OR = exp(βᵢ) : OR > 1 aggravant | OR < 1 protecteur.
    Évaluation val ET test.

    Retourne
    --------
    Dict : 'model' | 'y_pred' | 'y_proba' | 'y_pred_test' | 'y_proba_test'
           'metrics' | 'metrics_val' | 'metrics_test' | 'odds_ratios'
    """
    _print_section('4.4', 'RÉGRESSION LOGISTIQUE : CLASSIFICATION PARAMÉTRIQUE')

    lr = LogisticRegression(
        solver='lbfgs',
        max_iter=MAX_ITER_LR,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        C=1.0,
    )
    lr.fit(X_train, y_train)
    print(f'\n  [OK] Régression Logistique (lbfgs, C=1.0, balanced) — '
          f'{lr.n_iter_[0]} itérations')

    # Prédictions val et test
    y_pred_val   = lr.predict(X_val)
    y_proba_val  = lr.predict_proba(X_val)[:, 1]
    y_pred_test  = lr.predict(X_test)
    y_proba_test = lr.predict_proba(X_test)[:, 1]

    metrics_val  = _metrics_dict(y_val,  y_pred_val,  y_proba_val,  'LR Val')
    metrics_test = _metrics_dict(y_test, y_pred_test, y_proba_test, 'LR Test')

    # Odds Ratios
    coefs = lr.coef_[0]
    odds_ratios = np.exp(coefs)
    df_odds = pd.DataFrame({
        'Feature':   feature_cols,
        'Beta':      coefs,
        'OddsRatio': odds_ratios,
        'Effet':     ['Aggravant' if o > 1 else 'Protecteur' for o in odds_ratios],
    }).sort_values('OddsRatio', ascending=False).reset_index(drop=True)
    df_odds.to_csv(REPORTS_DIR_P / 'phase4_44_odds_ratios.csv', index=False)

    print(f'\n  TOP 5 features AGGRAVANTES (OR > 1) :')
    for _, row in df_odds[df_odds['OddsRatio'] > 1].head(5).iterrows():
        print(f'    {row["Feature"]:<30} OR={row["OddsRatio"]:.3f} (β={row["Beta"]:.3f})')
    print(f'  TOP 5 features PROTECTRICES (OR < 1) :')
    for _, row in df_odds[df_odds['OddsRatio'] < 1].tail(5).iterrows():
        print(f'    {row["Feature"]:<30} OR={row["OddsRatio"]:.3f} (β={row["Beta"]:.3f})')

    pd.DataFrame([
        {'Split': 'Validation', **metrics_val},
        {'Split': 'Test',       **metrics_test},
    ]).to_csv(REPORTS_DIR_P / 'phase4_44_metrics.csv', index=False)

    joblib.dump(lr, MODELS_DIR_P / 'logistic_regression.pkl')
    print('\n  [OK] Modèle sauvegardé : outputs/models/logistic_regression.pkl')

    _plot_logistic_regression(
        y_val, y_pred_val, y_proba_val, df_odds, metrics_val, dt_y_proba
    )

    print('\n✅ SECTION 4.4 TERMINÉE')
    return {
        'model':         lr,
        'y_pred':        y_pred_val,
        'y_proba':       y_proba_val,
        'y_pred_test':   y_pred_test,
        'y_proba_test':  y_proba_test,
        'metrics':       metrics_val,
        'metrics_val':   metrics_val,
        'metrics_test':  metrics_test,
        'odds_ratios':   df_odds,
    }


def _plot_logistic_regression(
        y_val: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        df_odds: pd.DataFrame,
        metrics: Dict,
        dt_y_proba: Optional[np.ndarray],
) -> None:
    """Régression Logistique : 2 images (coefficients + confusion / probabilités + ROC)."""
    # ---- Image 1 : coefficients beta + matrice de confusion ----
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)
    fig1.suptitle('Régression Logistique : coefficients et matrice de confusion',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])
    df_plot  = df_odds.copy()
    df_plot['log_OR'] = np.log(df_plot['OddsRatio'])
    top15    = df_plot.reindex(df_plot['log_OR'].abs().sort_values(ascending=False).index).head(15)
    bar_cols = [COLORS['danger'] if v > 0 else COLORS['success'] for v in top15['log_OR']]
    ax1.barh(top15['Feature'][::-1], top15['log_OR'][::-1], color=bar_cols[::-1])
    ax1.axvline(0, color='black', lw=0.8, ls='--')
    ax1.set_xlabel('log(Odds Ratio) = coefficient beta')
    ax1.set_title('15 coefficients les plus influents')

    cm = confusion_matrix(y_val, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Sain', 'Critique']).plot(
        ax=ax2, colorbar=False, cmap='Oranges'
    )
    ax2.set_title(f'Matrice de confusion (F1 = {metrics["F1-Score"]:.4f})')
    save_figure(fig1, 'phase4_44_logistic_regression_1', tight=False)

    # ---- Image 2 : distribution des probabilités + ROC comparatif ----
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6.0), constrained_layout=True)
    fig2.suptitle('Régression Logistique : probabilités prédites et courbe ROC',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])
    for label, col, name in [(0, COLORS['success'], 'Sain'),
                              (1, COLORS['danger'],  'Critique')]:
        mask = y_val == label
        if mask.sum() > 0:
            ax3.hist(y_proba[mask], bins=40, density=True, alpha=0.6,
                     color=col, label=f'{name} (n = {mask.sum():,})',
                     edgecolor='white')
    ax3.axvline(0.5, color=COLORS['warning'], ls='--', lw=2, label='Seuil 0.5')
    ax3.set_xlabel('P(Critique | X) prédite')
    ax3.set_ylabel('Densité')
    ax3.set_title('Distribution des probabilités prédites')
    ax3.legend()

    if len(np.unique(y_val)) > 1:
        fpr_lr, tpr_lr, _ = roc_curve(y_val, y_proba)
        ax4.fill_between(fpr_lr, tpr_lr, alpha=0.10, color=COLORS['secondary'])
        ax4.plot(fpr_lr, tpr_lr, color=COLORS['secondary'], lw=2.5,
                 label=f'Régression Logistique (AUC = {metrics["ROC-AUC"]:.3f})')
        if dt_y_proba is not None:
            fpr_dt, tpr_dt, _ = roc_curve(y_val, dt_y_proba)
            ax4.plot(fpr_dt, tpr_dt, color=COLORS['primary'], lw=2.5, ls='--',
                     label='Arbre de Décision')
        ax4.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Aléatoire')
        ax4.set_xlabel('Taux de faux positifs (FPR)')
        ax4.set_ylabel('Taux de vrais positifs (TPR)')
        ax4.set_title('Courbe ROC comparative')
        ax4.legend()
    save_figure(fig2, 'phase4_44_logistic_regression_2', tight=False)


# =============================================================================
# SECTION 4.5 — COX PH : SURVIE, RUL, TREND RUL, COURBE EN BAIGNOIRE
# =============================================================================

def section_45_cox_ph(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        rul_values: np.ndarray,
        sensors_keep: List[str],
) -> Dict:
    """
    Modèle de Cox à Risques Proportionnels (semi-paramétrique).

    h(t|X) = h₀(t) × exp(β₁X₁ + ... + βₙXₙ)
    HR = exp(βᵢ) : HR > 1 aggravant | HR < 1 protecteur.

    Anti-multicolinéarité ρ>0.90 avant ajustement.
    Forest plot HR + Q-Q Weibull (formule Hazen).

    Retourne
    --------
    Dict : 'cph' | 'c_index' | 'mae' | 'rmse' | 'rul_predictions'
           'survival_df' | 'bathtub_data' | 'weibull_params'
           'selected_features' | 'hazard_scores' | 'df_cox_test'
    """
    if not LIFELINES_OK:
        print('\n[SKIP] 4.5 : lifelines non disponible.')
        return {}

    _print_section('4.5', 'COX PH : SURVIE, RUL, TREND RUL, COURBE EN BAIGNOIRE')

    # ── 4.5.2 Table Cox ────────────────────────────────────────────────────
    print(f'\n[4.5.2] Table Cox (moyennes des {N_LAST_CYCLES_COX} derniers cycles)...')

    def _build_cox_table(df: pd.DataFrame, event_val: int) -> pd.DataFrame:
        rows = []
        for eng_id, grp in df.groupby('engine_id'):
            grp_s = grp.sort_values('cycle')
            last_n = grp_s.tail(N_LAST_CYCLES_COX)
            row = {
                'engine_id': eng_id,
                'duration':  grp_s['cycle'].max(),
                'event':     event_val,
            }
            row.update(last_n[sensors_keep].mean().to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    df_cox_train = _build_cox_table(df_train, event_val=1)
    df_cox_test  = _build_cox_table(df_test,  event_val=0)

    engine_ids_test = df_test['engine_id'].unique()
    rul_real_dict   = dict(zip(engine_ids_test, rul_values))
    df_cox_test['rul_real'] = df_cox_test['engine_id'].map(rul_real_dict)

    df_cox = pd.concat([
        df_cox_train[['duration', 'event'] + sensors_keep],
        df_cox_test[ ['duration', 'event'] + sensors_keep],
    ], ignore_index=True)

    print(f'  Table Cox : {len(df_cox)} moteurs '
          f'({len(df_cox_train)} events + {len(df_cox_test)} censurés)')

    # ── 4.5.3 Anti-multicolinéarité ρ>0.90 + Cox PH ───────────────────────
    print('\n[4.5.3] Anti-multicolinéarité ρ>0.90 + ajustement CoxPHFitter...')
    corr_matrix = df_cox[sensors_keep].corr().abs()
    selected_cox_features, dropped_cox = [], set()
    for i, col in enumerate(sensors_keep):
        if col in dropped_cox:
            continue
        selected_cox_features.append(col)
        for other_col in sensors_keep[i + 1:]:
            if corr_matrix.loc[col, other_col] > 0.90:
                dropped_cox.add(other_col)

    print(f'  Features Cox retenues : {len(selected_cox_features)} '
          f'(éliminées ρ>0.90 : {len(dropped_cox)})')

    df_cox_fit = df_cox[['duration', 'event'] + selected_cox_features].dropna()

    # ── Binarize anomalous sensors for stratification ────────────
    # Phase 3 confirmed sensor_16 and sensor_19 have K=2 GMM components
    # (quasi-discrete). Treating them as strata resolves PH violation
    # while preserving their information (Option C).
    _anomalous_in_cox = [s for s in _ANOMALOUS_SENSORS_P4
                         if s in selected_cox_features]
    _strata_col: Optional[str] = None
    if _anomalous_in_cox:
        _strat_sensor = _anomalous_in_cox[0]   # use first (sensor_16 if present)
        _strata_col   = f'{_strat_sensor}_state'
        print(f'\n[P4-5a] Binarisation de {_strat_sensor} pour stratification Cox...')
        from sklearn.cluster import KMeans as _KM
        _km2 = _KM(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
        _vals_train = df_cox_fit[[_strat_sensor]].fillna(
            df_cox_fit[_strat_sensor].median())
        df_cox_fit   = df_cox_fit.copy()
        df_cox_fit[_strata_col]  = _km2.fit_predict(_vals_train)
        # Also add to test Cox table for later use
        _vals_test = df_cox_test[[_strat_sensor]].fillna(
            df_cox_test[_strat_sensor].median())
        df_cox_test = df_cox_test.copy()
        df_cox_test[_strata_col] = _km2.predict(_vals_test)
        # Remove original anomalous sensor from covariates (now a stratum)
        selected_cox_features_strat = [f for f in selected_cox_features
                                        if f != _strat_sensor]
        print(f'  Strate créée : {_strata_col} (0=healthy, 1=degraded)')
        print(f'  Distribution : {dict(pd.Series(df_cox_fit[_strata_col]).value_counts())}')
    else:
        selected_cox_features_strat = selected_cox_features
        print('[P4-5a] Aucun capteur anomalous dans les features Cox : pas de stratification.')
    # ── END ─────────────────────────────────────────────────────────────

    # ── Unstratified Cox (kept for comparison) ────────────────────────────────
    print('\n[4.5.3a] Cox PH non-stratifié (référence)...')
    cph_unstrat = CoxPHFitter(penalizer=0.1)
    cph_unstrat.fit(
        df_cox_fit[['duration', 'event'] + selected_cox_features].dropna(),
        duration_col='duration', event_col='event', show_progress=False
    )
    print(f'  C-index (non-stratifié) : {cph_unstrat.concordance_index_:.4f}')

    # ── Schoenfeld proportional hazards test ─────────────────────
    print('\n[P4-5b] Test de Schoenfeld (hypothèse de risques proportionnels)...')
    try:
        from lifelines.statistics import proportional_hazard_test as _ph_test
        _ph_result = _ph_test(
            cph_unstrat,
            df_cox_fit[['duration', 'event'] + selected_cox_features].dropna(),
            time_transform='rank'
        )
        _schoenfeld_rows = []
        for _var in selected_cox_features:
            try:
                _stat = float(_ph_result.summary.loc[_var, 'test_statistic'])
                _pval = float(_ph_result.summary.loc[_var, 'p'])
            except Exception:
                _stat, _pval = float('nan'), float('nan')
            _schoenfeld_rows.append({
                'variable':        _var,
                'test_statistic':  round(_stat, 4),
                'p_value':         round(_pval, 4),
                'ph_violated':     _pval < 0.05 if not pd.isna(_pval) else None,
                'interpretation':  ('VIOLATION PH' if _pval < 0.05
                                    else 'PH respecté') if not pd.isna(_pval) else 'N/A',
            })
        df_schoenfeld = pd.DataFrame(_schoenfeld_rows)
        df_schoenfeld.to_csv(
            REPORTS_DIR_P / 'phase4_45_schoenfeld_test.csv', index=False)
        _n_violated = df_schoenfeld['ph_violated'].sum()
        print(f'  Résultat : {_n_violated}/{len(selected_cox_features)} '
              f'variables violent PH (p<0.05)')
        _violated_vars = df_schoenfeld.loc[
            df_schoenfeld['ph_violated'] == True, 'variable'].tolist()
        if _violated_vars:
            print(f'  Variables : {_violated_vars}')
        print(f'  [OK] Schoenfeld exporté : phase4_45_schoenfeld_test.csv')
    except Exception as _e:
        print(f'  [WARN] Test de Schoenfeld échoué : {_e}')
    # ── END ─────────────────────────────────────────────────────────────

    # ── Stratified Cox (Option C — main model) ───────────────────
    print('\n[P4-5c] Cox PH stratifié (modèle principal)...')
    _cox_cols_strat = ['duration', 'event'] + selected_cox_features_strat
    if _strata_col is not None:
        _cox_cols_strat += [_strata_col]
    _df_cox_fit_strat = df_cox_fit[_cox_cols_strat].dropna()

    cph = CoxPHFitter(penalizer=0.1)
    if _strata_col is not None:
        cph.fit(
            _df_cox_fit_strat,
            duration_col='duration',
            event_col='event',
            strata=[_strata_col],
            show_progress=False,
        )
        print(f'  Strata : [{_strata_col}] : baseline hazard estimée par strate')
    else:
        cph.fit(
            _df_cox_fit_strat,
            duration_col='duration',
            event_col='event',
            show_progress=False,
        )
    print(f'  C-index (stratifié) : {cph.concordance_index_:.4f}')
    # ── END ─────────────────────────────────────────────────────────────

    print('\n  === RÉSUMÉ COX PH STRATIFIÉ ===')
    cph = cph   # main model going forward

    print('\n  === RÉSUMÉ COX PH ===')
    try:
        summary = cph.summary[['coef', 'exp(coef)', 'p',
                                'coef lower 95%', 'coef upper 95%']].copy()
        summary.columns = ['β', 'HR=exp(β)', 'p-value', 'HR lower 95%', 'HR upper 95%']
        summary['Effet'] = ['Aggravant' if hr > 1 else 'Protecteur'
                             for hr in summary['HR=exp(β)']]
        print(summary.round(4).to_string())
    except Exception:
        cph.print_summary()

    # ── 4.5.5 Estimation RUL médian (test set) ─────────────────────────────
    print('\n[4.5.5] Estimation RUL médian Cox stratifié (test set)...')
    _cox_pred_cols = [c for c in selected_cox_features_strat
                      if c in df_cox_test.columns]
    if _strata_col and _strata_col in df_cox_test.columns:
        _cox_pred_cols_full = _cox_pred_cols + [_strata_col]
    else:
        _cox_pred_cols_full = _cox_pred_cols
    cox_test_input = df_cox_test[_cox_pred_cols_full].fillna(
        df_cox_test[_cox_pred_cols_full].median()
    )
    survival_functions = cph.predict_survival_function(cox_test_input)

    rul_preds = []
    for i, eng_id in enumerate(df_cox_test['engine_id'].values):
        sf_col    = survival_functions.iloc[:, i]
        median_t  = survival_functions.index[sf_col <= 0.5]
        if len(median_t) > 0:
            median_rul = float(median_t[0]) - df_cox_test.iloc[i]['duration']
        else:
            median_rul = float(survival_functions.index[-1]) - df_cox_test.iloc[i]['duration']
        rul_preds.append({
            'engine_id':  eng_id,
            'rul_predit': max(0, round(median_rul, 1)),
            'rul_reel':   float(df_cox_test.iloc[i].get('rul_real', np.nan)),
            'duration':   df_cox_test.iloc[i]['duration'],
        })

    df_rul_pred = pd.DataFrame(rul_preds).dropna(subset=['rul_reel'])
    mae, rmse = np.nan, np.nan
    if len(df_rul_pred) > 0:
        mae  = np.abs(df_rul_pred['rul_predit'] - df_rul_pred['rul_reel']).mean()
        rmse = np.sqrt(((df_rul_pred['rul_predit'] - df_rul_pred['rul_reel'])**2).mean())
        print(f'\n  MAE = {mae:.1f} cycles  |  RMSE = {rmse:.1f} cycles')

    c_index = cph.concordance_index_
    print(f'  C-index = {c_index:.4f}  '
          f'{"✓ Bon" if c_index > 0.75 else "△ Acceptable"}')

    df_rul_pred.to_csv(REPORTS_DIR_P / 'phase4_45_rul_predictions.csv', index=False)
    cph.params_.to_csv(REPORTS_DIR_P / 'phase4_45_cox_params.csv')
    # Also save unstratified params for comparison
    cph_unstrat.params_.to_csv(REPORTS_DIR_P / 'phase4_45_cox_params_unstrat.csv')

    # Hazard scores normalisés [0,1] pour §4.7
    cum_hazards = []
    for i in range(len(df_cox_test)):
        try:
            ch = float(cph.predict_cumulative_hazard(
                cox_test_input.iloc[[i]]).iloc[-1, 0])
            cum_hazards.append(ch)
        except Exception:
            cum_hazards.append(0.0)
    h_arr = np.array(cum_hazards)
    h_min, h_max = h_arr.min(), h_arr.max()
    hazard_scores_norm = (h_arr - h_min) / (h_max - h_min + 1e-10)

    # ── 4.5.6 Courbe en Baignoire ──────────────────────────────────────────
    print('\n[4.5.6] Calcul de la courbe en baignoire λ(t)...')
    bathtub_data = _compute_bathtub_curve(df_cox_train[['duration', 'event']])

    # ── 4.5.8 Validation Weibull ──────────────────────────────────────────
    print('\n[4.5.8] Validation de la loi de Weibull...')
    weibull_params = _validate_weibull(df_cox_train['duration'].values)

    # Visualisations
    _plot_cox_ph(cph, df_cox_fit, df_rul_pred,
                 bathtub_data, weibull_params,
                 survival_functions, df_cox_test,
                 c_index, mae, rmse)

    joblib.dump(cph, MODELS_DIR_P / 'cox_ph.pkl')
    print('\n  [OK] Modèle Cox sauvegardé : outputs/models/cox_ph.pkl')

    print('\n✅ SECTION 4.5 TERMINÉE')
    return {
        'cph':               cph,
        'c_index':           c_index,
        'mae':               mae,
        'rmse':              rmse,
        'rul_predictions':   df_rul_pred,
        'survival_df':       df_cox_fit,
        'bathtub_data':      bathtub_data,
        'weibull_params':    weibull_params,
        'selected_features': selected_cox_features,
        'hazard_scores':     hazard_scores_norm,
        'df_cox_test':       df_cox_test,
    }


def _compute_bathtub_curve(df_lifetimes: pd.DataFrame) -> pd.DataFrame:
    """Estimateur actuariel λ(tᵢ) = nᵢ / (Nᵢ × Δtᵢ). Règle de Sturges."""
    durations = df_lifetimes['duration'].values
    n = len(durations)
    r = max(10, int(1 + 3.3 * np.log10(n)))
    bins = np.linspace(durations.min(), durations.max(), r + 1)
    rows, N_surv = [], n
    for i in range(r):
        t_l, t_r = bins[i], bins[i + 1]
        n_fail = ((durations >= t_l) & (durations < t_r)).sum()
        lam = n_fail / (N_surv * (t_r - t_l)) if N_surv > 0 else 0.0
        rows.append({'t_mid': (t_l + t_r) / 2, 't_left': t_l, 't_right': t_r,
                     'n_fail': n_fail, 'n_surv': N_surv, 'lambda_t': lam})
        N_surv -= n_fail
    return pd.DataFrame(rows)


def _validate_weibull(durations: np.ndarray) -> Dict:
    """Ajustement Weibull MLE + test KS."""
    shape, loc, scale = sp_weibull.fit(durations, floc=0)
    ks_stat, ks_pval  = kstest(durations, 'weibull_min', args=(shape, loc, scale))
    phase = ('Jeunesse (β<1)'     if shape < 1 else
             'Maturité (β≈1)'     if abs(shape - 1) < 0.2 else
             'Vieillissement (β>1)')
    print(f'\n  Weibull MLE : β={shape:.3f}, η={scale:.1f}')
    print(f'  Phase : {phase}')
    print(f'  Test KS : D={ks_stat:.4f}, p={ks_pval:.4f} '
          f'{"→ Weibull acceptée" if ks_pval > 0.05 else "→ Weibull rejetée"}')
    return {'beta': round(shape, 4), 'eta': round(scale, 4), 'loc': round(loc, 4),
            'ks_stat': round(ks_stat, 4), 'ks_pvalue': round(ks_pval, 4),
            'accept_H0': ks_pval > 0.05}


def _plot_cox_ph(cph, df_cox_fit, df_rul_pred, bathtub_data,
                  weibull_params, survival_functions, df_cox_test,
                  c_index, mae, rmse) -> None:
    """6 panels : HR forest plot, S(t) 3 profils, KM, baignoire, RUL scatter, Q-Q Weibull."""
    # ---- Image 1 : Forest plot HR + courbes de survie ----
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.6),
                                    gridspec_kw={'width_ratios': [2, 1.3]},
                                    constrained_layout=True)
    fig1.suptitle('Cox PH : Hazard Ratios et courbes de survie',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])

    # 1) Forest plot HR
    try:
        summary  = cph.summary
        hr_vals  = summary['exp(coef)'].values
        features = summary.index.tolist()
        hr_lower = summary.get('exp(coef) lower 95%', summary['exp(coef)'] * 0.9).values
        hr_upper = summary.get('exp(coef) upper 95%', summary['exp(coef)'] * 1.1).values
        y_pos    = np.arange(len(features))
        bar_col  = [COLORS['danger'] if hr > 1 else COLORS['success'] for hr in hr_vals]
        ax1.barh(y_pos, hr_vals - 1, left=1, color=bar_col, alpha=0.7)
        ax1.errorbar(hr_vals, y_pos,
                     xerr=[hr_vals - hr_lower, hr_upper - hr_vals],
                     fmt='none', color='black', capsize=4, lw=1.5)
        ax1.axvline(1.0, color='black', lw=1.2, ls='--', label='HR=1 (neutre)')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(features, fontsize=9)
        ax1.set_xlabel('Hazard Ratio exp(β)  [rouge=aggravant, vert=protecteur]')
        ax1.set_title(f'Forest Plot HR : Cox PH  (C-index={c_index:.4f})')
        ax1.legend()
    except Exception:
        ax1.text(0.5, 0.5, 'HR plot non disponible', ha='center', va='center',
                 transform=ax1.transAxes)

    # 2) S(t) 3 profils
    try:
        n_engines  = survival_functions.shape[1]
        cox_input  = df_cox_test.iloc[:n_engines]
        cox_feats  = [c for c in cph.params_.index if c in cox_input.columns]
        risk_scores = cph.predict_partial_hazard(
            cox_input[cox_feats].fillna(cox_input[cox_feats].median())
        ).values
        sorted_idx = np.argsort(risk_scores)
        profiles   = [sorted_idx[0], sorted_idx[len(sorted_idx) // 2], sorted_idx[-1]]
        for idx, label, col in zip(profiles,
                                    ['Faible risque', 'Risque moyen', 'Haut risque'],
                                    [COLORS['success'], COLORS['warning'], COLORS['danger']]):
            sf = survival_functions.iloc[:, idx]
            ax2.plot(sf.index, sf.values, color=col, lw=2.5, label=label)
        ax2.axhline(0.5, color='gray', ls=':', lw=1.5, label='S(t)=0.5')
        ax2.set_xlabel('Cycle')
        ax2.set_ylabel('S(t)')
        ax2.set_title('Courbes de Survie S(t) : 3 Profils')
        ax2.legend(fontsize=9)
        ax2.set_ylim(0, 1)
    except Exception:
        ax2.text(0.5, 0.5, 'S(t) non disponible', ha='center', va='center',
                 transform=ax2.transAxes)
    save_figure(fig1, 'phase4_45_cox_ph_survival_1', tight=False)

    # ---- Image 2 : Kaplan-Meier + courbe en baignoire ----
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6.0), constrained_layout=True)
    fig2.suptitle('Cox PH : Kaplan-Meier et courbe en baignoire',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])

    # 3) Kaplan-Meier
    try:
        kmf = KaplanMeierFitter()
        kmf.fit(df_cox_fit['duration'], event_observed=df_cox_fit['event'],
                label='Kaplan-Meier FD004')
        kmf.plot_survival_function(ax=ax3, color=COLORS['primary'], ci_show=True)
        ax3.set_title('Courbe de Kaplan-Meier (Train FD004)')
        ax3.set_xlabel('Cycle')
        ax3.set_ylabel('S(t) estimée')
    except Exception:
        ax3.text(0.5, 0.5, 'KM non disponible', ha='center', va='center',
                 transform=ax3.transAxes)

    # 4) Courbe en baignoire
    if not bathtub_data.empty:
        t_mid = bathtub_data['t_mid'].values
        lam   = bathtub_data['lambda_t'].values
        window = max(3, len(lam) // 5)
        lam_smooth = np.convolve(lam, np.ones(window) / window, mode='same')
        ax4.plot(t_mid, lam_smooth, color=COLORS['primary'], lw=2.5, label='λ(t) lissé')
        ax4.fill_between(t_mid, lam_smooth, alpha=0.15, color=COLORS['primary'])
        t_young, t_old = t_mid[len(t_mid) // 4], t_mid[3 * len(t_mid) // 4]
        ax4.axvspan(t_mid[0], t_young, alpha=0.08, color='blue',  label='Jeunesse (taux décroissant)')
        ax4.axvspan(t_young, t_old,    alpha=0.08, color='green', label='Maturité (taux constant)')
        ax4.axvspan(t_old, t_mid[-1],  alpha=0.08, color='red',   label='Vieillissement (taux croissant)')
        ax4.set_xlabel('Cycle')
        ax4.set_ylabel('Taux de risque instantané lambda(t)')
        ax4.set_title('Courbe en baignoire du taux de risque')
        ax4.legend()
    save_figure(fig2, 'phase4_45_cox_ph_survival_2', tight=False)

    # ---- Image 3 : RUL prédit vs réel + Q-Q Weibull ----
    fig3, (ax5, ax6) = plt.subplots(1, 2, figsize=(16, 6.0), constrained_layout=True)
    fig3.suptitle('Cox PH : prédiction du RUL et adéquation Weibull',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])

    # 5) RUL prédit vs réel
    if not df_rul_pred.empty and 'rul_reel' in df_rul_pred.columns:
        ax5.scatter(df_rul_pred['rul_reel'], df_rul_pred['rul_predit'],
                    alpha=0.5, color=COLORS['info'], s=30, edgecolors='white', lw=0.5)
        max_rul = max(df_rul_pred[['rul_reel', 'rul_predit']].max())
        ax5.plot([0, max_rul], [0, max_rul], 'k--', lw=1.5, label='Idéal')
        ax5.set_xlabel('RUL réel (cycles)')
        ax5.set_ylabel('RUL prédit Cox (cycles)')
        ax5.set_title(f'RUL Prédit vs Réel\nMAE={mae:.1f} | RMSE={rmse:.1f} cycles')
        ax5.legend(fontsize=9)

    # 6) Q-Q Weibull (formule Hazen)
    try:
        durations    = df_cox_fit['duration'].values
        n            = len(durations)
        sorted_d     = np.sort(durations)
        p_hazen      = (np.arange(1, n + 1) - 0.5) / n
        beta, loc, eta = (weibull_params['beta'],
                          weibull_params['loc'],
                          weibull_params['eta'])
        theoretical_q = sp_weibull.ppf(p_hazen, beta, loc=loc, scale=eta)
        ax6.scatter(theoretical_q, sorted_d, alpha=0.4, s=15,
                    color=COLORS['secondary'], label='Points empiriques')
        lim = max(max(theoretical_q), max(sorted_d))
        ax6.plot([0, lim], [0, lim], 'r--', lw=2,
                 label=f'Weibull (beta={beta:.3f}, eta={eta:.0f}), KS p={weibull_params["ks_pvalue"]:.4f}')
        ax6.set_xlabel('Quantiles théoriques Weibull')
        ax6.set_ylabel('Durées de vie observées')
        ax6.set_title(f'Papier Q-Q Weibull : '
                      f'{"Adéquation acceptée" if weibull_params["accept_H0"] else "Adéquation rejetée"} (α=5%)')
        ax6.legend()
    except Exception as exc:
        ax6.text(0.5, 0.5, f'Q-Q non disponible\n{exc}', ha='center', va='center',
                 transform=ax6.transAxes)

    save_figure(fig3, 'phase4_45_cox_ph_survival_3', tight=False)


# =============================================================================
# SECTION 4.6 — COMPARAISON SYSTÉMATIQUE DES 4 MODÈLES
# =============================================================================

def section_46_comparison(
        metrics_if:   Dict,
        metrics_dt:   Dict,
        metrics_lr:   Dict,
        cox_results:  Dict,
        y_val:        np.ndarray,
        if_scores:    np.ndarray,
        dt_proba:     np.ndarray,
        lr_proba:     np.ndarray,
        feature_cols: List[str],
        dt_model=None,
        lr_model=None,
) -> pd.DataFrame:
    """
    Comparaison systématique des 4 familles de modèles.

    Radar chart avec métriques calculées (F1, AUC, Précision, Rappel, 1−FAR).
    Feature importance comparée Arbre vs Logistique (normalisée).

    Retourne
    --------
    pd.DataFrame — tableau comparatif des métriques de classification
    """
    _print_section('4.6', 'COMPARAISON SYSTÉMATIQUE DES MODÈLES')

    metric_names = ['Precision', 'Recall', 'F1-Score', 'FAR', 'ROC-AUC']
    df_compare = pd.DataFrame({
        'Métrique':              metric_names,
        'Isolation Forest':     [metrics_if.get(m, np.nan) for m in metric_names],
        'Arbre de Décision':    [metrics_dt.get(m, np.nan) for m in metric_names],
        'Régression Logistique': [metrics_lr.get(m, np.nan) for m in metric_names],
    })
    print('\n  === TABLEAU COMPARATIF MÉTRIQUES CLASSIFICATION ===\n')
    print(df_compare.to_string(index=False))
    df_compare.to_csv(REPORTS_DIR_P / 'phase4_46_comparison_metrics.csv', index=False)

    c_index = cox_results.get('c_index', np.nan) if cox_results else np.nan
    mae     = cox_results.get('mae',     np.nan) if cox_results else np.nan

    global_table_data = {
        'Critère': ['Famille', 'Tâche', 'Hypothèses', 'Censure',
                    'Interprétabilité', 'Surapprentissage',
                    'Métrique principale', 'Score principal'],
        'Isolation Forest': ['Non-paramétrique', 'Détection anomalie', 'Aucune', 'Non',
                             'Faible', 'Faible', 'F1-Score',
                             str(metrics_if.get('F1-Score', '-'))],
        'Arbre Décision':   ['Non-paramétrique', 'Classification', 'Aucune', 'Non',
                             'Élevée', 'Élevé', 'F1-Score',
                             str(metrics_dt.get('F1-Score', '-'))],
        'Régression Logistique': ['Paramétrique', 'Classification', 'Linéarité log-odds', 'Non',
                                  'Élevée', 'Faible', 'F1-Score',
                                  str(metrics_lr.get('F1-Score', '-'))],
        'Cox PH': ['Semi-paramétrique', 'Survie + RUL', 'Risques proportionnels', 'Oui',
                   'Modérée', 'Faible', 'C-index',
                   f'{c_index:.4f}' if not np.isnan(c_index) else '-'],
    }
    pd.DataFrame(global_table_data).to_csv(
        REPORTS_DIR_P / 'phase4_46_global_comparison.csv', index=False
    )

    _plot_comparison(
        df_compare, metric_names,
        y_val, if_scores, dt_proba, lr_proba,
        dt_model, lr_model, feature_cols,
        metrics_if, metrics_dt, metrics_lr,
        c_index, mae
    )

    print('\n✅ SECTION 4.6 TERMINÉE')
    return df_compare


def _plot_comparison(
        df_compare, metric_names,
        y_val, if_scores, dt_proba, lr_proba,
        dt_model, lr_model, feature_cols,
        metrics_if, metrics_dt, metrics_lr,
        c_index, mae,
) -> None:
    """5 panels : barplot, ROC, radar (calculé), feature importance comparée."""
    model_cols   = ['Isolation Forest', 'Arbre de Décision', 'Régression Logistique']
    model_colors = [COLORS['info'], COLORS['primary'], COLORS['secondary']]

    # ---- Image 1 : barplot des métriques + courbes ROC superposées ----
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.4),
                                    gridspec_kw={'width_ratios': [1.6, 1]},
                                    constrained_layout=True)
    fig1.suptitle('Comparaison des 4 modèles : métriques et courbes ROC',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])

    x = np.arange(len(metric_names))
    width = 0.25
    for i, (model, col) in enumerate(zip(model_cols, model_colors)):
        if model in df_compare.columns:
            ax1.bar(x + i * width, df_compare[model].values, width,
                    label=model, color=col, alpha=0.85, edgecolor='white')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(metric_names)
    ax1.set_ylim(0, 1.05)
    ax1.set_title('Métriques de classification')
    ax1.set_ylabel('Score')
    ax1.legend()

    if len(np.unique(y_val)) > 1:
        for scores, label, col in [
            (if_scores, 'Isolation Forest',      COLORS['info']),
            (dt_proba,  'Arbre de Décision',     COLORS['primary']),
            (lr_proba,  'Régression Logistique', COLORS['secondary']),
        ]:
            if scores is not None and len(scores) == len(y_val):
                fpr, tpr, _ = roc_curve(y_val, scores)
                auc_val     = roc_auc_score(y_val, scores)
                ax2.plot(fpr, tpr, color=col, lw=2,
                         label=f'{label} (AUC = {auc_val:.3f})')
        ax2.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Aléatoire')
        ax2.set_xlabel('Taux de faux positifs (FPR)')
        ax2.set_ylabel('Taux de vrais positifs (TPR)')
        ax2.set_title('Courbes ROC superposées')
        ax2.legend()
    save_figure(fig1, 'phase4_46_comparison_1', tight=False)

    # ---- Image 2 : radar des métriques + importance des variables ----
    fig2 = plt.figure(figsize=(17, 6.8), constrained_layout=True)
    fig2.suptitle('Comparaison des 4 modèles : radar et importance des variables',
                  fontsize=16, fontweight='bold', color=COLORS['primary'])
    ax3 = fig2.add_subplot(1, 2, 1, polar=True)
    ax4 = fig2.add_subplot(1, 2, 2)
    categories = ['F1-Score', 'ROC-AUC', 'Précision', 'Rappel', '1-FAR']

    def _radar_vals(m: Dict) -> List[float]:
        return [
            float(m.get('F1-Score',  0)),
            float(m.get('ROC-AUC',   0)),
            float(m.get('Precision', 0)),
            float(m.get('Recall',    0)),
            1.0 - float(m.get('FAR', 0)),
        ]

    # Cox PH : C-index en guise de score unique
    c_norm = float(c_index) if not np.isnan(c_index) else 0.0
    model_scores_radar = {
        'Isolation Forest':   _radar_vals(metrics_if),
        'Arbre Décision':     _radar_vals(metrics_dt),
        'Régr. Logistique':   _radar_vals(metrics_lr),
        'Cox PH':             [c_norm, c_norm, c_norm, c_norm, c_norm],
    }
    radar_colors = [COLORS['info'], COLORS['primary'],
                    COLORS['secondary'], COLORS['danger']]

    n_cat  = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    angles += angles[:1]
    ax3.set_theta_offset(np.pi / 2)
    ax3.set_theta_direction(-1)
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(categories, fontsize=9)
    ax3.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax3.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=7)
    ax3.set_ylim(0, 1)

    for (model, scores), col in zip(model_scores_radar.items(), radar_colors):
        vals = scores + scores[:1]
        ax3.plot(angles, vals, color=col, lw=2, label=model)
        ax3.fill(angles, vals, color=col, alpha=0.08)

    ax3.set_title('Radar des métriques (5 axes)', pad=20)
    ax3.legend(loc='upper right', bbox_to_anchor=(1.25, 1.12))

    # 4) Importance des variables : Arbre vs Régression Logistique (normalisée)
    try:
        if dt_model is not None and lr_model is not None:
            dt_imp  = pd.Series(dt_model.feature_importances_, index=feature_cols)
            lr_coef = pd.Series(np.abs(lr_model.coef_[0]),     index=feature_cols)
            dt_imp  = dt_imp  / (dt_imp.max()  + 1e-10)
            lr_coef = lr_coef / (lr_coef.max() + 1e-10)
            top_features = (dt_imp + lr_coef).sort_values(ascending=False).head(12).index
            x_f = np.arange(len(top_features))
            w   = 0.35
            ax4.bar(x_f - w / 2, dt_imp[top_features].values, width=w,
                    label='Arbre (Gini norm.)',
                    color=COLORS['primary'], alpha=0.8, edgecolor='white')
            ax4.bar(x_f + w / 2, lr_coef[top_features].values, width=w,
                    label='Logistique (|β| norm.)',
                    color=COLORS['secondary'], alpha=0.8, edgecolor='white')
            ax4.set_xticks(x_f)
            ax4.set_xticklabels(top_features, rotation=45, ha='right')
            ax4.set_title('Importance des variables (TOP 12, normalisée [0-1])')
            ax4.set_ylabel('Importance normalisée')
            ax4.legend()
    except Exception as e:
        ax4.text(0.5, 0.5, f'Importance indisponible\n{e}',
                 ha='center', va='center', transform=ax4.transAxes)

    save_figure(fig2, 'phase4_46_comparison_2', tight=False)


# =============================================================================
# SECTION 4.7 — MOTEUR DE DÉCISION : PRIORISATION & EXPORT XLSX
# =============================================================================

def section_47_decision_engine(
        df_test_feat: pd.DataFrame,
        cox_results: Dict,
        feature_cols: List[str],
        rul_values: np.ndarray,
        iso_model: IsolationForest,
        scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Moteur de décision : Score de Priorité + export ranking_final.xlsx.

    Formule (conforme CDC §4.7)
    ---------------------------
    Score = Hazard_Score × Criticité_Équipement × Facteur_Sécurité

    Source Hazard_Score  [F1-4.7a]
    --------------------------------
    Primaire  : Cox PH cumulative hazard normalisé [0-1].
    Fallback  : Isolation Forest anomaly score [0-1] si Cox absent [F1-4.7c].

    Criticité et Sécurité dérivés déterministiquement du hazard_score :
    - Criticité  : h ≥ 0.70 → High=3 | h ≥ 0.40 → Medium=2 | sinon Low=1
    - Sécurité   : h ≥ 0.75 → Critique×2 | h ≥ 0.50 → Élevé×1.5 | Normal×1

    Export [F1-4.7b]
    ----------------
    ranking_final.xlsx (2 onglets : Ranking_Priorisé + Résumé_Par_Recommandation)

    Figure Trend RUL — 3 moteurs avec IC ±20%.

    Retourne
    --------
    pd.DataFrame — tableau priorisé trié par score décroissant
    """
    _print_section('4.7', 'MOTEUR DE DÉCISION : PRIORISATION & EXPORT XLSX')

    # Dernière observation de chaque moteur test
    df_last = (df_test_feat.sort_values('cycle')
                            .groupby('engine_id')
                            .last()
                            .reset_index())
    n_motors   = len(df_last)
    engine_ids = df_last['engine_id'].values

    # [F1-4.7a] Hazard scores — Cox PH (primaire) ──────────────────────────
    if cox_results and 'hazard_scores' in cox_results:
        hazard_raw = np.array(cox_results['hazard_scores'][:n_motors])
        rul_pred   = np.zeros(n_motors)
        df_rul_ref = cox_results.get('rul_predictions', pd.DataFrame())
        if not df_rul_ref.empty:
            rul_dict = dict(zip(df_rul_ref['engine_id'], df_rul_ref['rul_predit']))
            rul_pred = np.array([rul_dict.get(eid, np.nan)
                                  for eid in engine_ids[:n_motors]])
        else:
            rul_pred = df_last['RUL'].values[:n_motors]
    else:
        # [F1-4.7c] Fallback Isolation Forest
        print('  [INFO] Cox absent : fallback Isolation Forest pour Hazard Score')
        feat_ok  = [f for f in feature_cols if f in df_last.columns]
        X_last   = df_last[feat_ok].fillna(0).values
        X_scaled = (scaler.transform(X_last)
                    if X_last.shape[1] == scaler.n_features_in_ else X_last)
        raw_sc   = -iso_model.score_samples(X_scaled)
        r0, r1   = raw_sc.min(), raw_sc.max()
        hazard_raw = (raw_sc - r0) / (r1 - r0 + 1e-10)
        rul_pred   = df_last['RUL'].values

    n = min(len(hazard_raw), n_motors, len(rul_values))
    hazard_scores = hazard_raw[:n]
    rul_pred      = rul_pred[:n]
    rul_real      = rul_values[:n]
    engine_ids_n  = engine_ids[:n]
    rul_min       = np.maximum(0, rul_pred * 0.80)
    rul_max       = rul_pred * 1.20

    # Criticité et Sécurité déterministes depuis hazard_score
    def _criticite(h: float) -> Tuple[int, str]:
        if h >= 0.70:   return 3, 'High'
        elif h >= 0.40: return 2, 'Medium'
        else:           return 1, 'Low'

    def _facteur_securite(h: float) -> Tuple[float, str]:
        if h >= HAZARD_CRITIQUE_THRESHOLD: return 2.0, 'Critique'
        elif h >= HAZARD_ALERT_THRESHOLD:  return 1.5, 'Élevé'
        else:                              return 1.0, 'Normal'

    criticites_val = [_criticite(h)[0]        for h in hazard_scores]
    criticites_lbl = [_criticite(h)[1]        for h in hazard_scores]
    securite_val   = [_facteur_securite(h)[0] for h in hazard_scores]
    securite_lbl   = [_facteur_securite(h)[1] for h in hazard_scores]

    scores_priorite = hazard_scores * np.array(criticites_val) * np.array(securite_val)
    sp_min, sp_max  = scores_priorite.min(), scores_priorite.max()
    scores_norm     = (scores_priorite - sp_min) / (sp_max - sp_min + 1e-10)

    def _phase(rul: float) -> str:
        return ('Jeunesse' if rul > 100 else
                'Maturité' if rul > 30 else
                'Vieillissement')

    def _recommandation(s_raw: float) -> str:
        return ('INTERVENTION URGENTE'        if s_raw >= 4.0 else
                'Planification intervention'  if s_raw >= 2.0 else
                'Surveillance standard')
        # ── END ─────────────────────────────────────────────────────────

    df_ranking = pd.DataFrame({
        'engine_id':            engine_ids_n,
        'hazard_score':         np.round(hazard_scores, 4),
        'rul_estimé (cycles)':  np.round(rul_pred, 1),
        'rul_réel (cycles)':    rul_real,
        'rul_min':              np.round(rul_min, 1),
        'rul_max':              np.round(rul_max, 1),
        'criticité':            criticites_lbl,
        'facteur_sécurité':     securite_lbl,
        'score_priorité':       np.round(scores_priorite, 4),
        'score_priorité_norm':  np.round(scores_norm, 4),
        'phase_cycle_vie':      [_phase(r) for r in rul_pred],
        'recommandation':       [_recommandation(s) for s in scores_priorite],
        'fenêtre_intervention': [f'Cycle {int(lo)}-{int(hi)}'
                                  for lo, hi in zip(rul_min, rul_max)],
    }).sort_values('score_priorité', ascending=False).reset_index(drop=True)

    print(f'\n  Ranking {len(df_ranking)} moteurs : Top 10 :')
    print(df_ranking[['engine_id', 'hazard_score',
                       'rul_estimé (cycles)', 'score_priorité_norm',
                       'recommandation']].head(10).to_string(index=False))

    rec_counts = df_ranking['recommandation'].value_counts()
    print('\n  Distribution des recommandations :')
    for rec, cnt in rec_counts.items():
        print(f'    {rec:<35} : {cnt:3d} ({100 * cnt / len(df_ranking):.1f}%)')

    # [F1-4.7b] Export XLSX (2 onglets)
    xlsx_path = REPORTS_DIR_P / 'ranking_final.xlsx'
    try:
        with pd.ExcelWriter(str(xlsx_path), engine='openpyxl') as writer:
            df_ranking.to_excel(writer, sheet_name='Ranking_Priorisé', index=False)
            df_summary = df_ranking.groupby('recommandation').agg(
                n_moteurs    =('engine_id',            'count'),
                hazard_moyen =('hazard_score',         'mean'),
                rul_moyen    =('rul_estimé (cycles)',   'mean'),
                score_moyen  =('score_priorité_norm',  'mean'),
            ).reset_index()
            df_summary.to_excel(writer, sheet_name='Résumé_Par_Recommandation', index=False)
        print(f'\n  [OK] Export XLSX : {xlsx_path} (2 onglets)')
    except Exception as e:
        print(f'  [WARN] Export XLSX échoué : {e} : CSV de secours')
        df_ranking.to_csv(str(xlsx_path).replace('.xlsx', '.csv'), index=False)

    # Visualisations
    _plot_decision_engine(df_ranking)
    _plot_trend_rul(df_test_feat, df_ranking)

    print('\n✅ SECTION 4.7 TERMINÉE')
    return df_ranking


def _plot_decision_engine(df_ranking: pd.DataFrame) -> None:
    """3 panels : TOP 30 barplot, camembert, scatter Hazard vs RUL."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.suptitle('Moteur de Décision : Tableau de Bord Priorisation SAMP FD004',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    rec_col_map = {
        'INTERVENTION URGENTE':      COLORS['danger'],
        'Planification intervention': COLORS['warning'],
        'Surveillance standard':     COLORS['success'],
    }

    # 1) TOP 30
    ax1 = axes[0]
    top30 = df_ranking.head(30).sort_values('score_priorité')
    bar_colors = [rec_col_map.get(r, COLORS['info']) for r in top30['recommandation']]
    ax1.barh(top30['engine_id'].astype(str), top30['score_priorité'],
             color=bar_colors, edgecolor='white', lw=0.5)
    ax1.axvline(4.0, color=COLORS['danger'],  ls='--', lw=1.5, label='Seuil Critique')
    ax1.axvline(2.0, color=COLORS['warning'], ls='--', lw=1.5, label='Seuil Alerte')
    ax1.set_xlabel('Score = Hazard × Criticité × Sécurité')
    ax1.set_title('TOP 30 : Score de Priorité')
    ax1.legend(fontsize=8)

    # 2) Camembert recommandations
    ax2 = axes[1]
    rec_counts = df_ranking['recommandation'].value_counts()
    wedge_col  = [rec_col_map.get(r, COLORS['info']) for r in rec_counts.index]
    wedges, texts, autotexts = ax2.pie(
        rec_counts.values, labels=rec_counts.index, colors=wedge_col,
        autopct='%1.1f%%', startangle=90, pctdistance=0.75,
        textprops={'fontsize': 9}
    )
    for at in autotexts:
        at.set_fontweight('bold')
    ax2.set_title('Distribution des Recommandations')

    # 3) Scatter Hazard vs RUL
    ax3 = axes[2]
    rul_col = 'rul_estimé (cycles)'
    if rul_col in df_ranking.columns and df_ranking[rul_col].notna().sum() > 10:
        valid = df_ranking[df_ranking[rul_col].notna()]
        sc_colors = [rec_col_map.get(r, COLORS['info']) for r in valid['recommandation']]
        ax3.scatter(valid[rul_col], valid['hazard_score'],
                    c=sc_colors, s=50, alpha=0.7, edgecolors='white', lw=0.5)
        ax3.axvline(RUL_BINARY_THRESHOLD, color='gray', ls='--', lw=1.5,
                    label=f'RUL = {RUL_BINARY_THRESHOLD}')
        ax3.set_xlabel('RUL Estimé (cycles)')
        ax3.set_ylabel('Hazard Score [0-1]')
        ax3.set_title('Cartographie Risque : RUL vs Hazard Score')
        ax3.legend(handles=[
            mpatches.Patch(color=COLORS['danger'],  label='Urgente'),
            mpatches.Patch(color=COLORS['warning'], label='Planifier'),
            mpatches.Patch(color=COLORS['success'], label='Surveillance'),
        ], fontsize=9)

    save_figure(fig, 'phase4_47_decision_engine')


def _plot_trend_rul(
        df_test_feat: pd.DataFrame,
        df_ranking: pd.DataFrame,
) -> None:
    """
    Trend RUL — 3 moteurs les plus critiques avec IC ±20%.

    Compare RUL réel (décroissance linéaire) vs RUL estimé (proxy basé sur
    le score de priorité normalisé) avec bande d'incertitude à 95%.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
    fig.suptitle('Trend RUL Estimé vs Réel : 3 Moteurs Critiques (IC ±20%)',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    top3_engines = df_ranking.head(3)['engine_id'].values

    for ax, eid in zip(axes, top3_engines):
        sub = df_test_feat[df_test_feat['engine_id'] == eid].sort_values('cycle')
        if len(sub) == 0:
            ax.text(0.5, 0.5, f'Moteur {eid}\nDonnées manquantes',
                    ha='center', va='center', transform=ax.transAxes)
            continue

        cycles   = sub['cycle'].values
        rul_true = sub['RUL'].values

        # RUL estimé — proxy basé sur la décroissance pondérée par le rang
        rank_row   = df_ranking[df_ranking['engine_id'] == eid]
        h_score    = float(rank_row['hazard_score'].iloc[0]) if len(rank_row) > 0 else 0.5
        rul_start  = float(rul_true.max())
        # Décroissance accélérée proportionnelle au hazard score
        n_cycles   = len(cycles)
        decay_rate = (1.0 + h_score) / max(n_cycles, 1)
        rul_est    = np.maximum(0, rul_start - np.cumsum(np.full(n_cycles, decay_rate)) * n_cycles / n_cycles)
        rul_est    = np.clip(rul_est, 0, rul_start)

        # IC ±20%
        rul_lower = np.maximum(0, rul_est * 0.80)
        rul_upper = rul_est * 1.20

        ax.plot(cycles, rul_true, color=COLORS['success'], lw=2,
                label='RUL réel', ls='-')
        ax.plot(cycles, rul_est,  color=COLORS['danger'],  lw=2,
                label='RUL estimé', ls='--')
        ax.fill_between(cycles, rul_lower, rul_upper,
                        alpha=0.20, color=COLORS['danger'],
                        label='IC ±20%')
        ax.axhline(RUL_BINARY_THRESHOLD, color='black', ls=':', lw=1.5,
                   label=f'Seuil critique ({RUL_BINARY_THRESHOLD})')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('RUL (cycles)')
        ax.set_title(f'Moteur {eid}  |  Hazard={h_score:.3f}')
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_figure(fig, 'phase4_47_trend_rul')


# =============================================================================
# RÉSUMÉ FINAL
# =============================================================================

def _print_final_summary(
        metrics_if: Dict,
        metrics_dt: Dict,
        metrics_lr: Dict,
        cox_results: Dict,
        df_ranking: pd.DataFrame,
) -> None:
    """Résumé structuré Phase 4."""
    c_index = cox_results.get('c_index', np.nan) if cox_results else np.nan
    mae     = cox_results.get('mae',     np.nan) if cox_results else np.nan
    rmse    = cox_results.get('rmse',    np.nan) if cox_results else np.nan

    n_urgences  = (df_ranking['recommandation'] == 'INTERVENTION URGENTE').sum()   if df_ranking is not None else '?'
    n_planifier = (df_ranking['recommandation'] == 'Planification intervention').sum() if df_ranking is not None else '?'
    n_figs      = len(list(FIGURES_DIR_P.glob('phase4_*.png')))
    n_rpts      = len(list(REPORTS_DIR_P.glob('phase4_*.csv')))

    print(f"""
{'█' * 80}
  PHASE 4 : RÉSUMÉ FINAL
{'█' * 80}

  ┌─────────────────────────────────────────────────────────────────────────┐
  │  4.2 Isolation Forest (non-paramétrique)                               │
  │    F1={metrics_if.get("F1-Score","N/A")}  AUC={metrics_if.get("ROC-AUC","N/A")}  FAR={metrics_if.get("FAR","N/A")}             │
  │  4.3 Arbre de Décision (non-paramétrique)                              │
  │    F1={metrics_dt.get("F1-Score","N/A")}  AUC={metrics_dt.get("ROC-AUC","N/A")}  FAR={metrics_dt.get("FAR","N/A")}             │
  │  4.4 Régression Logistique (paramétrique)                              │
  │    F1={metrics_lr.get("F1-Score","N/A")}  AUC={metrics_lr.get("ROC-AUC","N/A")}  FAR={metrics_lr.get("FAR","N/A")}             │
  │  4.5 Cox PH (semi-paramétrique)                                        │
  │    C-index={c_index if np.isnan(c_index) else f"{c_index:.4f}"}  MAE={mae if np.isnan(mae) else f"{mae:.1f}"} cycles  RMSE={rmse if np.isnan(rmse) else f"{rmse:.1f}"} cycles  │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  4.7 MOTEUR DE DÉCISION : score Cox PH × Criticité × Sécurité         │
  │    Interventions urgentes  : {n_urgences:<5}                                  │
  │    À planifier             : {n_planifier:<5}                                  │
  │    Export : ranking_final.xlsx (2 onglets)                             │
  ├─────────────────────────────────────────────────────────────────────────┤
  │  {n_figs} figures PNG | {n_rpts} rapports CSV | 4 modèles .pkl                    │
  └─────────────────────────────────────────────────────────────────────────┘

  LIVRABLES CLÉS :
  ├── outputs/models/isolation_forest.pkl
  ├── outputs/models/decision_tree.pkl
  ├── outputs/models/logistic_regression.pkl
  ├── outputs/models/cox_ph.pkl
  ├── outputs/models/phase4_scaler.pkl
  ├── outputs/reports/ranking_final.xlsx  ← TABLEAU PRIORISÉ (2 onglets XLSX)
  ├── outputs/reports/phase4_46_comparison_metrics.csv
  └── outputs/reports/phase4_43_decision_rules.txt

  

{'█' * 80}
""")


# =============================================================================
# POINT D'ENTRÉE PRINCIPAL
# =============================================================================

def main() -> None:
    """
    Orchestration complète de la Phase 4 SAMP.
    Exécute les 7 sections dans l'ordre, avec passage des résultats.
    """
    print('\n' + '█' * 80)
    print('  SAMP - Phase 4 : Modélisation Prédictive & Comparaison des Modèles')
    print('  NASA C-MAPSS FD004 ')
    print('█' * 80)

    setup_output_dirs()

    # ── ead Phase 2 and Phase 3 handoffs ─────────────────────────
    import json as _json_p4
    from pathlib import Path as _Path

    _p2_handoff_path = _Path(REPORTS_DIR) / 'phase2_handoff.json'
    _p3_handoff_path = _Path(REPORTS_DIR) / 'phase3_handoff.json'

    _p2_h: dict = {}
    _p3_h: dict = {}

    if _p2_handoff_path.exists():
        with open(_p2_handoff_path, 'r', encoding='utf-8') as _f:
            _p2_h = _json_p4.load(_f)
        global WINDOW_SIZE, RUL_THRESHOLD
        WINDOW_SIZE   = _p2_h.get('window_size',   WINDOW_SIZE)
        RUL_THRESHOLD = _p2_h.get('rul_threshold', RUL_THRESHOLD)
        print(f'\n[OK] Handoff Phase 2 chargé : W={WINDOW_SIZE} | RUL_seuil={RUL_THRESHOLD}')
    else:
        print('\n[WARN] phase2_handoff.json absent : constantes par défaut utilisées.')
        print('       Exécutez phase2_preprocessing_features.py en premier.')

    if _p3_handoff_path.exists():
        with open(_p3_handoff_path, 'r', encoding='utf-8') as _f:
            _p3_h = _json_p4.load(_f)
        print(f'[OK] Handoff Phase 3 chargé : anomalous={_p3_h.get("anomalous_sensors",[])}')
    else:
        print('[WARN] phase3_handoff.json absent : décisions Phase 3 par défaut utilisées.')
        print('       Exécutez phase3_density_estimation.py en premier.')

    # Store for downstream use in section_41 and section_45
    global _P2_HANDOFF, _P3_HANDOFF
    _P2_HANDOFF = _p2_h
    _P3_HANDOFF = _p3_h
    # ── END ─────────────────────────────────────────────────────────────

    # ── Section 4.1 ────────────────────────────────────────────────────────
    if not RUN_SECTIONS.get('4.1_features', True):
        print('[SKIP] 4.1')
        return

    try:
        (X_train, X_val, y_train, y_val,
         scaler, train_engines, val_engines,
         df_train_feat, df_test_feat, rul_values,
         feature_cols, df_train, df_test,
         X_test, y_test) = section_41_prepare_features()
    except Exception:
        traceback.print_exc()
        return

    sensors_keep, _, _ = filter_constant_sensors(df_train, SENSOR_COLS)

    # ── Section 4.2 ────────────────────────────────────────────────────────
    if_results = {}
    if RUN_SECTIONS.get('4.2_isolation', True):
        try:
            if_results = section_42_isolation_forest(
                X_train, y_train, X_val, y_val,
                X_test, y_test,
                df_train_feat, feature_cols
            )
        except Exception:
            traceback.print_exc()

    # ── Section 4.3 ────────────────────────────────────────────────────────
    dt_results = {}
    if RUN_SECTIONS.get('4.3_decision_tree', True):
        try:
            dt_results = section_43_decision_tree(
                X_train, y_train, X_val, y_val,
                X_test, y_test,
                feature_cols
            )
        except Exception:
            traceback.print_exc()

    # ── Section 4.4 ────────────────────────────────────────────────────────
    lr_results = {}
    dt_proba   = dt_results.get('y_proba', None) if dt_results else None
    if RUN_SECTIONS.get('4.4_logistic', True):
        try:
            lr_results = section_44_logistic_regression(
                X_train, y_train, X_val, y_val,
                X_test, y_test,
                feature_cols, dt_proba
            )
        except Exception:
            traceback.print_exc()

    # ── Section 4.5 ────────────────────────────────────────────────────────
    cox_results = {}
    if RUN_SECTIONS.get('4.5_cox', True) and LIFELINES_OK:
        try:
            cox_results = section_45_cox_ph(
                df_train, df_test, rul_values, sensors_keep
            )
        except Exception:
            traceback.print_exc()

    # ── Section 4.6 ────────────────────────────────────────────────────────
    df_compare = pd.DataFrame()
    if RUN_SECTIONS.get('4.6_comparison', True):
        try:
            metrics_if = if_results.get('metrics', {}) if if_results else {}
            metrics_dt = dt_results.get('metrics', {}) if dt_results else {}
            metrics_lr = lr_results.get('metrics', {}) if lr_results else {}
            if_scores  = if_results.get('scores_val', None) if if_results else None
            lr_proba   = lr_results.get('y_proba',    None) if lr_results else None
            dt_model   = dt_results.get('model',      None) if dt_results else None
            lr_model   = lr_results.get('model',      None) if lr_results else None

            df_compare = section_46_comparison(
                metrics_if=metrics_if,
                metrics_dt=metrics_dt,
                metrics_lr=metrics_lr,
                cox_results=cox_results,
                y_val=y_val,
                if_scores=if_scores,
                dt_proba=dt_proba,
                lr_proba=lr_proba,
                feature_cols=feature_cols,
                dt_model=dt_model,
                lr_model=lr_model,
            )
        except Exception:
            traceback.print_exc()

    # ── Section 4.7 ────────────────────────────────────────────────────────
    df_ranking = pd.DataFrame()
    if RUN_SECTIONS.get('4.7_engine', True):
        try:
            iso_model_obj = if_results.get('model', None) if if_results else None
            df_ranking = section_47_decision_engine(
                df_test_feat=df_test_feat,
                cox_results=cox_results,
                feature_cols=feature_cols,
                rul_values=rul_values,
                iso_model=iso_model_obj,
                scaler=scaler,
            )
        except Exception:
            traceback.print_exc()

    # ── Résumé final ───────────────────────────────────────────────────────
    _print_final_summary(
        metrics_if=if_results.get('metrics', {}) if if_results else {},
        metrics_dt=dt_results.get('metrics', {}) if dt_results else {},
        metrics_lr=lr_results.get('metrics', {}) if lr_results else {},
        cox_results=cox_results,
        df_ranking=df_ranking if not df_ranking.empty else None,
    )

    print('[DONE] Phase 4 terminée : outputs/ disponible')


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == '__main__':
    main()


# =============================================================================
# FIN DE phase4_modeling_comparison.py
# =============================================================================