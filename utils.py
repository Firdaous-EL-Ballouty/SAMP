"""
=============================================================================
SAMP : Système d'Aide à la Maintenance Prédictive
utils.py : Fonctions utilitaires partagées entre toutes les phases
=============================================================================
Dataset : NASA C-MAPSS FD004
Auteur  : SAMP Project - ASSELGUI Omar, BALLOUTI Zakaria, EL BALLOUTY Firdaous, GHAILAN Wijdane, ZAIRI Nada.
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns                    # Nécessaire pour setup_plot_style
from scipy import stats
import warnings
from typing import Tuple, List, Dict, Optional

warnings.filterwarnings('ignore')


# =============================================================================
# CONSTANTES GLOBALES
# =============================================================================

# Noms des 26 colonnes du dataset FD004 (sans en-têtes dans le fichier brut)
COLUMN_NAMES: List[str] = [
    'engine_id',      # Identifiant unique du moteur (1..N)
    'cycle',          # Numéro de cycle opératoire (dimension temporelle)
    'op_setting_1',   # Paramètre opératoire 1 — altitude (ft normalisé)
    'op_setting_2',   # Paramètre opératoire 2 — Mach number normalisé
    'op_setting_3',   # Paramètre opératoire 3 — TRA (Throttle Resolver Angle)
    'sensor_1',       # T2   — Température totale entrée fan (°R)
    'sensor_2',       # T24  — Température totale sortie LPC (°R)
    'sensor_3',       # T30  — Température totale sortie HPC (°R)
    'sensor_4',       # T50  — Température totale sortie LPT (°R)
    'sensor_5',       # P2   — Pression entrée fan (psia)
    'sensor_6',       # P15  — Pression totale bypass-duct (psia)
    'sensor_7',       # P30  — Pression totale sortie HPC (psia)
    'sensor_8',       # Nf   — Vitesse physique fan (rpm)
    'sensor_9',       # Nc   — Vitesse physique core (rpm)
    'sensor_10',      # epr  — Rapport de pression moteur (P50/P2)
    'sensor_11',      # Ps30 — Pression statique sortie HPC (psia)
    'sensor_12',      # phi  — Ratio débit carburant / Ps30 (pps/psi)
    'sensor_13',      # NRf  — Vitesse fan corrigée (rpm)
    'sensor_14',      # NRc  — Vitesse core corrigée (rpm)
    'sensor_15',      # BPR  — Bypass Ratio (sans unité)
    'sensor_16',      # farB — Ratio carburant/air brûleur (sans unité)
    'sensor_17',      # htBleed — Enthalpie bleed (sans unité)
    'sensor_18',      # Nf_dmd    — Vitesse fan demandée (rpm)
    'sensor_19',      # PCNfR_dmd — Vitesse fan corrigée demandée (rpm)
    'sensor_20',      # W31  — Débit bleed refroidissement HPT (lbm/s)
    'sensor_21',      # W32  — Débit bleed refroidissement LPT (lbm/s)
]

# Listes dérivées pour accès rapide dans les scripts de phase
SENSOR_COLS: List[str]     = [f'sensor_{i}' for i in range(1, 22)]    # sensor_1 .. sensor_21
OP_SETTING_COLS: List[str] = ['op_setting_1', 'op_setting_2', 'op_setting_3']

# Noms descriptifs des capteurs (pour des titres de figures lisibles).
# Format adopté dans les figures : "sensor_N : Nom descriptif (Code)".
SENSOR_LABELS: Dict[str, str] = {
    'sensor_1':  'Température entrée fan (T2)',
    'sensor_2':  'Température sortie LPC (T24)',
    'sensor_3':  'Température sortie HPC (T30)',
    'sensor_4':  'Température sortie LPT (T50)',
    'sensor_5':  'Pression entrée fan (P2)',
    'sensor_6':  'Pression bypass-duct (P15)',
    'sensor_7':  'Pression sortie HPC (P30)',
    'sensor_8':  'Vitesse physique fan (Nf)',
    'sensor_9':  'Vitesse physique core (Nc)',
    'sensor_10': 'Rapport de pression moteur (EPR)',
    'sensor_11': 'Pression statique HPC (Ps30)',
    'sensor_12': 'Débit carburant sur Ps30 (phi)',
    'sensor_13': 'Vitesse fan corrigée (NRf)',
    'sensor_14': 'Vitesse core corrigée (NRc)',
    'sensor_15': 'Bypass Ratio (BPR)',
    'sensor_16': 'Ratio carburant-air brûleur (farB)',
    'sensor_17': 'Enthalpie de bleed (htBleed)',
    'sensor_18': 'Vitesse fan demandée (Nf_dmd)',
    'sensor_19': 'Vitesse fan corrigée demandée (PCNfR_dmd)',
    'sensor_20': 'Débit bleed HPT (W31)',
    'sensor_21': 'Débit bleed LPT (W32)',
    'RUL':       'Durée de vie résiduelle (RUL)',
}

# Regroupement des capteurs par famille physique, chaque lot <= 4 capteurs
# pour garantir des sous-figures grandes et lisibles dans le rapport.
# (clé_fichier, libellé_famille, liste_capteurs)
SENSOR_FAMILIES: List[Tuple[str, str, List[str]]] = [
    ('temperatures',        'Températures',         ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4']),
    ('pressions',           'Pressions',            ['sensor_5', 'sensor_6', 'sensor_7', 'sensor_11']),
    ('vitesses',            'Vitesses de rotation', ['sensor_8', 'sensor_9', 'sensor_13', 'sensor_14']),
    ('vitesses_demandees',  'Vitesses demandées',   ['sensor_18', 'sensor_19']),
    ('ratios',              'Ratios',               ['sensor_10', 'sensor_12', 'sensor_15', 'sensor_16']),
    ('debits',              'Débits et enthalpie',  ['sensor_17', 'sensor_20', 'sensor_21']),
]


def sensor_title(sensor: str) -> str:
    """Titre lisible pour une sous-figure : 'sensor_N : Nom descriptif (Code)'."""
    label = SENSOR_LABELS.get(sensor)
    return f'{sensor} : {label}' if label else sensor


def chunk_list(items: List, size: int = 4) -> List[List]:
    """Découpe une liste en lots de taille <= size (pour limiter les sous-figures/image)."""
    return [items[i:i + size] for i in range(0, len(items), size)]

# Seuil de variance : un capteur est dit constant si σ² < VARIANCE_THRESHOLD
# Valeur 1e-6 : captures les capteurs parfaitement plats dans la simulation C-MAPSS
VARIANCE_THRESHOLD: float = 1e-6

# Fenêtre glissante pour les features statistiques (W cycles)
# Justification : aligné sur RUL_THRESHOLD + cohérent avec littérature FD004
WINDOW_SIZE: int = 30

# Seuil de classification binaire critique
# RUL ≤ 30 → label = 1 (Critique) | RUL > 30 → label = 0 (Sain)
RUL_THRESHOLD: int = 30

# Répertoires de sortie (créés par setup_output_dirs())
OUTPUT_DIR:  str = 'outputs/figures'
REPORTS_DIR: str = 'outputs/reports'
MODELS_DIR:  str = 'outputs/models'


# =============================================================================
# CHARGEMENT DES DONNÉES
# =============================================================================

def load_dataset(
        train_path: str,
        test_path: str,
        rul_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Charge les trois fichiers du dataset FD004 et retourne des DataFrames
    pandas correctement structurés.

    Paramètres
    ----------
    train_path : str
        Chemin vers train_FD004.txt
    test_path : str
        Chemin vers test_FD004.txt
    rul_path : str
        Chemin vers RUL_FD004.txt

    Retourne
    --------
    df_train : pd.DataFrame
        Train set (249 moteurs, séries jusqu'à la panne) — sans colonne RUL
        (ajoutée séparément par compute_RUL() après cet appel)
    df_test : pd.DataFrame
        Test set (248 moteurs, censurés avant panne) — sans colonne RUL
        (ajoutée séparément par join_test_RUL() après cet appel)
    rul_values : np.ndarray
        Vecteur des RUL réels du test set — 248 valeurs (une par moteur)

    Notes
    -----
    - Train set : event = 1 pour chaque moteur (panne observée)
    - Test set  : event = 0 pour chaque moteur (censuré à droite)
    - Aucune valeur manquante attendue (données de simulation C-MAPSS)
    - Séparateur r'\\s+' (un ou plusieurs espaces), pas de virgule

    Exemple
    -------
    >>> df_train, df_test, rul_values = load_dataset(
    ...     'data/train_FD004.txt',
    ...     'data/test_FD004.txt',
    ...     'data/RUL_FD004.txt'
    ... )
    >>> print(df_train.shape)   # (61249, 26)
    >>> print(df_test.shape)    # (41214, 26)
    >>> print(len(rul_values))  # 248
    """
    print("=" * 70)
    print("  CHARGEMENT DES DONNÉES — NASA C-MAPSS FD004")
    print("=" * 70)

    # --- Chargement train ---
    # Séparateur espace(s), pas d'en-tête dans le fichier brut
    df_train = pd.read_csv(
        train_path,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES
    )
    print(f"[OK] Train set chargé : {df_train.shape[0]:,} observations x {df_train.shape[1]} colonnes")
    print(f"     Moteurs uniques  : {df_train['engine_id'].nunique()}")

    # --- Chargement test ---
    df_test = pd.read_csv(
        test_path,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES
    )
    print(f"[OK] Test set chargé  : {df_test.shape[0]:,} observations x {df_test.shape[1]} colonnes")
    print(f"     Moteurs uniques  : {df_test['engine_id'].nunique()}")

    # --- Chargement RUL réels (une valeur entière par ligne, un par moteur test) ---
    rul_values = pd.read_csv(rul_path, header=None, names=['RUL_real']).values.flatten()
    print(f"[OK] RUL réels chargés : {len(rul_values)} valeurs (une par moteur test)")

    # --- Vérification valeurs manquantes ---
    missing_train = df_train.isnull().sum().sum()
    missing_test  = df_test.isnull().sum().sum()
    print(f"\n[CHECK] Valeurs manquantes — Train: {missing_train} | Test: {missing_test}")
    if missing_train == 0 and missing_test == 0:
        print("        → Aucune valeur manquante (attendu pour données simulées C-MAPSS)")
    else:
        print("        ⚠ ATTENTION : Valeurs manquantes détectées !")

    return df_train, df_test, rul_values


# =============================================================================
# CALCUL DU RUL (Remaining Useful Life)
# =============================================================================

def compute_RUL(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule et ajoute la colonne RUL au train set.

    Formule
    -------
    RUL(engine_id, t) = cycle_max(engine_id) − t

    Le cycle_max est le dernier cycle enregistré avant la panne.
    Au cycle_max, RUL = 0 (panne atteinte).

    Paramètres
    ----------
    df_train : pd.DataFrame
        Train set sans colonne RUL

    Retourne
    --------
    df_train : pd.DataFrame
        Train set avec colonnes 'RUL' et 'event' (=1) ajoutées.
        La colonne temporaire 'cycle_max' est supprimée du résultat final.

    Notes
    -----
    event = 1 → panne observée (train set : séries complètes jusqu'à la panne)
    event = 0 → censuré (test set, géré par join_test_RUL)

    Exemple
    -------
    Moteur ID=5, cycle_max=150 :
    - cycle  75 → RUL = 150 −  75 = 75  (encore 75 cycles avant panne)
    - cycle 150 → RUL = 150 − 150 = 0   (panne atteinte)
    """
    # Calcul du cycle maximum pour chaque moteur (= cycle de la panne)
    cycle_max = df_train.groupby('engine_id')['cycle'].max().reset_index()
    cycle_max.columns = ['engine_id', 'cycle_max']

    # Jointure et calcul : RUL = cycle_max - cycle_actuel
    df_train = df_train.merge(cycle_max, on='engine_id')
    df_train['RUL'] = df_train['cycle_max'] - df_train['cycle']

    # Suppression de la colonne temporaire (non-informative pour la suite)
    df_train.drop(columns=['cycle_max'], inplace=True)

    # Marqueur d'événement : 1 = panne atteinte (train set complet)
    df_train['event'] = 1

    print(f"[OK] RUL calculé — Min: {df_train['RUL'].min()} | "
          f"Max: {df_train['RUL'].max()} | Moyenne: {df_train['RUL'].mean():.1f} cycles")

    return df_train


def join_test_RUL(
        df_test: pd.DataFrame,
        rul_values: np.ndarray
) -> pd.DataFrame:
    """
    Rétro-propage le RUL réel dans le test set.

    La valeur RUL_FD004.txt correspond au RUL au moment de la coupure
    (dernier cycle enregistré). Pour les cycles précédents du même moteur,
    on reconstruit le RUL en ajoutant les cycles écoulés depuis la coupure.

    Paramètres
    ----------
    df_test : pd.DataFrame
        DataFrame test (moteurs censurés)
    rul_values : np.ndarray
        Vecteur RUL réels du fichier RUL_FD004.txt (un entier par moteur)

    Retourne
    --------
    df_test : pd.DataFrame
        DataFrame test avec colonnes 'RUL' et 'event' (=0) ajoutées.
        Les colonnes temporaires 'RUL_cutoff' et 'cycle_max' sont supprimées.

    Formule
    -------
    Pour un moteur i au cycle t :
        RUL(i, t) = RUL_cutoff(i) + (cycle_max(i) − t)

    Où :
    - RUL_cutoff(i) = RUL au dernier cycle enregistré (depuis RUL_FD004.txt)
    - cycle_max(i)  = dernier cycle enregistré du moteur i dans df_test
    - t             = cycle courant de l'observation

    Notes
    -----
    IMPORTANT : Le mapping utilise df_test['engine_id'].unique() et NON
    range(1, N+1). Cela garantit l'alignement correct même si les engine_id
    ne commencent pas à 1 ou ne sont pas strictement consécutifs.
    L'utilisation de range(1, N+1) (version A) est fragile et produit un
    mauvais mapping silencieusement si les IDs ne sont pas consécutifs.

    Exemple
    -------
    Moteur ID=3, RUL_cutoff=42, cycle_max=120 :
    - cycle 100 → RUL = 42 + (120 - 100) = 62 cycles restants
    - cycle 120 → RUL = 42 + (120 - 120) = 42 cycles restants (coupure)
    """
    # Utiliser les vrais engine_id du test set (robuste vs range(1,N+1))
    engine_ids = df_test['engine_id'].unique()

    # Mapping engine_id → RUL à la coupure (depuis fichier RUL_FD004.txt)
    rul_df = pd.DataFrame({
        'engine_id': engine_ids,
        'RUL_cutoff': rul_values      # Nom explicite : RUL au point de coupure
    })

    # Cycle maximum observé pour chaque moteur du test set
    last_cycle = df_test.groupby('engine_id')['cycle'].max().reset_index()
    last_cycle.columns = ['engine_id', 'cycle_max']

    # Jointures successives sur engine_id
    df_test = df_test.merge(rul_df,    on='engine_id')
    df_test = df_test.merge(last_cycle, on='engine_id')

    # Calcul rétro-propagé : RUL(cycle) = RUL_cutoff + (cycle_max - cycle)
    df_test['RUL'] = df_test['RUL_cutoff'] + (df_test['cycle_max'] - df_test['cycle'])

    # Nettoyage des colonnes temporaires
    df_test.drop(columns=['RUL_cutoff', 'cycle_max'], inplace=True)

    # Marqueur d'événement : 0 = censuré à droite (panne non observée)
    df_test['event'] = 0

    print(f"[OK] RUL test joint — Min: {df_test['RUL'].min()} | "
          f"Max: {df_test['RUL'].max()} | Moyenne: {df_test['RUL'].mean():.1f} cycles")

    return df_test


# =============================================================================
# FILTRAGE DES CAPTEURS CONSTANTS
# =============================================================================

def filter_constant_sensors(
        df: pd.DataFrame,
        sensors: Optional[List[str]] = None,
        threshold: float = VARIANCE_THRESHOLD
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """
    Identifie et signale les capteurs non-informatifs (variance quasi-nulle).

    Un capteur constant ne contribue pas à la discrimination des états du moteur
    et introduit de la multicolinéarité inutile dans les modèles ML.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame contenant les colonnes capteurs
    sensors : Optional[List[str]]
        Liste des capteurs à tester (défaut : SENSOR_COLS global)
        Paramètre explicite pour la réutilisation sur des sous-listes
    threshold : float
        Seuil de variance (défaut : VARIANCE_THRESHOLD = 1e-6)

    Retourne
    --------
    sensors_to_keep : List[str]
        Capteurs informatifs (σ² ≥ threshold ET unique_count > 1)
    sensors_to_drop : List[str]
        Capteurs constants à supprimer
    variance_report : pd.DataFrame
        Rapport complet : Capteur | Variance | Valeurs_uniques | Statut

    Notes
    -----
    CRITÈRE DUAL (de A) :
    Un capteur est constant si :
        σ² < threshold  OU  unique_count == 1

    Le critère unique_count == 1 capture les colonnes parfaitement constantes
    dont σ² peut être non nul numériquement (epsilon flottant) mais qui
    n'ont qu'une seule valeur distincte dans les données.

    Exemple
    -------
    >>> keep, drop, report = filter_constant_sensors(
    ...     df_train, sensors=SENSOR_COLS, threshold=1e-6
    ... )
    >>> print(f"Supprimés : {drop}")
    >>> report.to_csv('capteurs_constants.csv', index=False)
    """
    # Défaut : tous les capteurs si liste non fournie
    if sensors is None:
        sensors = SENSOR_COLS

    variances     = df[sensors].var()
    unique_counts = df[sensors].nunique()

    # Critère dual : σ² < seuil OU une seule valeur unique
    sensors_to_drop = [
        s for s in sensors
        if variances[s] < threshold or unique_counts[s] == 1
    ]
    sensors_to_keep = [s for s in sensors if s not in sensors_to_drop]

    # Rapport DataFrame trié par variance croissante
    variance_report = pd.DataFrame({
        'Capteur':         sensors,
        'Variance':        [variances[s]     for s in sensors],
        'Valeurs_uniques': [unique_counts[s] for s in sensors],
        'Statut':          ['CONSTANT (supprimé)' if s in sensors_to_drop
                            else 'Informatif (conservé)' for s in sensors],
    }).sort_values('Variance').reset_index(drop=True)

    # Tableau console détaillé pour traçabilité
    print(f"\n[FILTRAGE] Capteurs testés      : {len(sensors)}")
    print(f"           Seuil variance        : σ² < {threshold:.0e}  OU  unique_count = 1")
    print(f"\n   {'Capteur':<14} {'Variance (σ²)':>16} {'Valeurs uniques':>16}  Statut")
    print("   " + "─" * 65)
    for _, row in variance_report.iterrows():
        statut = "❌ CONSTANT   " if row['Statut'].startswith('CONSTANT') else "✓  Informatif"
        print(f"   {row['Capteur']:<14} {row['Variance']:>16.8f} "
              f"{int(row['Valeurs_uniques']):>16}  {statut}")
    print("   " + "─" * 65)
    print(f"   Capteurs constants supprimés : {len(sensors_to_drop)} → {sensors_to_drop}")
    print(f"   Capteurs retenus             : {len(sensors_to_keep)}")

    return sensors_to_keep, sensors_to_drop, variance_report


# =============================================================================
# STATISTIQUES DESCRIPTIVES
# =============================================================================

def compute_descriptive_stats(
        df: pd.DataFrame,
        columns: List[str]
) -> pd.DataFrame:
    """
    Calcule les statistiques descriptives complètes pour une liste de colonnes.

    Réutilisable depuis n'importe quelle phase du pipeline (phase2, phase3, phase4).
    Évite la duplication du code de calcul statistique dans chaque script.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame source
    columns : List[str]
        Colonnes à analyser

    Retourne
    --------
    pd.DataFrame
        Une ligne par variable, 17 colonnes :
        Variable | N | Moyenne (μ) | Médiane | Variance (σ²) | Écart-type (σ)
        Min | Max | Q1 | Q3 | IQR | CV (%) | Interp. CV
        Skewness | Interp. Skew | Kurtosis | Interp. Kurt

    -----
    ddof=1 : estimateur non biaisé de Bessel (correction N-1).

    CV (%) = σ/μ × 100 :
    - < 10%      → Faible (capteur potentiellement constant)
    - 10–30%     → Modéré (signal utile pour discrimination)
    - > 30%      → Fort (bruité ou multi-régime opératoire)
    - μ = 0      → N/A (μ=0) — évite la division par zéro

    Skewness (asymétrie de Fisher) :
    - < −0.5     → Queue gauche
    - [−0.5,0.5] → Distribution symétrique
    - >  0.5     → Queue droite

    Kurtosis en excès (= 0 pour la loi normale) :
    - > 0.5      → Leptokurtique (queues lourdes, outliers fréquents)
    - [−0.5,0.5] → Mésokurtique (proche de la normale)
    - < −0.5     → Platykurtique (distribution aplatie)

    Exemple
    -------
    >>> stats_df = compute_descriptive_stats(df_train, SENSOR_COLS + ['RUL'])
    >>> print(stats_df[['Variable', 'Moyenne (μ)', 'CV (%)', 'Interp. CV']].head())
    """
    results = []

    for col in columns:
        data = df[col].dropna()
        n    = len(data)
        mu   = data.mean()
        med  = data.median()
        var  = data.var(ddof=1)     # ddof=1 : estimateur non biaisé (Bessel)
        std  = data.std(ddof=1)
        mn   = data.min()
        mx   = data.max()
        q1   = data.quantile(0.25)
        q3   = data.quantile(0.75)
        iqr  = q3 - q1

        # np.nan si μ = 0
        cv   = (std / mu * 100) if mu != 0 else np.nan

        skew = stats.skew(data)
        kurt = stats.kurtosis(data)   # Kurtosis en excès (convention Fisher)

        # --- Interprétation CV ---
        if np.isnan(cv):
            cv_interp = 'N/A (μ=0)'
        elif abs(cv) < 10:
            cv_interp = 'Faible (<10%)'
        elif abs(cv) < 30:
            cv_interp = 'Modéré (10-30%)'
        else:
            cv_interp = 'Fort (>30%)'

        # --- Interprétation Skewness ---
        if skew < -0.5:
            skew_interp = 'Queue gauche'
        elif skew > 0.5:
            skew_interp = 'Queue droite'
        else:
            skew_interp = 'Symétrique'

        # --- Interprétation Kurtosis ---
        if kurt > 0.5:
            kurt_interp = 'Leptokurtique'
        elif kurt < -0.5:
            kurt_interp = 'Platykurtique'
        else:
            kurt_interp = 'Mésokurtique'

        results.append({
            'Variable':       col,
            'N':              n,
            'Moyenne (μ)':    round(mu,   4),
            'Médiane':        round(med,  4),
            'Variance (σ²)':  round(var,  6),
            'Écart-type (σ)': round(std,  4),
            'Min':            round(mn,   4),
            'Max':            round(mx,   4),
            'Q1':             round(q1,   4),
            'Q3':             round(q3,   4),
            'IQR':            round(iqr,  4),
            'CV (%)':         round(cv,   2) if not np.isnan(cv) else np.nan,
            'Interp. CV':     cv_interp,
            'Skewness':       round(skew, 4),
            'Interp. Skew':   skew_interp,
            'Kurtosis':       round(kurt, 4),
            'Interp. Kurt':   kurt_interp,
        })

    return pd.DataFrame(results)


# =============================================================================
# DÉTECTION DES VALEURS ABERRANTES
# =============================================================================

def detect_outliers_iqr(
        data: pd.Series
) -> Tuple[np.ndarray, int, float, float]:
    """
    Détecte les valeurs aberrantes par la règle IQR (méthode non-paramétrique).

    Paramètres
    ----------
    data : pd.Series
        Série de données à analyser (peut contenir des NaN)

    Retourne
    --------
    outliers_mask : np.ndarray (bool)
        Masque booléen aligné sur data.index (True = outlier)
    n_outliers : int
        Nombre de valeurs aberrantes détectées
    lower_bound : float
        Borne inférieure = Q1 − 1.5 × IQR (retournée pour visualisations)
    upper_bound : float
        Borne supérieure = Q3 + 1.5 × IQR (retournée pour visualisations)

    Notes
    -----
    Formule :
        IQR = Q3 − Q1
        Outlier si : x < Q1 − 1.5×IQR  OU  x > Q3 + 1.5×IQR

    Avantages :
    - Robuste : ne suppose aucune distribution particulière
    - Moins sensible aux valeurs extrêmes que le Z-score
    - Recommandé si Skewness ∉ [−0.5 ; 0.5]

    La fonction retourne les bornes (lb, ub) pour les réutiliser
    directement dans les visualisations boxplots sans recalcul redondant.
    L'alignement sur l'index original gère les NaN (mappés à False).

    Exemple
    -------
    >>> mask, n, lb, ub = detect_outliers_iqr(df_train['sensor_11'])
    >>> print(f"Outliers: {n} | Bornes: [{lb:.3f}, {ub:.3f}]")
    >>> outlier_vals = df_train['sensor_11'][mask]
    """
    data_clean = data.dropna()
    Q1  = data_clean.quantile(0.25)
    Q3  = data_clean.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers_mask = (data_clean < lower_bound) | (data_clean > upper_bound)

    # Réalignement index-safe sur l'index original (NaN → False)
    full_mask = pd.Series(False, index=data.index)
    full_mask.loc[data_clean.index] = outliers_mask

    return full_mask.values, int(outliers_mask.sum()), float(lower_bound), float(upper_bound)


def detect_outliers_zscore(
        data: pd.Series,
        threshold: float = 3.0
) -> Tuple[np.ndarray, int]:
    """
    Détecte les valeurs aberrantes par la méthode Z-score (paramétrique).

    Paramètres
    ----------
    data : pd.Series
        Série de données à analyser (peut contenir des NaN)
    threshold : float
        Seuil de détection en nombre d'écarts-types (défaut : 3.0)

    Retourne
    --------
    outliers_mask : np.ndarray (bool)
        Masque booléen aligné sur data.index (True = outlier)
    n_outliers : int
        Nombre de valeurs aberrantes détectées

    Notes
    -----
    Formule :
        z = (x − μ) / σ
        Outlier si : |z| > threshold

    Limitations :
    - Suppose la normalité des données (vérifier skewness avant usage)
    - Sensible aux valeurs extrêmes qui perturbent μ et σ
    - Préférer IQR si Skewness ∉ [−0.5 ; 0.5]

    Recommandation :
    Utiliser uniquement si |Skewness| < 0.5 et |Kurtosis| < 1.

    Exemple
    -------
    >>> # Vérifier normalité d'abord
    >>> from scipy.stats import skew
    >>> if abs(skew(data)) < 0.5:
    ...     mask, n = detect_outliers_zscore(data, threshold=3.0)
    ...     print(f"{n} outliers Z-score détectés")
    """
    data_clean    = data.dropna()
    z_scores      = np.abs(stats.zscore(data_clean))
    outliers_mask = z_scores > threshold

    # Réalignement index-safe sur l'index original
    full_mask = pd.Series(False, index=data.index)
    full_mask.loc[data_clean.index] = outliers_mask

    return full_mask.values, int(outliers_mask.sum())


# =============================================================================
# FEATURES STATISTIQUES SUR FENÊTRE GLISSANTE
# =============================================================================

def compute_window_features(
        df: pd.DataFrame,
        sensors: List[str],
        window: int = WINDOW_SIZE
) -> pd.DataFrame:
    """
    Extrait 5 features statistiques sur fenêtre glissante W pour chaque capteur.

    Paramètres
    ----------
    df : pd.DataFrame
        DataFrame contenant engine_id, cycle et les capteurs à traiter
    sensors : List[str]
        Capteurs à traiter
    window : int
        Taille de la fenêtre glissante en cycles (défaut : WINDOW_SIZE = 30)

    Retourne
    --------
    df_features : pd.DataFrame
        DataFrame enrichi avec 5 nouvelles colonnes par capteur :
        {sensor}_rms | {sensor}_crest | {sensor}_p2p
        {sensor}_entropy | {sensor}_clearance

    Notes
    -----
    GROUPBY OBLIGATOIRE — CORRECTION MAJEURE :
    Le calcul est effectué par groupby('engine_id').transform() pour que
    la fenêtre glissante soit appliquée INDÉPENDAMMENT par moteur.
    Sans groupby (erreur de B), la fenêtre glissante traverse les frontières
    entre moteurs : le premier cycle du moteur i+1 inclut les derniers cycles
    du moteur i dans sa fenêtre → features incorrectes et fuite de données.

    JUSTIFICATION W = 30 cycles :
    - Aligné sur le seuil de classification critique (RUL ≤ 30)
    - Cohérent avec la littérature FD004 (Babu et al., 2016 ; Li et al., 2018)
    - Correspond à ~12–15% de la durée de vie moyenne (~200 cycles)

    FEATURES ET INTERPRÉTATION MÉTIER :
    ┌──────────────────┬───────────────────────────┬─────────────────────┬────────┐
    │ Feature          │ Expression                │ Interprétation      │ Signal │
    ├──────────────────┼───────────────────────────┼─────────────────────┼────────┤
    │ RMS              │ √(1/N Σxᵢ²)               │ Énergie globale     │ ↑      │
    │ Crest Factor     │ max|x| / RMS              │ Pics transitoires   │ ↑      │
    │ Peak-to-Peak     │ max(x) − min(x)           │ Amplitude totale    │ ↑      │
    │ Entropie (log₂)  │ −Σ P(xᵢ) log₂ P(xᵢ)     │ Complexité (bits)   │ ↑      │
    │ Clearance Factor │ max|x| / (mean√|xᵢ|)²    │ Usure roulements    │ ↓      │
    └──────────────────┴───────────────────────────┴─────────────────────┴────────┘

    PHASES DU CYCLE DE VIE (courbe baignoire) :
    - Jeunesse  (run-in)   : λ(t) ↓  → Kurtosis ↑, Skewness ↑
    - Maturité  (useful)   : λ(t) =  → RMS stable, Entropie ≈ cte
    - Vieillissement (wear): λ(t) ↑  → Clearance ↓, RMS ↑, Entropie ↑

    ENTROPIE log₂ (bits) :
    Les bits sont le standard Shannon, comparables à la littérature FD004.

    Exemple
    -------
    >>> df_feat = compute_window_features(df_train, sensors_keep, window=30)
    >>> print(f"Nouvelles features : {len(sensors_keep) * 5}")
    >>> print(df_feat['sensor_11_rms'].corr(df_feat['RUL']))
    """
    print(f"\n[FEATURES] Extraction (W={window}) — {len(sensors)} capteurs × 5 features...")
    df_features = df.copy()

    for sensor in sensors:

        # --- 1. RMS : Root Mean Square ---
        # Mesure l'énergie globale du signal sur la fenêtre
        # Augmente progressivement avec la dégradation (vibrations croissantes)
        df_features[f'{sensor}_rms'] = (
            df_features.groupby('engine_id')[sensor]
                       .transform(lambda x: x.rolling(window=window, min_periods=1)
                                             .apply(lambda w: np.sqrt(np.mean(w**2)), raw=True))
        )

        # --- 2. Crest Factor (Facteur de crête) ---
        # Ratio pic/RMS — détecte les impacts transitoires (défauts précoces)
        # Valeur élevée → chocs mécaniques anormaux, dégradation naissante
        def _crest(w: np.ndarray) -> float:
            rms = np.sqrt(np.mean(w**2))
            return float(np.max(np.abs(w)) / rms) if rms > 1e-10 else 0.0

        df_features[f'{sensor}_crest'] = (
            df_features.groupby('engine_id')[sensor]
                       .transform(lambda x: x.rolling(window=window, min_periods=1)
                                             .apply(_crest, raw=True))
        )

        # --- 3. Peak-to-Peak (Amplitude crête-à-crête) ---
        # Étendue du signal sur la fenêtre — augmente avec les instabilités
        rolling_max = (df_features.groupby('engine_id')[sensor]
                                   .transform(lambda x: x.rolling(window=window, min_periods=1).max()))
        rolling_min = (df_features.groupby('engine_id')[sensor]
                                   .transform(lambda x: x.rolling(window=window, min_periods=1).min()))
        df_features[f'{sensor}_p2p'] = rolling_max - rolling_min

        # --- 4. Entropie de Shannon (log₂ — bits)   ---
        # Mesure la complexité et l'imprévisibilité du signal
        # Augmente avec la dégradation (signal moins régulier)
        # log₂ conforme au standard Shannon — comparable à la littérature FD004
        def _shannon_bits(w: np.ndarray) -> float:
            if len(w) < 3:
                return 0.0
            # Discrétisation pour estimer la distribution empirique
            hist, _ = np.histogram(w, bins=min(10, len(w)), density=True)
            hist = hist[hist > 0]   # Retirer bins vides (log2(0) indéfini)
            # H = −Σ p(x) log₂ p(x) — entropie de Shannon en bits
            return float(-np.sum(hist * np.log2(hist + 1e-10)))

        df_features[f'{sensor}_entropy'] = (
            df_features.groupby('engine_id')[sensor]
                       .transform(lambda x: x.rolling(window=window, min_periods=3)
                                             .apply(_shannon_bits, raw=True))
        )

        # --- 5. Clearance Factor (Facteur de dégagement) ---
        # Indicateur spécifique pour l'usure des roulements
        # Formule : xₚ / [(1/N)Σ√|xᵢ|]²
        # Diminue progressivement avec l'usure → signal d'alerte précoce
        def _clearance(w: np.ndarray) -> float:
            peak      = np.max(np.abs(w))
            sqrt_mean = np.mean(np.sqrt(np.abs(w)))
            return float(peak / (sqrt_mean ** 2)) if sqrt_mean > 1e-10 else np.nan

        df_features[f'{sensor}_clearance'] = (
            df_features.groupby('engine_id')[sensor]
                       .transform(lambda x: x.rolling(window=window, min_periods=3)
                                             .apply(_clearance, raw=True))
        )

    # Remplissage des NaN résiduels (début de série, fenêtre insuffisante)
    feature_suffixes = ['_rms', '_crest', '_p2p', '_entropy', '_clearance']
    feature_cols = [c for c in df_features.columns
                    if any(c.endswith(s) for s in feature_suffixes)]
    df_features[feature_cols] = (
        df_features[feature_cols]
        .fillna(method='bfill')   # Backfill : propager vers le passé
        .fillna(0)                # Zéro si backfill impossible (tout NaN)
    )

    print(f"[OK] {len(sensors)} × 5 = {len(sensors) * 5} nouvelles colonnes créées")
    return df_features


# =============================================================================
# NORMALISATION ET SPLIT
# =============================================================================

def normalize_and_split(
        df_train: pd.DataFrame,
        features: List[str],
        test_size: float = 0.2,
        random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object, np.ndarray, np.ndarray]:
    """
    Normalise les features et segmente train/validation par engine_id.

    IMPORTANT : Le split se fait par engine_id (pas par lignes) pour préserver
    la structure temporelle des séries et éviter la fuite de données.
    StandardScaler fitté UNIQUEMENT sur le train set (pas fit sur validation).

    Paramètres
    ----------
    df_train : pd.DataFrame
        DataFrame d'entraînement complet (avec colonne RUL)
    features : List[str]
        Liste des features à normaliser
    test_size : float
        Proportion de moteurs pour la validation (défaut : 0.20)
    random_state : int
        Graine aléatoire pour la reproductibilité (défaut : 42)

    Retourne
    --------
    X_train, X_val : np.ndarray
        Features normalisées (train et validation)
    y_train, y_val : np.ndarray
        Labels binaires (0 = sain RUL>30, 1 = critique RUL≤30)
    scaler : StandardScaler
        Scaleur fitté sur le train (à conserver pour transformer le test set)
    train_engines, val_engines : np.ndarray
        engine_id des moteurs dans chaque split

    Notes
    -----
    Stratification sur le label dominant par moteur (max de label_critique)
    pour assurer une représentation équilibrée des moteurs critiques.

    Exemple
    -------
    >>> X_tr, X_val, y_tr, y_val, scaler, eng_tr, eng_val = \\
    ...     normalize_and_split(df_train_feat, feature_cols, test_size=0.2)
    >>> import joblib
    >>> joblib.dump(scaler, 'outputs/models/scaler.pkl')
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    df_train = df_train.copy()

    # Création du label binaire : RUL ≤ seuil → Critique (1), sinon Sain (0)
    df_train['label_critique'] = (df_train['RUL'] <= RUL_THRESHOLD).astype(int)

    # Split par engine_id — anti-leakage temporel
    unique_engines = df_train['engine_id'].unique()
    # Stratification sur le label dominant par moteur
    engine_labels  = df_train.groupby('engine_id')['label_critique'].max().values

    train_engines, val_engines = train_test_split(
        unique_engines,
        test_size=test_size,
        stratify=engine_labels,
        random_state=random_state
    )

    # Sélection des lignes correspondantes à chaque split
    df_tr = df_train[df_train['engine_id'].isin(train_engines)]
    df_va = df_train[df_train['engine_id'].isin(val_engines)]

    # Extraction des matrices features et labels
    X_train_raw = df_tr[features].values
    X_val_raw   = df_va[features].values
    y_train     = df_tr['label_critique'].values
    y_val       = df_va['label_critique'].values

    # Normalisation StandardScaler
    # FIT uniquement sur train — TRANSFORM sur train ET validation
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val   = scaler.transform(X_val_raw)       # transform seulement (pas fit)

    print(f"[SPLIT] Train : {len(train_engines)} moteurs ({len(df_tr):,} obs.) "
          f"| Val : {len(val_engines)} moteurs ({len(df_va):,} obs.)")
    print(f"        Labels Train — Sain: {(y_train==0).sum():,} | Critique: {(y_train==1).sum():,}")
    print(f"        Labels Val   — Sain: {(y_val==0).sum():,}   | Critique: {(y_val==1).sum():,}")

    return X_train, X_val, y_train, y_val, scaler, train_engines, val_engines


# =============================================================================
# UTILITAIRES DE SORTIE
# =============================================================================

def setup_output_dirs() -> None:
    """
    Crée les répertoires de sortie s'ils n'existent pas déjà.

    Répertoires créés :
    - outputs/figures/  → Visualisations matplotlib (.png)
    - outputs/reports/  → Tableaux CSV (statistiques, outliers, corrélations)
    - outputs/models/   → Modèles sérialisés (.pkl)
    """
    for d in [OUTPUT_DIR, REPORTS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)
    print(f"[OK] Répertoires de sortie prêts : {OUTPUT_DIR} | {REPORTS_DIR} | {MODELS_DIR}")


def save_figure(
        fig: plt.Figure,
        filename: str,
        dpi: int = 200,
        tight: bool = True
) -> None:
    """
    Sauvegarde une figure matplotlib dans outputs/figures/ et la ferme.

    Paramètres
    ----------
    fig : plt.Figure
        Figure matplotlib à sauvegarder
    filename : str
        Nom du fichier sans extension (.png ajouté automatiquement)
    dpi : int
        Résolution en points par pouce (défaut : 150)
    tight : bool
        Applique tight_layout() si True — évite les chevauchements de labels

    Notes
    -----
    La figure est fermée après sauvegarde (plt.close) pour libérer la mémoire.
    Le fond blanc est forcé (facecolor='white') pour tous les exports.
    tight_layout peut échouer sur certaines configurations complexes
    (figures avec add_axes manuels) — l'exception est capturée silencieusement.
    """
    if tight:
        try:
            fig.tight_layout()
        except Exception:
            pass    # tight_layout peut échouer sur figures avec axes manuels
    filepath = os.path.join(OUTPUT_DIR, f"{filename}.png")
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"  → Figure sauvegardée : {filepath}")
    plt.close(fig)


# =============================================================================
# STYLE GRAPHIQUE GLOBAL
# =============================================================================

def setup_plot_style() -> None:
    """
    Configure le style global des graphiques matplotlib + seaborn.

    Appeler une seule fois au début du script principal, avant tout plt.xxx().
    Pour obtenir la palette de couleurs SAMP, appeler get_color_palette().

    -----
    Intègre sns.set_style() + sns.set_context() pour cohérence totale avec
    les graphiques seaborn (violinplot, pairplot, heatmap).
    Sans ces deux appels, seaborn ignore les rcParams matplotlib.

    Séparation setup_plot_style() / get_color_palette() :
    - setup_plot_style() : configure rcParams + seaborn (effets globaux)
    - get_color_palette() : retourne le dictionnaire de couleurs SAMP
    Principe de responsabilité unique (SRP).

    Exemple
    -------
    >>> setup_plot_style()
    >>> COLORS = get_color_palette()
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, y, color=COLORS['primary'])
    """
    # Contexte seaborn — complète matplotlib rcParams pour la cohérence globale
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.1)

    # Paramètres matplotlib globaux
    plt.rcParams.update({
        'figure.facecolor':  'white',
        'axes.facecolor':    '#f8f9fa',
        'axes.grid':         True,
        'grid.alpha':        0.4,
        'grid.color':        '#cccccc',
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'font.family':       'sans-serif',
        'font.size':         12,
        'axes.titlesize':    15,
        'axes.titleweight':  'bold',
        'axes.labelsize':    13,
        'xtick.labelsize':   11,
        'ytick.labelsize':   11,
        'legend.fontsize':   11,
        'legend.framealpha': 0.85,
        'figure.dpi':        100,
    })


def get_color_palette() -> Dict[str, str]:
    """
    Retourne la palette de couleurs SAMP.

    Retourne
    --------
    Dict[str, str]
        Clés sémantiques :
        - primary   : Bleu marine foncé  — titres, lignes principales
        - secondary : Orange industriel  — accents, highlights
        - success   : Vert              — état sain, validation OK
        - danger    : Rouge             — état critique, alertes
        - warning   : Jaune-orange      — avertissements
        - info      : Bleu clair        — informations secondaires
        - neutral   : Gris             — éléments de fond, secondaires

    Exemple
    -------
    >>> COLORS = get_color_palette()
    >>> ax.scatter(x_sain, y_sain, color=COLORS['success'], label='Sain')
    >>> ax.scatter(x_crit, y_crit, color=COLORS['danger'],  label='Critique')
    """
    return {
        'primary':   '#1a3a5c',   # Bleu marine foncé
        'secondary': '#e67e22',   # Orange industriel
        'success':   '#27ae60',   # Vert (sain)
        'danger':    '#c0392b',   # Rouge (critique)
        'warning':   '#f39c12',   # Jaune (alerte)
        'info':      '#2980b9',   # Bleu clair (info)
        'neutral':   '#7f8c8d',   # Gris neutre
    }


def set_plot_style() -> Dict[str, str]:
    """

    Appelle setup_plot_style() + get_color_palette() en une seule instruction.
    Conservé pour éviter de modifier les scripts existants.

    Retourne
    --------
    Dict[str, str]
        Palette de couleurs SAMP (identique à get_color_palette())

    Notes
    -----
    Préférer setup_plot_style() + get_color_palette() séparément
    pour un code plus lisible et modulaire (principe SRP).
    """
    setup_plot_style()
    return get_color_palette()


# =============================================================================
# FIN DE utils.py
# =============================================================================
