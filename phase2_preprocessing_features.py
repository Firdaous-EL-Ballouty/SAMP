"""
=============================================================================
SAMP : Système d'Aide à la Maintenance Prédictive
phase2_preprocessing_features.py : Prétraitement & Analyse Statistique
=============================================================================
Dataset : NASA C-MAPSS FD004
Auteur  : SAMP Project - ASSELGUI Omar, BALLOUTI Zakaria, EL BALLOUTY Firdaous, GHAILAN Wijdane, ZAIRI Nada.

Structure :
    2.1 : Chargement et structuration
    2.2 : Statistiques descriptives complètes (21 capteurs + op_settings + RUL)
    2.3 : Filtrage des capteurs constants
    2.4 : Détection des valeurs aberrantes (IQR + Z-score + visualisations)
    2.5 : Extraction features statistiques (W=30, 5 features/capteur)
    2.6 : Corrélation Pearson + p-values + multicolinéarité
    2.7 : Visualisations exploratoires avancées (K=6, Kruskal-Wallis, CDF)
    main() : Orchestration + résumé final + roadmap
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

# Import depuis utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    # Constantes
    COLUMN_NAMES, SENSOR_COLS, OP_SETTING_COLS,
    VARIANCE_THRESHOLD, WINDOW_SIZE, RUL_THRESHOLD,
    OUTPUT_DIR, REPORTS_DIR,
    SENSOR_LABELS, SENSOR_FAMILIES, sensor_title, chunk_list,
    # Chargement et RUL
    load_dataset, compute_RUL, join_test_RUL,
    # Analyse statistique (réutilisables depuis phase3/phase4)
    filter_constant_sensors,
    compute_descriptive_stats,
    detect_outliers_iqr,
    detect_outliers_zscore,
    # Feature engineering
    compute_window_features,
    normalize_and_split,
    # Utilitaires de sortie
    setup_output_dirs, save_figure,
    # Style graphique
    setup_plot_style, get_color_palette,
)

# Initialisation du style graphique global
setup_plot_style()
COLORS = get_color_palette()

# =============================================================================
# CHEMINS DES FICHIERS DE DONNÉES
# =============================================================================

DATA_DIR   = 'data'
TRAIN_PATH = os.path.join(DATA_DIR, 'train_FD004.txt')
TEST_PATH  = os.path.join(DATA_DIR, 'test_FD004.txt')
RUL_PATH   = os.path.join(DATA_DIR, 'RUL_FD004.txt')


# =============================================================================
# SECTION 2.1 — CHARGEMENT ET STRUCTURATION
# =============================================================================

def section_21_load_data() -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Charge FD004 et calcule le RUL pour train et test sets.

    Retourne
    --------
    df_train   : pd.DataFrame  — 61 249 obs., 28 col., RUL calculé, event=1
    df_test    : pd.DataFrame  — 41 214 obs., 28 col., RUL rétro-propagé, event=0
    rul_values : np.ndarray    — 249 valeurs RUL réels (pour artefacts Phase 3)

    Notes
    -----
    FD004 est le dataset le plus complexe de la suite C-MAPSS :
    - 6 régimes opératoires (altitude, Mach, TRA)
    - 2 modes de panne (dégradation HPC + dégradation Fan)
    - 249 moteurs en train, 248 en test
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.1 : CHARGEMENT ET STRUCTURATION DES DONNÉES")
    print("=" * 80)

    df_train, df_test, rul_values = load_dataset(TRAIN_PATH, TEST_PATH, RUL_PATH)
    df_train = compute_RUL(df_train)
    df_test  = join_test_RUL(df_test, rul_values)

    # --- Tableau de synthèse enrichi ---
    # Inclut durées de vie min/max/moy
    print("\n  Résumé du dataset FD004 :")
    print(f"  {'Grandeur':<42} {'Train':>10} {'Test':>10}")
    print("  " + "─" * 64)
    summary_rows = {
        'Nombre de moteurs':              (df_train['engine_id'].nunique(),
                                           df_test['engine_id'].nunique()),
        "Nombre total d'observations":    (df_train.shape[0],
                                           df_test.shape[0]),
        'Durée de vie min (cycles)':      (df_train.groupby('engine_id')['cycle'].max().min(),
                                           df_test.groupby('engine_id')['cycle'].max().min()),
        'Durée de vie max (cycles)':      (df_train.groupby('engine_id')['cycle'].max().max(),
                                           df_test.groupby('engine_id')['cycle'].max().max()),
        'Durée de vie moyenne (cycles)':  (df_train.groupby('engine_id')['cycle'].max().mean(),
                                           df_test.groupby('engine_id')['cycle'].max().mean()),
        'RUL min (cycles)':               (df_train['RUL'].min(),  df_test['RUL'].min()),
        'RUL max (cycles)':               (df_train['RUL'].max(),  df_test['RUL'].max()),
        'RUL moyen (cycles)':             (df_train['RUL'].mean(), df_test['RUL'].mean()),
        'Moteurs avec panne observée':    (f"{df_train['event'].sum()} (100%)", "0 (censurés)"),
    }
    for key, (v_tr, v_te) in summary_rows.items():
        if isinstance(v_tr, float):
            print(f"  {key:<42} {v_tr:>10.1f} {v_te:>10.1f}")
        elif isinstance(v_tr, str):
            print(f"  {key:<42} {v_tr:>10} {v_te:>10}")
        else:
            print(f"  {key:<42} {v_tr:>10,} {v_te:>10,}")
    print("  " + "─" * 64)

    # Vérification doublons
    dup_tr = df_train.duplicated().sum()
    dup_te = df_test.duplicated().sum()
    print(f"\n  Doublons : Train: {dup_tr} | Test: {dup_te}")

    # Visualisation
    _plot_lifetime_distribution(df_train, df_test)

    print("\n✅ SECTION 2.1 TERMINÉE")
    return df_train, df_test, rul_values


def _plot_lifetime_distribution(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    """Histogramme+KDE train & test superposés + boxplot comparatif."""
    train_lt = df_train.groupby('engine_id')['cycle'].max()
    test_lt  = df_test.groupby('engine_id')['cycle'].max()

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle('Distribution des Durées de Vie : Train vs Test FD004',
                 fontsize=14, fontweight='bold', color=COLORS['primary'])
    gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1])

    # Histogramme + KDE superposés : train et test
    ax1 = fig.add_subplot(gs[0])
    for data, lbl, col in [(train_lt, f'Train (249)', COLORS['primary']),
                            (test_lt,  f'Test (248)',  COLORS['secondary'])]:
        ax1.hist(data, bins=25, density=True, alpha=0.55,
                 color=col, edgecolor='white', linewidth=1, label=lbl)
        kde = stats.gaussian_kde(data, bw_method='scott')
        x   = np.linspace(data.min() - 10, data.max() + 10, 300)
        ax1.plot(x, kde(x), color=col, linewidth=2.5)
        ax1.axvline(data.mean(), color=col, linestyle='--', linewidth=1.8,
                    label=f'μ {lbl.split()[0]} = {data.mean():.0f}')
    ax1.set_xlabel('Nombre de cycles (durée de vie observée)')
    ax1.set_ylabel('Densité de probabilité')
    ax1.set_title('Histogramme + KDE (train et test)')
    ax1.legend(fontsize=9, framealpha=0.9)

    # Boxplot comparatif
    ax2 = fig.add_subplot(gs[1])
    bp = ax2.boxplot([train_lt, test_lt], labels=['Train', 'Test'],
                     patch_artist=True, widths=0.55, showmeans=True, meanline=True)
    for box, col in zip(bp['boxes'], [COLORS['primary'], COLORS['secondary']]):
        box.set_facecolor(col)
        box.set_alpha(0.6)
    ax2.set_ylabel('Nombre de cycles')
    ax2.set_title('Comparaison statistique')

    save_figure(fig, 'phase2_21_distribution_durees_vie')


# =============================================================================
# SECTION 2.2 : STATISTIQUES DESCRIPTIVES
# =============================================================================

def section_22_descriptive_stats(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    Statistiques descriptives pour les 21 capteurs + op_settings + RUL.

    Retourne
    --------
    stats_df : pd.DataFrame : 24 variables × 17 indicateurs
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.2 : STATISTIQUES DESCRIPTIVES COMPLÈTES")
    print("=" * 80)

    #  RUL inclus dans l'analyse
    cols = SENSOR_COLS + OP_SETTING_COLS + ['RUL']
    stats_df = compute_descriptive_stats(df_train, cols)

    csv_path = os.path.join(REPORTS_DIR, 'phase2_22_statistiques_descriptives.csv')
    stats_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[OK] Rapport : {csv_path}")
    print(f"     {len(stats_df)} variables × 17 indicateurs (y compris RUL)")

    # --- Interprétations détaillées ---
    print("\n" + "─" * 80)
    print("  INTERPRÉTATIONS STATISTIQUES")
    print("─" * 80)

    # CV
    cv_faible = stats_df[stats_df['CV (%)'].fillna(100) <  10]['Variable'].tolist()
    cv_modere = stats_df[(stats_df['CV (%)'].fillna(-1) >= 10) &
                          (stats_df['CV (%)'].fillna(-1) <= 30)]['Variable'].tolist()
    cv_fort   = stats_df[stats_df['CV (%)'].fillna(-1)  >  30]['Variable'].tolist()
    print(f"\nCV (σ/μ × 100%) :")
    print(f"   Faible (<10%)   : {len(cv_faible)} variables → signal stable")
    print(f"   Modéré (10-30%) : {len(cv_modere)} variables → signal utile")
    print(f"   Fort (>30%)     : {len(cv_fort)} variables → bruité ou multi-régime")

    # Skewness
    sk_g = stats_df[stats_df['Skewness'] < -0.5]['Variable'].tolist()
    sk_s = stats_df[(stats_df['Skewness'] >= -0.5) & (stats_df['Skewness'] <= 0.5)]['Variable'].tolist()
    sk_d = stats_df[stats_df['Skewness'] >  0.5]['Variable'].tolist()
    print(f"\nSkewness :")
    print(f"   Queue gauche (Skew<-0.5) : {len(sk_g)} | Symétrique : {len(sk_s)} | Queue droite : {len(sk_d)}")

    # Kurtosis
    ku_l = stats_df[stats_df['Kurtosis'] >  0.5]['Variable'].tolist()
    ku_m = stats_df[(stats_df['Kurtosis'] >= -0.5) & (stats_df['Kurtosis'] <= 0.5)]['Variable'].tolist()
    ku_p = stats_df[stats_df['Kurtosis'] < -0.5]['Variable'].tolist()
    print(f"\nKurtosis (excès) :")
    print(f"   Leptokurtique (>0.5)    : {len(ku_l)} : queues lourdes (outliers naturels)")
    print(f"   Mésokurtique [-0.5,0.5] : {len(ku_m)} : proche normale")
    print(f"   Platykurtique (<-0.5)   : {len(ku_p)} : distribution aplatie")
    print(f"\n   ⚠ Kurt > 0.5 → outliers naturels → décision conservation Section 2.4")

    # Test Jarque-Bera (5 capteurs)
    print(f"\n🔬 Test Jarque-Bera (5 capteurs) - H0 : normalité | α = 0.05")
    normal_count = 0
    for sensor in SENSOR_COLS[:5]:
        jb_stat, p_val = stats.jarque_bera(df_train[sensor].dropna())
        is_normal = "✅ OUI" if p_val > 0.05 else "❌ NON"
        if p_val > 0.05:
            normal_count += 1
        print(f"   {sensor:12s} : JB = {jb_stat:9.2f} | p = {p_val:.4f} → Normal ? {is_normal}")
    print(f"   → {normal_count}/5 normaux → Préférer IQR (robuste) pour détection outliers")

    # Visualisations
    _plot_stats_heatmap(stats_df)
    _plot_sensor_distributions(df_train)

    print("\n✅ SECTION 2.2 TERMINÉE")
    return stats_df


def _plot_stats_heatmap(stats_df: pd.DataFrame) -> None:
    """Heatmap double (valeurs brutes + normalisées) des statistiques capteurs."""
    sensor_stats = (stats_df[stats_df['Variable'].str.startswith('sensor_')]
                    .set_index('Variable'))
    num_cols     = ['Moyenne (μ)', 'Écart-type (σ)', 'CV (%)', 'Skewness', 'Kurtosis']
    heatmap_data = sensor_stats[num_cols].copy()
    heatmap_norm = heatmap_data.apply(
        lambda c: (c - c.min()) / (c.max() - c.min() + 1e-10))

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.suptitle('Statistiques Descriptives des Capteurs : FD004',
                 fontsize=14, fontweight='bold', color=COLORS['primary'])

    for ax, data, title, cmap in [
        (axes[0], heatmap_data, 'Valeurs brutes',     'coolwarm'),
        (axes[1], heatmap_norm, 'Normalisées [0–1]',  'YlOrRd'),
    ]:
        sns.heatmap(data, ax=ax, cmap=cmap, annot=True, fmt='.2f',
                    linewidths=0.5, linecolor='white', cbar_kws={'shrink': 0.8})
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=30)

    save_figure(fig, 'phase2_22a_heatmap_statistiques')


def _plot_sensor_distributions(df_train: pd.DataFrame) -> None:
    """Histogramme + KDE des capteurs, une image par famille physique
    (<= 4 capteurs par image) pour garantir des sous-figures lisibles."""
    for key, fam_name, sensors in SENSOR_FAMILIES:
        n      = len(sensors)
        ncols  = 2 if n > 1 else 1
        nrows  = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(13, 4.6 * nrows),
                                 constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(-1)
        fig.suptitle(fam_name, fontsize=17, fontweight='bold', color=COLORS['primary'])

        for i, sensor in enumerate(sensors):
            ax   = axes[i]
            data = df_train[sensor].dropna()
            var  = data.var()

            if var < VARIANCE_THRESHOLD:
                ax.text(0.5, 0.5, f'Capteur constant\nvariance = {var:.2e}',
                        transform=ax.transAxes, ha='center', va='center',
                        fontsize=13, color=COLORS['danger'],
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffe0e0'))
            else:
                n_bins = max(30, int(1 + 3.3 * np.log10(len(data))))
                ax.hist(data, bins=n_bins, density=True, alpha=0.55,
                        color=COLORS['info'], edgecolor='white', linewidth=0.3)
                try:
                    kde = stats.gaussian_kde(data, bw_method='silverman')
                    xk  = np.linspace(data.min(), data.max(), 200)
                    ax.plot(xk, kde(xk), color=COLORS['secondary'],
                            linewidth=2.2, label='KDE')
                except Exception:
                    pass
                ax.axvline(data.mean(), color=COLORS['danger'], linestyle='--',
                           linewidth=1.6, label='Moyenne')
                ax.legend(framealpha=0.85)

            ax.set_title(sensor_title(sensor), color=COLORS['primary'])
            ax.set_ylabel('Densité')
            ax.set_xlabel('Valeur')

        for j in range(n, len(axes)):
            axes[j].set_visible(False)

        save_figure(fig, f'phase2_22b_dist_{key}', tight=False)


# =============================================================================
# SECTION 2.3 : FILTRAGE CAPTEURS CONSTANTS
# =============================================================================

def section_23_filter_constant_sensors(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Filtre les capteurs constants (σ² < 1e-6 OU unique_count = 1).
    Applique le filtrage sur train ET test.

    Retourne
    --------
    df_train_filtered, df_test_filtered : pd.DataFrame
    sensors_keep : List[str]
    sensors_drop : List[str]
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.3 : FILTRAGE DES CAPTEURS CONSTANTS")
    print("=" * 80)

    # Appel explicite avec sensors=SENSOR_COLS (paramètre flexible de A)
    sensors_keep, sensors_drop, variance_report = filter_constant_sensors(
        df_train, sensors=SENSOR_COLS, threshold=VARIANCE_THRESHOLD
    )

    # Sauvegarde du rapport de variance
    csv_path = os.path.join(REPORTS_DIR, 'phase2_23_capteurs_constants.csv')
    variance_report.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[OK] Rapport variance : {csv_path}")

    # Filtrage des deux sets
    df_train_filtered = df_train.drop(columns=sensors_drop, errors='ignore')
    df_test_filtered  = df_test.drop(columns=sensors_drop,  errors='ignore')
    print(f"[OK] Colonnes train : {len(df_train.columns)} → {len(df_train_filtered.columns)}")
    print(f"[OK] Colonnes test  : {len(df_test.columns)} → {len(df_test_filtered.columns)}")

    # Visualisation barplot double échelle
    _plot_variance_barplot(df_train, sensors_keep, sensors_drop)

    print("\n✅ SECTION 2.3 TERMINÉE")
    return df_train_filtered, df_test_filtered, sensors_keep, sensors_drop


def _plot_variance_barplot(df_train: pd.DataFrame,
                            sensors_keep: List[str],
                            sensors_drop: List[str]) -> None:
    """Barplot double échelle (linéaire + log) de la variance par capteur."""
    variances = df_train[SENSOR_COLS].var().sort_values()
    colors_bar = [COLORS['danger'] if s in sensors_drop else COLORS['success']
                  for s in variances.index]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Variance des Capteurs : Double Échelle (Linéaire / Log)',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    for ax, use_log, title in [
        (axes[0], False, 'Échelle linéaire'),
        (axes[1], True,  'Échelle logarithmique'),
    ]:
        ax.barh(variances.index, variances.values, color=colors_bar, alpha=0.8)
        if use_log:
            ax.set_xscale('log')
            ax.axvline(VARIANCE_THRESHOLD, color='black', linestyle='--',
                       linewidth=1.8, label=f'Seuil σ² = {VARIANCE_THRESHOLD:.0e}')
            ax.legend(fontsize=9)
        ax.set_xlabel('Variance (σ²)')
        ax.set_title(title)
        ax.grid(axis='x', alpha=0.3)

    # Légende couleur
    patches = [mpatches.Patch(color=COLORS['danger'],  label=f'Constant supprimé ({len(sensors_drop)})'),
               mpatches.Patch(color=COLORS['success'], label=f'Informatif conservé ({len(sensors_keep)})')]
    fig.legend(handles=patches, loc='lower center', ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    save_figure(fig, 'phase2_23_variance_capteurs')


# =============================================================================
# SECTION 2.4 : DÉTECTION DES VALEURS ABERRANTES
# =============================================================================

def section_24_detect_outliers(
        df_train_filtered: pd.DataFrame,
        sensors_keep: List[str]
) -> pd.DataFrame:
    """
    Détecte les outliers par IQR et Z-score sur les capteurs informatifs.
    Inclut les bornes IQR dans le rapport pour les visualisations.

    Retourne
    --------
    outlier_df : pd.DataFrame : Rapport complet (avec Borne_inf/sup_IQR)
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.4 : DÉTECTION DES VALEURS ABERRANTES (OUTLIERS)")
    print("=" * 80)

    results = []
    for sensor in sensors_keep:
        data = df_train_filtered[sensor].dropna()

        # detect_outliers_iqr retourne 4 valeurs (bornes incluses)
        mask_iqr, n_iqr, lb, ub = detect_outliers_iqr(data)
        mask_z,   n_z            = detect_outliers_zscore(data, threshold=3.0)
        n = len(data)

        results.append({
            'Capteur':          sensor,
            'N_observations':   n,
            'Outliers_IQR (n)': n_iqr,
            'Outliers_IQR (%)': round(n_iqr / n * 100, 3),
            'Outliers_Z (n)':   n_z,
            'Outliers_Z (%)':   round(n_z   / n * 100, 3),
            'Borne_inf_IQR':    round(lb, 4),   # bornes dans le rapport
            'Borne_sup_IQR':    round(ub, 4),
            'Action':           'Conservation (simulation C-MAPSS)',
        })

    outlier_df = pd.DataFrame(results)

    csv_path = os.path.join(REPORTS_DIR, 'phase2_24_outliers_detection.csv')
    outlier_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[OK] Rapport : {csv_path}")

    total_iqr = outlier_df['Outliers_IQR (n)'].sum()
    total_z   = outlier_df['Outliers_Z (n)'].sum()
    n_total   = len(df_train_filtered)
    print(f"\nOutliers IQR    : {total_iqr:,} ({total_iqr/n_total*100:.2f}% du train)")
    print(f"   Outliers Z-score: {total_z:,}   ({total_z/n_total*100:.2f}% du train)")

    # Justification conservation avec encadré structuré
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║      DÉCISION : CONSERVATION DES OUTLIERS                            ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  1. NATURE DES DONNÉES                                               ║
║     • NASA C-MAPSS : simulations physiques haute-fidélité           ║
║     • Pas d'erreurs de mesure/saisie (données synthétiques)         ║
║     • Les "outliers" = comportements extrêmes RÉELS du système      ║
║                                                                      ║
║  2. SIGNIFICATION PHYSIQUE                                           ║
║     • Outliers = régimes de dégradation critiques (pré-panne)       ║
║     • Supprimer = perte d'info sur les modes de défaillance         ║
║     • Ces observations sont précisément les plus informatives        ║
║                                                                      ║
║  3. ROBUSTESSE DES MODÈLES (Phase 4)                                 ║
║     • Isolation Forest  : robuste par nature (détecte anomalies)    ║
║     • Cox PH            : basé sur rangs (non-paramétrique)          ║
║     • Weibull           : distribution à queue lourde                ║
║     • Logistic Reg.     : atténué par StandardScaler                 ║
║                                                                      ║
║  ACTION : ✅ Conservation | ✅ StandardScaler | ❌ Winsorisation      ║
║  Réf.   : Saxena et al. (2008) | Kuhn & Johnson (2013)              ║
╚══════════════════════════════════════════════════════════════════════╝
""")

    # Visualisations déléguées aux helpers
    _plot_boxplots_outliers(df_train_filtered, sensors_keep, outlier_df)
    _plot_outlier_summary(outlier_df)

    print("\n✅ SECTION 2.4 TERMINÉE : Outliers conservés")
    return outlier_df


def _plot_boxplots_outliers(df_train_filtered: pd.DataFrame,
                             sensors_keep: List[str],
                             outlier_df: pd.DataFrame) -> None:
    """Boxplots des capteurs (outliers IQR en rouge), une image par famille
    physique (<= 4 capteurs) pour rester lisible dans le rapport."""
    for key, fam_name, fam_sensors in SENSOR_FAMILIES:
        sensors = [s for s in fam_sensors if s in sensors_keep]
        if not sensors:
            continue
        n     = len(sensors)
        ncols = 2 if n > 1 else 1
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(12, 4.6 * nrows),
                                 constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(-1)
        fig.suptitle(f'{fam_name} : valeurs aberrantes (IQR)',
                     fontsize=17, fontweight='bold', color=COLORS['primary'])

        for i, sensor in enumerate(sensors):
            ax   = axes[i]
            data = df_train_filtered[sensor].dropna()
            row  = outlier_df[outlier_df['Capteur'] == sensor].iloc[0]

            bp = ax.boxplot(data, patch_artist=True, vert=True, widths=0.5, showfliers=False,
                            medianprops=dict(color=COLORS['primary'], linewidth=2))
            bp['boxes'][0].set_facecolor(COLORS['info'])
            bp['boxes'][0].set_alpha(0.5)

            lb, ub   = row['Borne_inf_IQR'], row['Borne_sup_IQR']
            out_vals = data[(data < lb) | (data > ub)]
            if len(out_vals) > 0:
                spl = out_vals.sample(min(200, len(out_vals)), random_state=42)
                ax.scatter(np.ones(len(spl)), spl, color=COLORS['danger'],
                           s=14, alpha=0.5, zorder=5)

            pct   = row['Outliers_IQR (%)']
            col_t = COLORS['danger'] if pct > 5 else COLORS['primary']
            ax.set_title(f"{sensor_title(sensor)}\n{int(row['Outliers_IQR (n)'])} outliers ({pct:.2f}%)",
                         color=col_t)
            ax.set_ylabel('Valeur')
            ax.set_xticks([])

        for j in range(n, len(axes)):
            axes[j].set_visible(False)

        save_figure(fig, f'phase2_24a_boxplots_{key}', tight=False)


def _plot_outlier_summary(outlier_df: pd.DataFrame) -> None:
    """Barplot comparatif IQR vs Z-score + % outliers par capteur."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Comparaison IQR vs Z-score : Taux d'outliers par capteur",
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    x = np.arange(len(outlier_df))
    w = 0.4
    axes[0].bar(x - w/2, outlier_df['Outliers_IQR (n)'], w,
                label='IQR', color=COLORS['info'], alpha=0.8)
    axes[0].bar(x + w/2, outlier_df['Outliers_Z (n)'],   w,
                label='Z-score', color=COLORS['secondary'], alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(outlier_df['Capteur'], rotation=45, ha='right', fontsize=9)
    axes[0].set_ylabel("Nombre d'outliers")
    axes[0].set_title('Nombre par méthode')
    axes[0].legend()

    bar_cols = [COLORS['danger'] if p > 5 else COLORS['success']
                for p in outlier_df['Outliers_IQR (%)']]
    axes[1].bar(x, outlier_df['Outliers_IQR (%)'], color=bar_cols, alpha=0.8)
    axes[1].axhline(5, color=COLORS['danger'], linestyle='--', linewidth=2,
                    label='Seuil winsorisation typique (5%)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(outlier_df['Capteur'], rotation=45, ha='right', fontsize=9)
    axes[1].set_ylabel('% Outliers IQR')
    axes[1].set_title('Taux (%) : Tous en dessous du seuil')
    axes[1].legend()

    save_figure(fig, 'phase2_24b_resume_outliers')


# =============================================================================
# SECTION 2.5 : EXTRACTION DES FEATURES STATISTIQUES
# =============================================================================

def section_25_extract_features(
        df_train_filtered: pd.DataFrame,
        df_test_filtered: pd.DataFrame,
        sensors_keep: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Extrait 5 features par capteur sur fenêtre W=30. Visualise leur évolution.

    Retourne
    --------
    df_train_feat : pd.DataFrame
    df_test_feat  : pd.DataFrame
    feature_cols  : List[str]
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.5 : EXTRACTION FEATURES STATISTIQUES (W=30)")
    print("=" * 80)
    print(f"\n  {len(sensors_keep)} capteurs × 5 features = {len(sensors_keep)*5} nouvelles colonnes")
    print(f"  Features : RMS | Crest Factor | Peak-to-Peak | Entropie log₂ | Clearance")

    # Tri obligatoire avant rolling groupby
    df_train_filtered = df_train_filtered.sort_values(['engine_id', 'cycle']).reset_index(drop=True)
    df_test_filtered  = df_test_filtered.sort_values( ['engine_id', 'cycle']).reset_index(drop=True)

    print("\n[TRAIN]")
    df_train_feat = compute_window_features(df_train_filtered, sensors_keep, WINDOW_SIZE)
    print("\n[TEST]")
    df_test_feat  = compute_window_features(df_test_filtered,  sensors_keep, WINDOW_SIZE)

    feature_suffixes = ['_rms', '_crest', '_p2p', '_entropy', '_clearance']
    feature_cols = [f'{s}{ft}' for s in sensors_keep for ft in feature_suffixes]

    # Rapport liste features
    feat_report = pd.DataFrame({
        'Feature':        feature_cols,
        'Type':           [c.rsplit('_', 1)[-1] for c in feature_cols],
        'Capteur source': [c.rsplit('_', 1)[0]  for c in feature_cols],
    })
    csv_path = os.path.join(REPORTS_DIR, 'phase2_25_features_list.csv')
    feat_report.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[OK] Liste features : {csv_path}")

    # Visualisations déléguées
    _plot_feature_evolution(df_train_feat, sensors_keep)
    _plot_features_vs_RUL(df_train_feat, sensors_keep)

    # ── NEW P2-1 : Export feature matrices for Phase 3 consumption ──────────
    train_feat_path = os.path.join(REPORTS_DIR, 'phase2_25_train_features.csv')
    test_feat_path  = os.path.join(REPORTS_DIR, 'phase2_25_test_features.csv')
    df_train_feat.to_csv(train_feat_path, index=False, encoding='utf-8-sig')
    df_test_feat.to_csv(test_feat_path,   index=False, encoding='utf-8-sig')
    print(f"\n[OK] Matrices features exportées pour Phase 3 :")
    print(f"     Train : {train_feat_path}  ({df_train_feat.shape})")
    print(f"     Test  : {test_feat_path}   ({df_test_feat.shape})")
    # ── END P2-1 ─────────────────────────────────────────────────────────────

    print("\n✅ SECTION 2.5 TERMINÉE")
    return df_train_feat, df_test_feat, feature_cols


def _plot_feature_evolution(df_train_feat: pd.DataFrame,
                             sensors_keep: List[str]) -> None:
    """Évolution temporelle des features (colorée par RUL), une image par
    feature (3 moteurs côte à côte) pour rester lisible."""
    pivot = 'sensor_11' if 'sensor_11' in sensors_keep else sensors_keep[0]
    feats = [
        ('_rms',       'RMS'),
        ('_crest',     'Crest Factor'),
        ('_p2p',       'Peak-to-Peak'),
        ('_entropy',   'Entropie (log2)'),
        ('_clearance', 'Clearance'),
    ]

    np.random.seed(42)
    eids = np.random.choice(df_train_feat['engine_id'].unique(), 3, replace=False)

    for ft, lbl in feats:
        col_name = f'{pivot}{ft}'
        if col_name not in df_train_feat.columns:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(-1)
        fig.suptitle(f'{lbl} (W=30) : {sensor_title(pivot)}',
                     fontsize=16, fontweight='bold', color=COLORS['primary'])

        for c, eid in enumerate(eids):
            ax  = axes[c]
            eng = df_train_feat[df_train_feat['engine_id'] == eid].sort_values('cycle')
            x        = eng['cycle'].values
            y        = eng[col_name].values
            rul      = eng['RUL'].values
            rul_norm = (rul - rul.min()) / (rul.max() - rul.min() + 1e-10)

            ax.plot(x, y, color=COLORS['neutral'], alpha=0.3, linewidth=0.8)
            sc = ax.scatter(x, y, c=1 - rul_norm, cmap='RdYlGn_r',
                            s=12, alpha=0.75, vmin=0, vmax=1)

            crit_x = x[rul <= RUL_THRESHOLD]
            if len(crit_x):
                ax.axvspan(crit_x.min(), crit_x.max(), alpha=0.15, color=COLORS['danger'])

            max_c = eng['cycle'].max()
            ax.set_title(f'Moteur {eid} (cycle max = {max_c})')
            ax.set_xlabel('Cycle')
            if c == 0:
                ax.set_ylabel(lbl)

        cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label('Niveau de dégradation')
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels(['Sain', 'Intermédiaire', 'Critique'])

        save_figure(fig, f'phase2_25a_evolution_{ft.strip("_")}', tight=False)


def _plot_features_vs_RUL(df_train_feat: pd.DataFrame,
                            sensors_keep: List[str]) -> None:
    """Scatter features vs RUL (régression + IC 95%), <= 3 features par image."""
    pivot = 'sensor_11' if 'sensor_11' in sensors_keep else sensors_keep[0]
    feats = [
        ('_rms',       'RMS'),
        ('_crest',     'Crest Factor'),
        ('_p2p',       'Peak-to-Peak'),
        ('_entropy',   'Entropie (log2)'),
        ('_clearance', 'Clearance'),
    ]
    df_s = df_train_feat.sample(min(5000, len(df_train_feat)), random_state=42)

    for part, group in enumerate(chunk_list(feats, 3), start=1):
        ncols = len(group)
        fig, axes = plt.subplots(1, ncols, figsize=(6.0 * ncols, 5.2),
                                 constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(-1)
        fig.suptitle(f'Features vs RUL : {sensor_title(pivot)}',
                     fontsize=16, fontweight='bold', color=COLORS['primary'])

        for ax, (ft, lbl) in zip(axes, group):
            col = f'{pivot}{ft}'
            if col not in df_s.columns:
                ax.set_visible(False)
                continue

            mask = df_s['RUL'] <= RUL_THRESHOLD
            ax.scatter(df_s.loc[~mask, 'RUL'], df_s.loc[~mask, col],
                       color=COLORS['info'],   s=8, alpha=0.4, label='Sain')
            ax.scatter(df_s.loc[ mask, 'RUL'], df_s.loc[ mask, col],
                       color=COLORS['danger'], s=10, alpha=0.6,
                       label=f'Critique (RUL <= {RUL_THRESHOLD})')

            valid = df_train_feat[['RUL', col]].dropna()
            sl, ic, r, pv, se = stats.linregress(valid['RUL'], valid[col])
            xl = np.linspace(valid['RUL'].min(), valid['RUL'].max(), 150)
            yl = sl * xl + ic
            ax.plot(xl, yl, color=COLORS['warning'], linewidth=2, linestyle='--',
                    label=f'Tendance (r = {r:.3f})')

            n_v  = len(valid)
            t95  = stats.t.ppf(0.975, df=n_v - 2)
            xb   = valid['RUL'].mean()
            xs   = valid['RUL'].std()
            se_l = se * np.sqrt(1/n_v + (xl - xb)**2 / ((n_v - 1) * xs**2 + 1e-10))
            ax.fill_between(xl, yl - t95*se_l, yl + t95*se_l,
                            alpha=0.15, color=COLORS['warning'])

            ax.axvline(RUL_THRESHOLD, color=COLORS['danger'], linestyle=':',
                       linewidth=1.5, alpha=0.7)
            ax.set_xlabel('RUL (cycles)')
            ax.set_ylabel(lbl)
            ax.set_title(lbl)
            ax.legend()

        save_figure(fig, f'phase2_25b_features_vs_RUL_{part}', tight=False)


# =============================================================================
# SECTION 2.6 : CORRÉLATION PEARSON
# =============================================================================

def section_26_correlation_analysis(
        df_train_filtered: pd.DataFrame,
        sensors_keep: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Corrélation Pearson avec p-values, multicolinéarité et clustering.

    Retourne
    --------
    corr_matrix : pd.DataFrame : Matrice de corrélation inter-capteurs
    corr_rul_df : pd.DataFrame : Corrélations avec RUL + p-values + étoiles
    hcp_df      : pd.DataFrame : Paires multicolinéaires (|r| > 0.80)
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.6 : ANALYSE DE CORRÉLATION (PEARSON)")
    print("=" * 80)

    corr_matrix = df_train_filtered[sensors_keep].corr(method='pearson')

    # --- Paires multicolinéaires (|r| > 0.80)
    high_corr = []
    for i in range(len(sensors_keep)):
        for j in range(i + 1, len(sensors_keep)):
            r = corr_matrix.iloc[i, j]
            if abs(r) > 0.80:
                high_corr.append({'Capteur_1': sensors_keep[i],
                                   'Capteur_2': sensors_keep[j],
                                   'r':         round(r, 4)})
    hcp_df = (pd.DataFrame(high_corr).sort_values('r', key=abs, ascending=False)
              if high_corr else pd.DataFrame())

    if not hcp_df.empty:
        print(f"\n  ⚠ Paires multicolinéaires (|r|>0.80) : {len(hcp_df)}")
        print(hcp_df.to_string(index=False))
        hcp_df.to_csv(os.path.join(REPORTS_DIR, 'phase2_26_paires_multicolineaires.csv'),
                      index=False, encoding='utf-8-sig')
    else:
        print("  Aucune paire avec |r| > 0.80 détectée.")

    # Corrélation avec RUL + p-values + étoiles
    corr_rul = []
    for sensor in sensors_keep:
        valid = df_train_filtered[['RUL', sensor]].dropna()
        r, pv = pearsonr(valid[sensor], valid['RUL'])
        sig   = '***' if pv < 0.001 else '**' if pv < 0.01 else '*' if pv < 0.05 else 'ns'
        corr_rul.append({
            'Variable':   sensor,
            'r':          round(r,  4),
            'p-value':    round(pv, 6),
            'Sig.':       sig,
            '|r|':        round(abs(r), 4),
            'Direction':  'Positive' if r > 0 else 'Négative',
            'Force':      ('Forte'  if abs(r) > 0.5 else
                           'Modérée' if abs(r) > 0.3 else 'Faible'),
        })

    corr_rul_df = pd.DataFrame(corr_rul).sort_values('|r|', ascending=False)

    print(f"\n  TOP 10 capteurs corrélés avec RUL :")
    print(corr_rul_df.head(10)[['Variable', 'r', 'p-value', 'Sig.', 'Force']].to_string(index=False))

    corr_rul_df.to_csv(os.path.join(REPORTS_DIR, 'phase2_26_correlation_RUL.csv'),
                       index=False, encoding='utf-8-sig')

    # Visualisations
    _plot_corr_heatmap_clustered(corr_matrix)
    _plot_corr_rul_barplot(corr_rul_df)
    _plot_top_corr_scatter(df_train_filtered, corr_rul_df)

    print("\n✅ SECTION 2.6 TERMINÉE")
    return corr_matrix, corr_rul_df, hcp_df


def _plot_corr_heatmap_clustered(corr_matrix: pd.DataFrame) -> None:
    """Heatmap avec clustering hiérarchique + dendrogramme."""
    fig = plt.figure(figsize=(14, 12))
    fig.suptitle('Matrice de Corrélation : Clustering Hiérarchique',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    lnk    = linkage(corr_matrix, method='average', metric='euclidean')
    ax_den = fig.add_axes([0.05, 0.72, 0.15, 0.2])
    dend   = dendrogram(lnk, orientation='left', no_labels=True, ax=ax_den)
    ax_den.axis('off')

    reorder_idx  = dend['leaves']
    corr_ordered = corr_matrix.iloc[reorder_idx, reorder_idx]

    ax_hm = fig.add_axes([0.22, 0.1, 0.70, 0.82])
    im    = ax_hm.imshow(corr_ordered, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
    ax_hm.set_xticks(range(len(corr_ordered)))
    ax_hm.set_yticks(range(len(corr_ordered)))
    ax_hm.set_xticklabels(corr_ordered.columns, rotation=90, fontsize=9)
    ax_hm.set_yticklabels(corr_ordered.columns, fontsize=9)

    cbar_ax = fig.add_axes([0.93, 0.1, 0.02, 0.82])
    fig.colorbar(im, cax=cbar_ax).set_label('r Pearson', fontsize=10)

    save_figure(fig, 'phase2_26a_heatmap_clustered', tight=False)


def _plot_corr_rul_barplot(corr_rul_df: pd.DataFrame) -> None:
    """Barplot horizontal des corrélations avec RUL + annotations p-value."""
    df_s     = corr_rul_df.sort_values('r')
    bar_cols = [COLORS['success'] if r > 0 else COLORS['danger'] for r in df_s['r']]

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle('Corrélation Pearson des Capteurs avec RUL\n'
                 '*** p<0.001 | ** p<0.01 | * p<0.05 | ns non-significatif',
                 fontsize=12, fontweight='bold', color=COLORS['primary'])

    bars = ax.barh(df_s['Variable'], df_s['r'], color=bar_cols, alpha=0.8)
    for bar, (_, row) in zip(bars, df_s.iterrows()):
        rv = row['r']
        ax.text(rv + (0.01 if rv >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f" {rv:+.3f} {row['Sig.']}",
                va='center', ha='left' if rv >= 0 else 'right', fontsize=8)

    ax.axvline(0, color='black', linewidth=1, alpha=0.5)
    for thresh, style in [(0.3, '--'), (0.5, ':')]:
        ax.axvline( thresh, color=COLORS['neutral'], linestyle=style, alpha=0.5)
        ax.axvline(-thresh, color=COLORS['neutral'], linestyle=style, alpha=0.5)
    ax.set_xlabel('Corrélation de Pearson r avec RUL')
    ax.set_xlim(-1, 1)

    save_figure(fig, 'phase2_26b_correlation_RUL')


def _plot_top_corr_scatter(df_train_filtered: pd.DataFrame,
                            corr_rul_df: pd.DataFrame) -> None:
    """Scatter du meilleur capteur vs RUL + IC 95% (colorié par classe)."""
    best   = corr_rul_df.iloc[0]
    sensor = best['Variable']
    r_val  = best['r']
    df_s   = df_train_filtered.sample(min(8000, len(df_train_filtered)), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Scatter {sensor} vs RUL : r = {r_val:+.4f} (meilleur capteur)',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    for ax_idx, ax in enumerate(axes):
        mask = df_s['RUL'] <= RUL_THRESHOLD
        if ax_idx == 0:
            sc = ax.scatter(df_s[sensor], df_s['RUL'], c=df_s['RUL'],
                            cmap='RdYlGn', s=6, alpha=0.4,
                            vmin=0, vmax=df_s['RUL'].max())
            plt.colorbar(sc, ax=ax, label='RUL (cycles)')
            ax.set_title('Colorié par valeur de RUL')
        else:
            ax.scatter(df_s.loc[~mask, sensor], df_s.loc[~mask, 'RUL'],
                       color=COLORS['info'],   s=5, alpha=0.3, label=f'Sain (RUL>{RUL_THRESHOLD})')
            ax.scatter(df_s.loc[ mask, sensor], df_s.loc[ mask, 'RUL'],
                       color=COLORS['danger'], s=8, alpha=0.6, label=f'Critique (RUL≤{RUL_THRESHOLD})')
            ax.legend(fontsize=9)
            ax.set_title('Colorié par classe (Sain / Critique)')

        # Régression linéaire + IC 95%
        valid = df_train_filtered[[sensor, 'RUL']].dropna()
        sl, ic, r, _, se = stats.linregress(valid[sensor], valid['RUL'])
        xl   = np.linspace(valid[sensor].min(), valid[sensor].max(), 200)
        yl   = sl * xl + ic
        ax.plot(xl, yl, color=COLORS['warning'], linewidth=2.5, linestyle='--')
        n_v  = len(valid)
        t95  = stats.t.ppf(0.975, df=n_v - 2)
        xb   = valid[sensor].mean()
        xs   = valid[sensor].std()
        se_l = se * np.sqrt(1/n_v + (xl - xb)**2 / ((n_v - 1) * xs**2 + 1e-10))
        ax.fill_between(xl, yl - t95*se_l, yl + t95*se_l,
                        alpha=0.12, color=COLORS['warning'])

        ax.set_xlabel(sensor)
        ax.set_ylabel('RUL (cycles)')

    save_figure(fig, 'phase2_26c_scatter_best_capteur_RUL')


# =============================================================================
# SECTION 2.7 : VISUALISATIONS EXPLORATOIRES AVANCÉES
# =============================================================================

def section_27_exploratory_visualizations(
        df_train_filtered: pd.DataFrame,
        sensors_keep: List[str]
) -> pd.DataFrame:
    """
    Clustering K=6, Kruskal-Wallis, trajectoires, CDF empirique du RUL.

    Retourne
    --------
    df_train_filtered : pd.DataFrame — avec colonne 'regime' ajoutée
    """
    print("\n" + "=" * 80)
    print("  SECTION 2.7 : VISUALISATIONS EXPLORATOIRES AVANCÉES")
    print("=" * 80)

    # 2.7a — KMeans K=6 (6 régimes opératoires FD004)
    df_out = _plot_operating_regimes(df_train_filtered)

    # 2.7b — RUL par régime + Kruskal-Wallis
    _plot_rul_by_regime(df_out)

    # 2.7c — Trajectoires de dégradation (6 moteurs, double axe Y)
    _plot_degradation_trajectories(df_train_filtered, sensors_keep)

    # 2.7d — Distribution RUL : histogramme + CDF empirique
    _plot_rul_distribution(df_train_filtered)

    print("\n✅ SECTION 2.7 TERMINÉE")
    return df_out


def _plot_operating_regimes(df_train_filtered: pd.DataFrame) -> pd.DataFrame:
    """KMeans K=6 sur op_settings — 6 régimes opératoires FD004."""
    scaler_op = StandardScaler()
    op_scaled = scaler_op.fit_transform(df_train_filtered[OP_SETTING_COLS])

    # K=6 : correct pour FD004 (6 combinaisons altitude/Mach/TRA)
    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    df_out = df_train_filtered.copy()
    df_out['regime'] = kmeans.fit_predict(op_scaled) + 1   # Labels 1..6

    palette6 = plt.cm.tab10(np.linspace(0, 0.6, 6))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Clustering des Régimes Opératoires : K=6 (FD004)',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    # Scatter op_setting_1 vs op_setting_2
    for r in range(1, 7):
        mask = df_out['regime'] == r
        axes[0].scatter(df_out.loc[mask, 'op_setting_1'],
                        df_out.loc[mask, 'op_setting_2'],
                        color=palette6[r-1], alpha=0.4, s=5, label=f'R{r}')
    axes[0].set_xlabel('op_setting_1 (altitude normalisée)')
    axes[0].set_ylabel('op_setting_2 (Mach normalisé)')
    axes[0].set_title('Scatter altitude vs Mach')
    axes[0].legend(markerscale=3, fontsize=9)

    # Distribution des régimes
    counts = df_out['regime'].value_counts().sort_index()
    axes[1].bar(counts.index, counts.values, color=palette6, alpha=0.8, edgecolor='white')
    axes[1].set_xlabel('Régime opératoire')
    axes[1].set_ylabel("Nombre d'observations")
    axes[1].set_title('Distribution des observations par régime')
    axes[1].set_xticks(range(1, 7))
    axes[1].set_xticklabels([f'R{r}' for r in range(1, 7)])

    save_figure(fig, 'phase2_27a_regimes_operatoires')

    csv_path = os.path.join(REPORTS_DIR, 'phase2_27_regimes.csv')
    df_out.groupby('regime')[OP_SETTING_COLS + ['RUL']].mean().to_csv(csv_path,
                                                                        encoding='utf-8-sig')
    print(f"  [OK] Régimes sauvegardés : {csv_path}")
    return df_out


def _plot_rul_by_regime(df: pd.DataFrame) -> None:
    """Boxplot + violin du RUL par régime + test Kruskal-Wallis."""
    groups  = [df[df['regime'] == r]['RUL'].values for r in range(1, 7)]
    labels  = [f'R{r}\n(n={len(g):,})' for r, g in enumerate(groups, 1)]
    palette6 = plt.cm.tab10(np.linspace(0, 0.6, 6))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Distribution du RUL par Régime Opératoire',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    # Boxplots avec encoches (IC 95% médiane)
    bp = axes[0].boxplot(groups, patch_artist=True, labels=labels, notch=True,
                          medianprops=dict(color='black', linewidth=2))
    for patch, col in zip(bp['boxes'], palette6):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    axes[0].set_ylabel('RUL (cycles)')
    axes[0].set_title('Boxplots avec encoches (IC 95% médiane)')

    # Violin plots
    df_plot = df[['regime', 'RUL']].copy()
    df_plot['Régime'] = 'R' + df_plot['regime'].astype(str)
    pal_dict = {f'R{r}': palette6[r-1] for r in range(1, 7)}
    sns.violinplot(data=df_plot, x='Régime', y='RUL', palette=pal_dict,
                   ax=axes[1], inner='box', alpha=0.7)
    axes[1].set_ylabel('RUL (cycles)')
    axes[1].set_title('Violin plots : Distribution complète')

    # Test Kruskal-Wallis (non-paramétrique, H0: distributions identiques)
    stat_kw, p_kw = stats.kruskal(*groups)
    interp = ('Différence significative entre régimes (p<0.05)'
              if p_kw < 0.05 else 'Pas de différence significative (p≥0.05)')
    fig.text(0.5, -0.03,
             f'Kruskal-Wallis : H = {stat_kw:.2f}, p = {p_kw:.4f} → {interp}',
             ha='center', fontsize=10, style='italic',
             bbox=dict(boxstyle='round', facecolor='#fffde7', alpha=0.9))

    save_figure(fig, 'phase2_27b_RUL_par_regime')
    print(f"  [Kruskal-Wallis] H={stat_kw:.2f} | p={p_kw:.4f} → {interp}")


def _plot_degradation_trajectories(df_train_filtered: pd.DataFrame,
                                    sensors_keep: List[str]) -> None:
    """Trajectoire capteur + RUL (double axe Y), 3 moteurs par image."""
    pivot = 'sensor_11' if 'sensor_11' in sensors_keep else sensors_keep[0]
    np.random.seed(42)
    eids = list(np.random.choice(df_train_filtered['engine_id'].unique(), 6, replace=False))

    for part, group in enumerate(chunk_list(eids, 3), start=1):
        ncols = len(group)
        fig, axes = plt.subplots(1, ncols, figsize=(6.0 * ncols, 5.2),
                                 constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(-1)
        fig.suptitle(f'Trajectoires de dégradation : {sensor_title(pivot)} et RUL',
                     fontsize=16, fontweight='bold', color=COLORS['primary'])

        for idx, eid in enumerate(group):
            ax  = axes[idx]
            eng = df_train_filtered[df_train_filtered['engine_id'] == eid].sort_values('cycle')
            ax2 = ax.twinx()

            ax.plot(eng['cycle'], eng[pivot], color=COLORS['info'], linewidth=1.8, alpha=0.85)
            ax2.plot(eng['cycle'], eng['RUL'], color=COLORS['danger'], linewidth=1.8,
                     linestyle='--')

            crit = eng[eng['RUL'] <= RUL_THRESHOLD]
            if len(crit):
                ax.axvspan(crit['cycle'].min(), crit['cycle'].max(),
                           alpha=0.12, color=COLORS['danger'])

            ax.set_xlabel('Cycle')
            ax.set_ylabel(f'{pivot} (valeur)', color=COLORS['info'])
            ax2.set_ylabel('RUL (cycles)', color=COLORS['danger'])
            ax.set_title(f'Moteur {eid}')

            l1, = ax.plot([], [], color=COLORS['info'],   linewidth=2, label=pivot)
            l2, = ax.plot([], [], color=COLORS['danger'], linewidth=2, linestyle='--', label='RUL')
            ax.legend(handles=[l1, l2], loc='upper right')

        save_figure(fig, f'phase2_27c_trajectoires_{part}', tight=False)


def _plot_rul_distribution(df_train_filtered: pd.DataFrame) -> None:
    """Histogramme+KDE et CDF empirique du RUL — avec annotation % critique."""
    rul = df_train_filtered['RUL'].dropna()
    n_s = (rul  > RUL_THRESHOLD).sum()
    n_c = (rul <= RUL_THRESHOLD).sum()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Distribution du RUL (Variable Cible) : Train Set FD004',
                 fontsize=13, fontweight='bold', color=COLORS['primary'])

    # --- Histogramme + KDE ---
    ax = axes[0]
    n_bins = max(30, int(1 + 3.3 * np.log10(len(rul))))   # Règle de Sturges
    ax.hist(rul, bins=n_bins, density=True, alpha=0.55,
            color=COLORS['primary'], edgecolor='white', linewidth=0.3,
            label='Histogramme (densité)')
    kde   = stats.gaussian_kde(rul, bw_method='scott')
    x_kde = np.linspace(rul.min(), rul.max(), 400)
    ax.plot(x_kde, kde(x_kde), color=COLORS['secondary'], linewidth=2.5, label='KDE (Scott)')
    ax.axvline(rul.mean(),   color=COLORS['danger'],  linestyle='--', linewidth=1.8,
               label=f'μ = {rul.mean():.1f} cycles')
    ax.axvline(rul.median(), color=COLORS['success'], linestyle=':',  linewidth=1.8,
               label=f'Médiane = {rul.median():.1f} cycles')
    ax.axvline(RUL_THRESHOLD, color=COLORS['warning'], linestyle='-.', linewidth=1.5,
               label=f'Seuil critique = {RUL_THRESHOLD}')
    ax.set_xlabel('RUL (cycles restants)')
    ax.set_ylabel('Densité de probabilité')
    ax.set_title('Histogramme + KDE')
    ax.legend(fontsize=9, framealpha=0.9)

    # Annotation déséquilibre
    ax.text(0.98, 0.97, f"Sain : {n_s:,} ({n_s/len(rul)*100:.1f}%)\n"
                        f"Critique : {n_c:,} ({n_c/len(rul)*100:.1f}%)\n"
                        f"Ratio : {n_s/n_c:.1f}:1",
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#fff9c4', alpha=0.9))

    # --- CDF empirique avec annotation %   ---
    ax = axes[1]
    x_sorted = np.sort(rul)
    cdf_vals = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    ax.plot(x_sorted, cdf_vals, color=COLORS['primary'], linewidth=2.5, label='CDF empirique')
    ax.axvline(RUL_THRESHOLD, color=COLORS['danger'], linestyle='--', linewidth=2,
               label=f'Seuil RUL = {RUL_THRESHOLD}')

    # Annotation du % d'observations critiques au seuil
    cdf_at_threshold = float(np.mean(rul <= RUL_THRESHOLD))
    ax.axhline(cdf_at_threshold, color=COLORS['danger'], linestyle=':', linewidth=1.5)
    ax.scatter([RUL_THRESHOLD], [cdf_at_threshold], color=COLORS['danger'], s=80, zorder=5)
    ax.text(RUL_THRESHOLD + 5, cdf_at_threshold - 0.04,
            f'{cdf_at_threshold:.1%} critique', color=COLORS['danger'],
            fontsize=10, fontweight='bold')

    ax.set_xlabel('RUL (cycles)')
    ax.set_ylabel('F(x) — Probabilité cumulée')
    ax.set_title('CDF Empirique du RUL')
    ax.legend(fontsize=9)

    save_figure(fig, 'phase2_27d_distribution_RUL')

    print(f"  Sain (RUL>{RUL_THRESHOLD})     : {n_s:,} ({n_s/len(rul)*100:.1f}%)")
    print(f"  Critique (RUL≤{RUL_THRESHOLD}) : {n_c:,} ({n_c/len(rul)*100:.1f}%)")
    print(f"  Ratio Sain/Critique : {n_s/n_c:.2f}:1 → déséquilibre modéré")
    print(f"  Stratégies Phase 4 : stratification split + métrique Saxena + SMOTE si requis")


# =============================================================================
# MAIN : ORCHESTRATION + RÉSUMÉ + ROADMAP
# =============================================================================

def main() -> Dict:
    """
    Exécution complète de la Phase 2 : Prétraitement et Analyse Statistique.

    Retourne
    --------
    dict — Artefacts pour Phase 3 et Phase 4 :
        df_train, df_test, rul_values      (bruts + RUL réels)
        df_train_filtered, df_test_filtered (après filtrage capteurs)
        df_train_feat, df_test_feat         (avec features W=30)
        df_train_final                      (avec colonne regime)
        sensors_keep, sensors_drop, feature_cols
        stats_df, corr_matrix, corr_rul_df, hcp_df, outlier_df
    """
    print("\n" + "█" * 80)
    print("  SAMP — PHASE 2 : PREPROCESSING & FEATURE ENGINEERING ")
    print("█" * 80)
    print(f"\n  Date     : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dataset  : NASA C-MAPSS FD004")
    print(f"  Fenêtre  : W = {WINDOW_SIZE} cycles")
    print(f"  Seuil RUL: ≤ {RUL_THRESHOLD} cycles (état critique)")

    setup_output_dirs()

    # Validation fichiers avant exécution
    for path, name in [(TRAIN_PATH, 'train_FD004.txt'),
                        (TEST_PATH,  'test_FD004.txt'),
                        (RUL_PATH,   'RUL_FD004.txt')]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"\n[ERREUR] Fichier non trouvé : {path}\n"
                f"Placez '{name}' dans le répertoire : {DATA_DIR}/"
            )

    # --- Exécution séquentielle ---
    df_train, df_test, rul_values            = section_21_load_data()
    stats_df                                  = section_22_descriptive_stats(df_train)
    df_tr_f, df_te_f, s_keep, s_drop         = section_23_filter_constant_sensors(df_train, df_test)
    outlier_df                                = section_24_detect_outliers(df_tr_f, s_keep)
    df_tr_feat, df_te_feat, feat_cols        = section_25_extract_features(df_tr_f, df_te_f, s_keep)
    corr_mat, corr_rul, hcp_df               = section_26_correlation_analysis(df_tr_f, s_keep)
    df_tr_final                               = section_27_exploratory_visualizations(df_tr_f, s_keep)

    # --- Résumé final  ---
    n_figs = len([f for f in os.listdir(OUTPUT_DIR)  if f.startswith('phase2')])
    n_rpts = len([f for f in os.listdir(REPORTS_DIR) if f.startswith('phase2')])

    print(f"""
{'█' * 80}
  📊 RÉSUMÉ FINAL : PHASE 2 COMPLÉTÉE
{'█' * 80}

┌────────────────────────────────────────────────────────────────────────────┐
│ ✅ 2.1 DONNÉES          Train: {len(df_train):,} obs. | {df_train['engine_id'].nunique()} moteurs  Test: {len(df_test):,} obs. | {df_test['engine_id'].nunique()} moteurs │
│ ✅ 2.2 STATISTIQUES     {len(stats_df)} variables analysées | 17 indicateurs | RUL inclus      │
│ ✅ 2.3 FILTRAGE         {len(s_drop)} capteurs supprimés → {len(s_keep)} capteurs conservés              │
│ ✅ 2.4 OUTLIERS         IQR: {outlier_df['Outliers_IQR (n)'].sum():,} | Z: {outlier_df['Outliers_Z (n)'].sum():,} | CONSERVÉS (simulation NASA)   │
│ ✅ 2.5 FEATURES         {len(s_keep)} × 5 = {len(feat_cols)} features (W={WINDOW_SIZE} | entropie log₂)             │
│ ✅ 2.6 CORRÉLATION      r_max = {corr_rul.iloc[0]['|r|']:.4f} ({corr_rul.iloc[0]['Variable']}) | {len(hcp_df) if not hcp_df.empty else 0} paires multicolinéaires │
│ ✅ 2.7 VISUALISATIONS   K=6 KMeans | Kruskal-Wallis | 6 trajectoires | CDF │
│ 📁 OUTPUTS             {n_figs} figures PNG | {n_rpts} rapports CSV                       │
└────────────────────────────────────────────────────────────────────────────┘
""")

    # TOP 5 capteurs avec p-values et étoiles
    print("  TOP 5 capteurs corrélés avec RUL :")
    for _, row in corr_rul.head(5).iterrows():
        sig = row['Sig.']
        print(f"    {row['Variable']:12s} | r = {row['r']:+.4f} "
              f"| p = {row['p-value']:.2e} {sig:3s} | {row['Force']}")

    print(f"""
  Décisions analytiques clés :
    • Capteurs constants supprimés  : {len(s_drop)}/{len(SENSOR_COLS)} (σ² < 1e-6 ou unique_count=1)
    • Outliers                      : CONSERVÉS (données simulation, robustesse modèles)
    • Fenêtre glissante             : W = {WINDOW_SIZE} cycles (aligné sur seuil critique RUL)
    • Entropie                      : log₂ (bits) — standard Shannon, compatible littérature FD004
    • Multicolinéarité              : {len(hcp_df) if not hcp_df.empty else 'Aucune'} paire(s) |r| > 0.80 (à considérer en Phase 4)
""")

    # Roadmap phases suivantes
    print(f"""{'█' * 80}
  🔜 ROADMAP : PHASES SUIVANTES
{'─' * 80}
    COMMANDES :
     1. python phase3_density_estimation.py
     2. python phase4_modeling_comparison.py
{'█' * 80}
""")

    # ── Export handoff JSON for Phase 3 and Phase 4 ──────────────
    import json
    handoff = {
        'sensors_kept':            s_keep,
        'sensors_dropped_constant': s_drop,
        'collinear_pairs_file':    os.path.join(REPORTS_DIR, 'phase2_26_paires_multicolineaires.csv'),
        'regimes_file':            os.path.join(REPORTS_DIR, 'phase2_27_regimes.csv'),
        'train_features_file':     os.path.join(REPORTS_DIR, 'phase2_25_train_features.csv'),
        'test_features_file':      os.path.join(REPORTS_DIR, 'phase2_25_test_features.csv'),
        'window_size':             int(WINDOW_SIZE),
        'rul_threshold':           int(RUL_THRESHOLD),
        'variance_threshold':      float(VARIANCE_THRESHOLD),
        'n_regimes':               6,
        'n_train':                 int(len(df_train)),
        'n_test':                  int(len(df_test)),
        'n_engines_train':         int(df_train['engine_id'].nunique()),
        'n_engines_test':          int(df_test['engine_id'].nunique()),
        'feature_cols':            feat_cols,
        'n_features':              int(len(feat_cols)),
    }
    handoff_path = os.path.join(REPORTS_DIR, 'phase2_handoff.json')
    with open(handoff_path, 'w', encoding='utf-8') as f:
        json.dump(handoff, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Handoff Phase 2 exporté : {handoff_path}")
    print(f"     {len(s_keep)} capteurs conservés | {len(feat_cols)} features | W={WINDOW_SIZE} | RUL_seuil={RUL_THRESHOLD}")
    # ── END ─────────────────────────────────────────────────────────────

    # --- Artefacts pour Phase 3 et Phase 4
    return {
        'df_train':          df_train,
        'df_test':           df_test,
        'rul_values':        rul_values,        # inclus pour Phase 3
        'df_train_filtered': df_tr_f,
        'df_test_filtered':  df_te_f,
        'df_train_feat':     df_tr_feat,
        'df_test_feat':      df_te_feat,
        'df_train_final':    df_tr_final,       # avec colonne 'regime'
        'sensors_keep':      s_keep,
        'sensors_drop':      s_drop,
        'feature_cols':      feat_cols,
        'stats_df':          stats_df,
        'corr_matrix':       corr_mat,
        'corr_rul_df':       corr_rul,          # avec p-values + étoiles
        'hcp_df':            hcp_df,            # paires multicolinéaires
        'outlier_df':        outlier_df,        # avec bornes IQR
    }


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == '__main__':
    artifacts = main()


# =============================================================================
# FIN DE phase2_preprocessing_features.py
# =============================================================================