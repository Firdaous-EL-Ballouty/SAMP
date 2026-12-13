"""
=============================================================================
SAMP : Système d'Aide à la Maintenance Prédictivee
phase3_density_estimation.py : Estimation de la Fonction de Densité de Probabilité
=============================================================================
Dataset : NASA C-MAPSS FD004 (249 moteurs train, 248 test, 26 colonnes,
          6 régimes opératoires, 2 modes de défaillance)
Auteur  : SAMP Project - ASSELGUI Omar, BALLOUTI Zakaria, EL BALLOUTY Firdaous, GHAILAN Wijdane, ZAIRI Nada.

Structure :
    3.1 : Estimation par Histogramme (règles Sturges, Scott, Freedman-Diaconis)
    3.2 : Estimation Paramétrique MLE (6 lois + tests KS / AD / Chi²)
    3.3 : Estimation Semi-Paramétrique GMM (K=1..6, sélection BIC)
    3.4 : Estimation Non-Paramétrique KDE (4 noyaux × 3-4 bandwidths)
    3.5 : Comparaison systématique des 4 méthodes + recommandations
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================

import ast
import sys
import os
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    norm, lognorm, weibull_min, gamma as gamma_dist, expon, beta as beta_dist,
    kstest, chi2 as chi2_dist,
)

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# KDEpy : optionnel (ISJ bandwidth)
try:
    from KDEpy import FFTKDE
    ISJ_AVAILABLE: bool = True
    print('[INFO 3.4] KDEpy détecté : ISJ activé.')
except ImportError:
    ISJ_AVAILABLE: bool = False
    print('[WARN 3.4] KDEpy non installé : ISJ marqué success=False dans le CSV.')

# Projet SAMP : utils.py doit être dans le même répertoire
sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    COLUMN_NAMES, SENSOR_COLS, VARIANCE_THRESHOLD, WINDOW_SIZE, RUL_THRESHOLD,
    load_dataset, compute_RUL,
    filter_constant_sensors,
    compute_window_features,
    setup_plot_style, get_color_palette,
    sensor_title, chunk_list,
)


# =============================================================================
# CONTRÔLE DES SECTIONS
# =============================================================================

RUN_SECTIONS: Dict[str, bool] = {
    '3.1_histogramme': True,
    '3.2_mle':         True,
    '3.3_gmm':         True,
    '3.4_kde':         True,
    '3.5_comparaison': True,
}


# =============================================================================
# CHEMINS
# =============================================================================

DATA_DIR    = Path('data/')
OUTPUT_DIR  = Path('outputs/')
FIGURES_DIR = OUTPUT_DIR / 'figures/'
REPORTS_DIR = OUTPUT_DIR / 'reports/'


# =============================================================================
# CONSTANTES GLOBALES
# =============================================================================

K_MEANS_REGIMES: int = 6        # Régimes opératoires (cohérence Phase 2)
DPI:             int = 200       # Résolution minimale des figures

setup_plot_style()
_COLORS = get_color_palette()

PALETTE: Dict[str, str] = {
    'histogram': _COLORS.get('primary',   '#1a3a5c'),
    'mle':       _COLORS.get('secondary', '#e67e22'),
    'gmm':       _COLORS.get('success',   '#27ae60'),
    'kde':       _COLORS.get('info',      '#2980b9'),
    'danger':    _COLORS.get('danger',    '#c0392b'),
    'warning':   _COLORS.get('warning',   '#f39c12'),
    'neutral':   _COLORS.get('neutral',   '#bdc3c7'),
}

# Couleurs fixes par loi MLE (cohérence inter-graphiques)
_LAW_COLORS: Dict[str, str] = {
    'norm':        '#1a3a5c',   # bleu marine
    'lognorm':     '#e67e22',   # orange
    'weibull_min': '#27ae60',   # vert
    'gamma':       '#c0392b',   # rouge
    'expon':       '#8e44ad',   # violet
    'beta':        '#2980b9',   # bleu clair
}

PIVOT_SENSORS: List[str] = ['sensor_2', 'sensor_11', 'sensor_14', 'RUL']


# =============================================================================
# CONSTANTES 3.2 : MLE
# =============================================================================

DISTRIBUTIONS:      List[str]       = ['norm', 'lognorm', 'weibull_min', 'gamma', 'expon', 'beta']
DIST_N_PARAMS:      Dict[str, int]  = {
    'norm':        2,
    'lognorm':     2,
    'weibull_min': 2,
    'gamma':       2,
    'expon':       1,
    'beta':        2,
}
MLE_AD_CRITICAL_5PCT: float = 2.492   # Valeur critique AD α=5% (table Anderson-Darling)
MLE_MIN_N:            int   = 10
MAX_SAMPLE_MLE:       int   = 10_000  # Sous-échantillon pour tests MLE sur grands datasets


# =============================================================================
# CONSTANTES 3.3 : GMM
# =============================================================================

K_RANGE_GLOBAL:  range = range(1, 7)   # K = 1 à 6 ; cohérence avec les 6 régimes FD004
MAX_FIT_SAMPLE:  int   = 5_000
N_INIT_GMM:      int   = 5
INIT_PARAMS_GMM: str   = 'k-means++'
RANDOM_STATE_GMM: int  = 42


# =============================================================================
# CONSTANTES 3.4 : KDE
# =============================================================================

USE_CV:          bool      = False
# 'triangular' supprime : non supporte par sklearn.KernelDensity.
# Noyaux valides sklearn : {'gaussian', 'epanechnikov', 'exponential', 'cosine', 'linear', 'tophat'}
# 'cosine' remplace 'triangular' — profil similaire mais bornee et supporte.
KDE_KERNELS:     List[str] = ['gaussian', 'epanechnikov', 'cosine', 'tophat']
KDE_GRID_POINTS: int       = 512   # Résolution augmentée


# =============================================================================
# UTILITAIRES INTERNES
# =============================================================================

def _setup_dirs() -> None:
    """Crée les répertoires de sortie si nécessaire."""
    for d in [FIGURES_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _savefig(fig: plt.Figure, name: str) -> None:
    """Sauvegarde la figure et la ferme immédiatement."""
    path = FIGURES_DIR / f'{name}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  → Figure : {path}')


def _sample(data: np.ndarray, n: int) -> np.ndarray:
    """Sous-échantillon aléatoire reproductible de taille ≤ n."""
    if len(data) <= n:
        return data
    return np.random.default_rng(42).choice(data, size=n, replace=False)


def _fit_kmeans_regimes(df: pd.DataFrame) -> np.ndarray:
    """
    KMeans K=6 sur les op_settings : identification des régimes.

    Retourne
    --------
    np.ndarray : labels régime (0..5) pour chaque ligne
    """
    op_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
    scaler = StandardScaler()
    X_op = scaler.fit_transform(df[op_cols].values)
    km = KMeans(n_clusters=K_MEANS_REGIMES, random_state=42, n_init=10)
    return km.fit_predict(X_op)


# =============================================================================
# 3.1 : ESTIMATION PAR HISTOGRAMME
# =============================================================================

def _sturges_bins(n: int) -> int:
    """Règle de Sturges : k = ⌈1 + log₂(n)⌉."""
    return max(1, int(np.ceil(1 + np.log2(n))))


def _scott_bins(data: np.ndarray) -> int:
    """Règle de Scott : h = 3.49σ n^(-1/3) → k = ⌈(max-min)/h⌉."""
    n = len(data)
    if n < 2:
        return 1
    h = 3.49 * np.std(data, ddof=1) * n ** (-1 / 3)
    if h <= 0:
        return _sturges_bins(n)
    return max(1, int(np.ceil((data.max() - data.min()) / h)))


def _fd_bins(data: np.ndarray) -> int:
    """Règle de Freedman-Diaconis : h = 2 × IQR × n^(-1/3)."""
    n = len(data)
    if n < 2:
        return 1
    iqr = np.percentile(data, 75) - np.percentile(data, 25)
    if iqr <= 0:
        return _sturges_bins(n)
    h = 2.0 * iqr * n ** (-1 / 3)
    return max(1, int(np.ceil((data.max() - data.min()) / h)))


def _optimal_bins(data: np.ndarray) -> Tuple[int, str]:
    """
    Retourne (k_optimal, rule_name) : médiane des 3 règles.
    rule_name : 'sturges' | 'scott' | 'fd'
    """
    n  = len(data)
    ks = _sturges_bins(n)
    kc = _scott_bins(data)
    kf = _fd_bins(data)
    candidates = sorted([(ks, 'sturges'), (kc, 'scott'), (kf, 'fd')], key=lambda x: x[0])
    k_opt, rule = candidates[1]   # médiane
    return k_opt, rule


def _count_histogram_peaks(counts: np.ndarray) -> int:
    """Détecte le nombre de modes locaux (pics) dans un histogramme."""
    n_peaks = 0
    for i in range(1, len(counts) - 1):
        if counts[i] > counts[i - 1] and counts[i] > counts[i + 1]:
            n_peaks += 1
    return max(1, n_peaks)


def _plot_histogram_panel(
    data: np.ndarray,
    variable: str,
    bins_dict: Dict[str, Any],
    save_path: Path,
) -> None:
    """
    Panneau 3 sous-graphiques (une règle par colonne).
    Annote ★ optimal sur la règle sélectionnée.
    """
    rule_opt = bins_dict.get('rule', 'fd')
    configs = [
        ('sturges', 'Sturges',            PALETTE['histogram']),
        ('scott',   'Scott',              PALETTE['mle']),
        ('fd',      'Freedman-Diaconis',  PALETTE['gmm']),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, label, color) in zip(axes, configs):
        k = bins_dict[key]
        ax.hist(data, bins=k, color=color, alpha=0.75, edgecolor='white', density=True)
        is_opt = (key == rule_opt)
        title = f'{label} : k={k}{"  ★ optimal" if is_opt else ""}'
        ax.set_title(title, fontsize=9,
                     fontweight='bold' if is_opt else 'normal',
                     color=PALETTE['danger'] if is_opt else 'black')
        ax.set_xlabel(variable, fontsize=8)
        ax.set_ylabel('Densité', fontsize=8)

    fig.suptitle(
        f'3.1 | {variable} : Comparaison 3 règles de binning',
        fontsize=11, fontweight='bold'
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def section_31_histogrammes(
    df_train_filtered: pd.DataFrame,
    df_train_feat: pd.DataFrame,
    sensors_keep: List[str],
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    3.1 : Estimation par histogramme (Sturges, Scott, Freedman-Diaconis).

    Paramètres
    ----------
    df_train_filtered : DataFrame brut filtré (capteurs constants retirés)
    df_train_feat     : DataFrame avec features W=30
    sensors_keep      : liste des capteurs informatifs

    Retourne
    --------
    bins_map        : Dict  variable → {sturges, scott, fd, optimal, rule}
    report_bins     : DataFrame  règles × variables
    report_sensors  : DataFrame  statistiques descriptives
    report_rul      : DataFrame  distribution du RUL (enrichi)
    """
    print('\n' + '=' * 70)
    print('  3.1 : ESTIMATION PAR HISTOGRAMME')
    print('=' * 70)

    variables = sensors_keep + ['RUL']
    bins_map:     Dict[str, Dict] = {}
    rows_bins:    List[Dict]      = []
    rows_sensors: List[Dict]      = []

    for var in variables:
        # Source de données : df_train_filtered en priorité
        if var in df_train_filtered.columns:
            data = df_train_filtered[var].dropna().values
        elif var in df_train_feat.columns:
            data = df_train_feat[var].dropna().values
        else:
            print(f'  [WARN 3.1] Variable {var} absente ; ignorée.')
            continue

        if len(data) < MLE_MIN_N:
            print(f'  [WARN 3.1] {var} : n={len(data)} < {MLE_MIN_N} ; ignorée.')
            continue

        n = len(data)
        k_sturges = _sturges_bins(n)
        k_scott   = _scott_bins(data)
        k_fd      = _fd_bins(data)
        k_opt, rule = _optimal_bins(data)

        bins_map[var] = {
            'sturges': k_sturges,
            'scott':   k_scott,
            'fd':      k_fd,
            'optimal': k_opt,   # clé canonique pour les sections aval
            'k_opt':   k_opt,   # alias de compatibilité
            'rule':    rule,
        }

        counts, edges = np.histogram(data, bins=k_opt, density=True)
        n_peaks = _count_histogram_peaks(counts)

        rows_bins.append({
            'Variable':  var,
            'N':         n,
            'k_Sturges': k_sturges,
            'k_Scott':   k_scott,
            'k_FD':      k_fd,
            'k_Optimal': k_opt,
            'Rule_Opt':  rule,
            'N_peaks':   n_peaks,
        })

        rows_sensors.append({
            'Variable': var,
            'N':        n,
            'Mean':     float(np.mean(data)),
            'Std':      float(np.std(data, ddof=1)),
            'Min':      float(np.min(data)),
            'Max':      float(np.max(data)),
            'Skew':     float(stats.skew(data)),
            'Kurt':     float(stats.kurtosis(data)),
            'N_peaks':  n_peaks,
        })

        print(f'  {var:<14} n={n:>7,}  '
              f'Sturges={k_sturges:>3}  Scott={k_scott:>3}  FD={k_fd:>3}  '
              f'→ Optimal={k_opt} ({rule})  N_peaks={n_peaks}')

        save_path = FIGURES_DIR / f'phase3_31_{var}_binning.png'
        _plot_histogram_panel(data, var, bins_map[var], save_path)

    # ── DataFrames ──
    report_bins    = pd.DataFrame(rows_bins)
    report_sensors = pd.DataFrame(rows_sensors)

    # ── Figure synthèse : grouped bar chart ──
    if not report_bins.empty:
        fig, ax = plt.subplots(figsize=(max(12, len(variables) * 0.85), 5))
        x = np.arange(len(report_bins))
        w = 0.25
        ax.bar(x - w, report_bins['k_Sturges'], width=w,
               label='Sturges', color=PALETTE['histogram'], alpha=0.85)
        ax.bar(x,     report_bins['k_Scott'],   width=w,
               label='Scott',   color=PALETTE['mle'],       alpha=0.85)
        ax.bar(x + w, report_bins['k_FD'],      width=w,
               label='Freedman-Diaconis', color=PALETTE['gmm'], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(report_bins['Variable'].tolist(), rotation=45, ha='right', fontsize=8)
        ax.set_title('3.1 | Comparaison des 3 règles de binning par variable',
                     fontweight='bold')
        ax.set_ylabel('Nombre de bins k')
        ax.legend()
        fig.tight_layout()
        _savefig(fig, 'phase3_31_bins_comparison')

    # ── Figure RUL avec seuil critique ──
    rul_data = (df_train_filtered['RUL'].dropna().values
                if 'RUL' in df_train_filtered.columns
                else df_train_feat['RUL'].dropna().values)

    k_rul = bins_map.get('RUL', {}).get('optimal', 40)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(rul_data, bins=k_rul, color=PALETTE['histogram'],
            alpha=0.75, edgecolor='white', density=True)
    ax.axvline(RUL_THRESHOLD, color=PALETTE['danger'], linestyle='--', lw=2,
               label=f'Seuil critique RUL≤{RUL_THRESHOLD}')
    ax.set_title('3.1 | RUL : Distribution globale (règle optimale)',
                 fontweight='bold')
    ax.set_xlabel('RUL (cycles)')
    ax.set_ylabel('Densité')
    ax.legend()
    fig.tight_layout()
    _savefig(fig, 'phase3_31_RUL_distribution')

    # ── Rapport RUL enrichi  ──
    report_rul = pd.DataFrame({
        'Metric': ['N', 'Mean', 'Median', 'Std', 'Min', 'Max',
                   'Q1', 'Q3', 'Skew', 'Kurt',
                   f'Pct_critique (RUL<={RUL_THRESHOLD})'],
        'Value': [
            len(rul_data),
            float(np.mean(rul_data)),
            float(np.median(rul_data)),
            float(np.std(rul_data, ddof=1)),
            float(np.min(rul_data)),
            float(np.max(rul_data)),
            float(np.percentile(rul_data, 25)),
            float(np.percentile(rul_data, 75)),
            float(stats.skew(rul_data)),
            float(stats.kurtosis(rul_data)),
            float(100 * (rul_data <= RUL_THRESHOLD).mean()),
        ],
    })

    # ── Exports CSV ──
    report_bins.to_csv(   REPORTS_DIR / 'phase3_31_bins_rules.csv',    index=False)
    report_sensors.to_csv(REPORTS_DIR / 'phase3_31_sensors_stats.csv', index=False)
    report_rul.to_csv(    REPORTS_DIR / 'phase3_31_rul_distribution.csv', index=False)
    print(f'  [3.1] {len(variables)} variables | k_opt moyen = '
          f'{report_bins["k_Optimal"].mean():.1f} | rapports → {REPORTS_DIR}')

    return bins_map, report_bins, report_sensors, report_rul


# =============================================================================
# 3.2 — ESTIMATION PARAMÉTRIQUE MLE
# =============================================================================

@dataclass
class FittedDistribution:
    """Résultat d'un ajustement MLE pour une loi sur une variable."""
    variable:    str
    dist_name:   str
    params:      tuple
    log_lik:     float
    aic:         float
    bic:         float
    ks_stat:     float
    ks_pvalue:   float
    ad_stat:     float
    ad_rejected: bool
    chi2_stat:   float
    chi2_pvalue: float


def _anderson_darling_statistic(
    data: np.ndarray,
    cdf_func,            # callable : x → F(x)
) -> float:
    """
    A² = −n − Σᵢ [(2i−1)/n] × [ln F(xᵢ) + ln(1 − F(xₙ₊₁₋ᵢ))]
    Retourne np.nan en cas d'erreur.
    """
    n = len(data)
    try:
        data_sorted = np.sort(data)
        cdf_vals    = np.clip(cdf_func(data_sorted), 1e-15, 1 - 1e-15)
        i_vec       = np.arange(1, n + 1)
        s = np.sum((2 * i_vec - 1) / n * (
            np.log(cdf_vals) + np.log(1 - cdf_vals[::-1])
        ))
        return float(-n - s)
    except Exception:
        return np.nan


def _chi_square_gof(
    data: np.ndarray,
    cdf_func,            # callable : x → F(x)
    n_params: int,
    n_bins: int = 20,
) -> Tuple[float, float]:
    """
    Test χ² d'adéquation (bins équiprobables, règle de Cochran E_i ≥ 5).
    Retourne (statistic, p_value) ou (nan, nan) si indisponible.
    """
    n = len(data)
    percentiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(data, percentiles))
    if len(edges) < 3:
        return np.nan, np.nan

    observed, _ = np.histogram(data, bins=edges)
    n_total = observed.sum()
    expected = np.array([
        n_total * (cdf_func(edges[i + 1]) - cdf_func(edges[i]))
        for i in range(len(edges) - 1)
    ])

    # Fusion des bins avec E_i < 5 (règle de Cochran)
    obs_merged, exp_merged = [], []
    acc_obs, acc_exp = 0.0, 0.0
    for o, e in zip(observed, expected):
        acc_obs += o
        acc_exp += e
        if acc_exp >= 5:
            obs_merged.append(acc_obs)
            exp_merged.append(acc_exp)
            acc_obs, acc_exp = 0.0, 0.0
    if acc_exp > 0:
        if obs_merged:
            obs_merged[-1] += acc_obs
            exp_merged[-1] += acc_exp
        else:
            return np.nan, np.nan

    obs_arr = np.array(obs_merged)
    exp_arr = np.array(exp_merged)
    if len(obs_arr) <= n_params + 1:
        return np.nan, np.nan

    chi2_stat = float(np.sum((obs_arr - exp_arr) ** 2 / np.clip(exp_arr, 1e-15, None)))
    ddl = max(1, len(obs_arr) - 1 - n_params)
    p_val = float(1 - chi2_dist.cdf(chi2_stat, df=ddl))
    return chi2_stat, p_val


def fit_distribution(
    data: np.ndarray,
    dist_name: str,
    variable: str,
) -> Optional[FittedDistribution]:
    """
    Ajuste une loi par MLE et calcule toutes les métriques (AIC, BIC, KS, AD, Chi²).
    Retourne None si l'ajustement échoue ou si la log-vraisemblance n'est pas finie.
    """
    n = len(data)

    try:
        dist_obj = getattr(stats, dist_name)
        data_fit = data.copy()

        # Préparation données selon contrainte de la loi
        if dist_name == 'beta':
            dmin, dmax = data_fit.min(), data_fit.max()
            if dmax <= dmin:
                return None
            data_fit = (data_fit - dmin) / (dmax - dmin) * 0.998 + 0.001
            params = dist_obj.fit(data_fit, floc=0, fscale=1)
        elif dist_name in ('lognorm', 'weibull_min', 'gamma', 'expon'):
            if data_fit.min() <= 0:
                data_fit = data_fit - data_fit.min() + 1e-6
            params = dist_obj.fit(data_fit, floc=0)
        else:
            params = dist_obj.fit(data_fit)

        # Log-vraisemblance
        log_lik = float(np.sum(dist_obj.logpdf(data_fit, *params)))
        if not np.isfinite(log_lik):
            return None

        # AIC / BIC
        p_k = DIST_N_PARAMS[dist_name]
        aic = float(2 * p_k - 2 * log_lik)
        bic = float(p_k * np.log(n) - 2 * log_lik)

        def cdf_func(x):
            return dist_obj.cdf(x, *params)

        # Test KS
        ks_stat, ks_pvalue = stats.kstest(data_fit, dist_obj.cdf, args=params)

        # Test Anderson-Darling
        ad_stat     = _anderson_darling_statistic(data_fit, cdf_func)
        ad_rejected = bool(ad_stat > MLE_AD_CRITICAL_5PCT) if np.isfinite(ad_stat) else False

        # Test Chi²
        chi2_stat, chi2_pvalue = _chi_square_gof(data_fit, cdf_func, p_k)

        return FittedDistribution(
            variable    = variable,
            dist_name   = dist_name,
            params      = params,
            log_lik     = log_lik,
            aic         = aic,
            bic         = bic,
            ks_stat     = float(ks_stat),
            ks_pvalue   = float(ks_pvalue),
            ad_stat     = float(ad_stat) if np.isfinite(ad_stat) else np.nan,
            ad_rejected = ad_rejected,
            chi2_stat   = float(chi2_stat)   if np.isfinite(chi2_stat)   else np.nan,
            chi2_pvalue = float(chi2_pvalue) if np.isfinite(chi2_pvalue) else np.nan,
        )

    except Exception as exc:
        print(f'  [WARN 3.2] {variable}/{dist_name} : ajustement échoué ; {exc}')
        return None


def plot_best_fits_m2(
    data: np.ndarray,
    variable: str,
    fitted_list: List[Optional[FittedDistribution]],
    best_aic: str,
    k_bins: int = 0,
) -> None:
    """
    Histogramme normalisé + 6 courbes FDP MLE superposées + Q-Q plot (loi Best_AIC).
    Couleurs cohérentes via _LAW_COLORS.
    Q-Q : formule de Hazen p_i=(i-0.5)/n.
    """
    if k_bins <= 0:
        k_bins = _sturges_bins(len(data))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Panneau gauche : histogramme + 6 FDP ──
    ax = axes[0]
    ax.hist(data, bins=k_bins, density=True,
            color=PALETTE['neutral'], alpha=0.4, edgecolor='white', label='Empirique')

    x_min, x_max = data.min(), data.max()
    x_grid = np.linspace(x_min - 0.05 * (x_max - x_min),
                         x_max + 0.05 * (x_max - x_min), 500)

    for fd in fitted_list:
        if fd is None:
            continue
        dist_obj = getattr(stats, fd.dist_name)
        color    = _LAW_COLORS.get(fd.dist_name, '#999999')
        try:
            data_fit = data.copy()
            if fd.dist_name == 'beta':
                dmin, dmax = data.min(), data.max()
                if dmax > dmin:
                    data_fit = (data - dmin) / (dmax - dmin) * 0.998 + 0.001
                x_plot = np.linspace(dmin, dmax, 500)
                x_norm = (x_plot - dmin) / (dmax - dmin) * 0.998 + 0.001
                pdf_vals = dist_obj.pdf(x_norm, *fd.params) / (dmax - dmin)
            elif fd.dist_name in ('lognorm', 'weibull_min', 'gamma', 'expon') and data.min() <= 0:
                shift  = data.min() - 1e-6
                x_plot = x_grid
                mask   = (x_plot - shift) > 0
                pdf_vals = np.zeros_like(x_plot)
                pdf_vals[mask] = dist_obj.pdf(x_plot[mask] - shift, *fd.params)
            else:
                x_plot   = x_grid
                pdf_vals = dist_obj.pdf(x_grid, *fd.params)

            label = f'{fd.dist_name} : KS p={fd.ks_pvalue:.3f}'
            ax.plot(x_plot, pdf_vals, color=color, lw=1.8, label=label)
        except Exception:
            pass

    ax.set_title(f'3.2 | {variable} : 6 lois MLE', fontweight='bold', fontsize=9)
    ax.set_xlabel(variable, fontsize=8)
    ax.set_ylabel('Densité', fontsize=8)
    ax.legend(fontsize=6, loc='upper right')

    # ── Panneau droit : Q-Q plot loi Best_AIC (formule Hazen) ──
    ax2 = axes[1]
    best_fd = next((fd for fd in fitted_list if fd is not None and fd.dist_name == best_aic), None)

    if best_fd is not None:
        dist_obj = getattr(stats, best_fd.dist_name)
        data_fit = data.copy()
        if best_fd.dist_name == 'beta':
            dmin, dmax = data.min(), data.max()
            if dmax > dmin:
                data_fit = (data - dmin) / (dmax - dmin) * 0.998 + 0.001
        elif best_fd.dist_name in ('lognorm', 'weibull_min', 'gamma', 'expon') and data.min() <= 0:
            data_fit = data - data.min() + 1e-6

        try:
            n = len(data_fit)
            # Formule de Hazen : p_i = (i - 0.5) / n
            i_vec   = np.arange(1, n + 1)
            probs   = (i_vec - 0.5) / n
            q_emp   = np.sort(data_fit)
            q_theo  = dist_obj.ppf(probs, *best_fd.params)

            color = _LAW_COLORS.get(best_fd.dist_name, PALETTE['mle'])
            ax2.scatter(q_theo, q_emp, s=4, alpha=0.5, color=color)
            lims = [min(q_theo.min(), q_emp.min()), max(q_theo.max(), q_emp.max())]
            ax2.plot(lims, lims, 'r--', lw=1.5, label='Alignement parfait')
            ax2.set_title(f'Q-Q plot : {best_aic} (Best AIC={best_fd.aic:.1f})',
                          fontweight='bold', fontsize=9)
            ax2.set_xlabel('Quantiles théoriques', fontsize=8)
            ax2.set_ylabel('Quantiles empiriques', fontsize=8)
            ax2.legend(fontsize=7)
        except Exception as e:
            ax2.text(0.5, 0.5, f'Q-Q indisponible\n{e}', ha='center', va='center',
                     transform=ax2.transAxes)
    else:
        ax2.text(0.5, 0.5, 'Aucune loi ajustée', ha='center', va='center',
                 transform=ax2.transAxes)

    fig.tight_layout()
    _savefig(fig, f'phase3_32_{variable}_mle_fits')


def section_32_parametric_mle(
    df_train_filtered: pd.DataFrame,
    sensors_keep: List[str],
    bins_map: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    3.2 — Estimation paramétrique MLE.

    Ajuste 6 lois pour chaque capteur + RUL.
    Sous-échantillonne à MAX_SAMPLE_MLE pour les tests.

    Retourne
    --------
    mle_summary_df : toutes variables × lois × métriques
    mle_best_df    : une ligne par variable (loi gagnante Best_AIC)
    """
    print('\n' + '=' * 70)
    print('  3.2 : ESTIMATION PARAMÉTRIQUE MLE')
    print('=' * 70)

    if bins_map is None:
        bins_map = {}

    variables = sensors_keep + ['RUL']
    all_rows:  List[Dict] = []
    best_rows: List[Dict] = []

    for var in variables:
        if var not in df_train_filtered.columns:
            print(f'  [WARN 3.2] Variable {var} absente ; ignorée.')
            continue

        data = df_train_filtered[var].dropna().values
        if len(data) < MLE_MIN_N:
            print(f'  [WARN 3.2] {var} : n={len(data)} < {MLE_MIN_N} ; ignorée.')
            continue

        # Sous-échantillonnage pour les tests
        data_sample = _sample(data, MAX_SAMPLE_MLE)
        print(f'  Ajustement {var} (n={len(data):,}, échantillon tests={len(data_sample):,}) ...')

        fitted_list: List[Optional[FittedDistribution]] = []
        for dist_name in DISTRIBUTIONS:
            fd = fit_distribution(data_sample, dist_name, var)
            fitted_list.append(fd)
            if fd:
                all_rows.append({
                    'Variable':    var,
                    'Distribution': dist_name,
                    'LogLik':      fd.log_lik,
                    'AIC':         fd.aic,
                    'BIC':         fd.bic,
                    'KS_stat':     fd.ks_stat,
                    'KS_pvalue':   fd.ks_pvalue,
                    'AD_stat':     fd.ad_stat,
                    'AD_rejected': fd.ad_rejected,
                    'Chi2_stat':   fd.chi2_stat,
                    'Chi2_pvalue': fd.chi2_pvalue,
                    'Params':      str(fd.params),
                    'N':           len(data_sample),
                })

        valid = [fd for fd in fitted_list if fd is not None and np.isfinite(fd.aic)]
        if not valid:
            print(f'  [WARN 3.2] {var} : aucune loi ajustée.')
            continue

        best_aic_fd = min(valid, key=lambda x: x.aic)
        best_bic_fd = min(valid, key=lambda x: x.bic)

        # Marquage Best_AIC / Best_BIC dans all_rows
        for row in all_rows:
            if row['Variable'] == var:
                row['Best_AIC'] = (row['Distribution'] == best_aic_fd.dist_name)
                row['Best_BIC'] = (row['Distribution'] == best_bic_fd.dist_name)

        best_rows.append({
            'Variable':      var,
            'Best_AIC_dist': best_aic_fd.dist_name,
            'Best_BIC_dist': best_bic_fd.dist_name,
            'AIC':           best_aic_fd.aic,
            'BIC':           best_bic_fd.bic,
            # la log-vraisemblance MOYENNE, comparable avec GMM.log_lik_mean et KDE.log_lik_mean.
            'LogLik':        best_aic_fd.log_lik / len(data_sample),
            'KS_stat':       best_aic_fd.ks_stat,
            'KS_pvalue':     best_aic_fd.ks_pvalue,
            'AD_stat':       best_aic_fd.ad_stat,
            'AD_rejected':   best_aic_fd.ad_rejected,
            'Params':        str(best_aic_fd.params),
        })

        # Visualisation (k_bins depuis bins_map si disponible)
        k_bins = bins_map.get(var, {}).get('optimal', 0)
        plot_best_fits_m2(data_sample, var, fitted_list, best_aic_fd.dist_name, k_bins)

        ks_ok = '✓' if best_aic_fd.ks_pvalue > 0.05 else '✗'
        print(f'    Best AIC={best_aic_fd.dist_name} (AIC={best_aic_fd.aic:.1f}) '
              f'| KS p={best_aic_fd.ks_pvalue:.4f}{ks_ok} '
              f'| AD A²={best_aic_fd.ad_stat:.3f}')

    mle_summary_df = pd.DataFrame(all_rows)
    mle_best_df    = pd.DataFrame(best_rows)

    # Heatmap p-values KS (variables × lois)
    if not mle_summary_df.empty:
        pivot_ks = mle_summary_df.pivot_table(
            index='Variable', columns='Distribution', values='KS_pvalue'
        )
        fig, ax = plt.subplots(figsize=(10, max(5, len(variables) * 0.5)))
        sns.heatmap(pivot_ks, annot=True, fmt='.3f', cmap='RdYlGn',
                    vmin=0, vmax=1, ax=ax, linewidths=0.5, linecolor='white',
                    annot_kws={'size': 7})
        ax.set_title('3.2 | Heatmap p-values KS (variables × lois)',
                     fontweight='bold')
        fig.tight_layout()
        _savefig(fig, 'phase3_32_ks_heatmap')

    mle_summary_df.to_csv(REPORTS_DIR / 'phase3_32_mle_summary.csv', index=False)
    mle_best_df.to_csv(   REPORTS_DIR / 'phase3_32_mle_best.csv',    index=False)
    print(f'\n  [3.2] {len(best_rows)} variables ajustées. Rapports → {REPORTS_DIR}')

    return mle_summary_df, mle_best_df


# =============================================================================
# 3.3 — ESTIMATION SEMI-PARAMÉTRIQUE GMM
# =============================================================================

@dataclass
class FittedGMM:
    """Résultat GMM pour une variable à K* composantes.  """
    variable:   str
    k_optimal:  int
    aic:        float
    bic:        float
    converged:  bool
    weights:    np.ndarray
    means:      np.ndarray
    stds:       np.ndarray
    gmm_object: Any  # GaussianMixture sklearn


def make_gmm(k: int) -> GaussianMixture:
    """Instancie un GMM avec les hyperparamètres standards du projet."""
    return GaussianMixture(
        n_components    = k,
        covariance_type = 'full',
        n_init          = N_INIT_GMM,
        init_params     = INIT_PARAMS_GMM,
        random_state    = RANDOM_STATE_GMM,
    )


def fit_gmm_single_k(
    data: np.ndarray,
    k: int,
    variable: str,
) -> Optional[Dict]:
    """
    Ajuste un GMM à k composantes sur data.
    Retourne un dict {k, aic, bic, converged, gmm} ou None si erreur.
    """
    try:
        sample = data
        if len(data) > MAX_FIT_SAMPLE:
            sample = np.random.default_rng(42).choice(data, MAX_FIT_SAMPLE, replace=False)

        gmm = make_gmm(k)
        gmm.fit(sample.reshape(-1, 1))

        if not gmm.converged_:
            print(f'  [WARN 3.3] {variable} K={k} : EM non convergé.')

        return {
            'k':         k,
            'aic':       float(gmm.aic(sample.reshape(-1, 1))),
            'bic':       float(gmm.bic(sample.reshape(-1, 1))),
            'converged': bool(gmm.converged_),
            'gmm':       gmm,
        }
    except Exception as exc:
        print(f'  [WARN 3.3] {variable} K={k} : {exc}')
        return None


def plot_best_bic_models_m3(
    data: np.ndarray,
    variable: str,
    k_results: List[Dict],
    best_k: int,
) -> None:
    """
    Panneau gauche  : courbes BIC/AIC vs K avec marqueur K*.
    Panneau droit   : histogramme + GMM optimal + composantes individuelles.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panneau 1 — BIC/AIC vs K
    ax = axes[0]
    valid = [r for r in k_results if r]
    ks   = [r['k']   for r in valid]
    bics = [r['bic'] for r in valid]
    aics = [r['aic'] for r in valid]

    ax.plot(ks, bics, 'o-',  color=PALETTE['mle'],  lw=2, label='BIC')
    ax.plot(ks, aics, 's--', color=PALETTE['gmm'],  lw=2, label='AIC')
    ax.axvline(best_k, color=PALETTE['danger'], linestyle=':', lw=2, label=f'K*={best_k}')
    ax.set_title(f'3.3 | {variable} : Sélection K par BIC/AIC',
                 fontweight='bold')
    ax.set_xlabel('Nombre de composantes K')
    ax.set_ylabel("Critère d'information")
    ax.legend()

    # Panneau 2 — Histogramme + GMM optimal
    ax2 = axes[1]
    best_result = next((r for r in valid if r['k'] == best_k), None)
    k_hist = _sturges_bins(len(data))
    ax2.hist(data, bins=k_hist, density=True,
             color=PALETTE['neutral'], alpha=0.4, edgecolor='white', label='Empirique')

    if best_result:
        gmm = best_result['gmm']
        x_grid = np.linspace(data.min(), data.max(), 300)
        log_dens  = gmm.score_samples(x_grid.reshape(-1, 1))
        pdf_total = np.exp(log_dens)
        ax2.plot(x_grid, pdf_total, color=PALETTE['gmm'], lw=2.5, label=f'GMM K={best_k}')

        # Composantes individuelles
        weights = gmm.weights_.flatten()
        means   = gmm.means_.flatten()
        stds    = np.sqrt(gmm.covariances_.flatten())
        colors_k = plt.cm.cool(np.linspace(0.1, 0.9, best_k))
        for j, (w, mu, sg, c) in enumerate(zip(weights, means, stds, colors_k)):
            comp = w * norm.pdf(x_grid, mu, sg)
            ax2.fill_between(x_grid, comp, alpha=0.2, color=c)
            ax2.plot(x_grid, comp, '--', lw=1.2, color=c,
                     label=f'k={j+1}: π={w:.2f} μ={mu:.2f} σ={sg:.2f}')

    ax2.set_title(f'3.3 | {variable} : GMM K*={best_k}', fontweight='bold')
    ax2.set_xlabel(variable)
    ax2.set_ylabel('Densité')
    ax2.legend(fontsize=7, loc='upper right')

    fig.tight_layout()
    _savefig(fig, f'phase3_33_{variable}_gmm_best')


def section_33_gmm(
    df_train_filtered: pd.DataFrame,
    sensors_keep: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    3.3 — Estimation semi-paramétrique GMM.

    K = 1 à 6 — cohérence avec les 6 régimes opératoires FD004.
    Sélection K* par BIC (AIC secondaire).

    Retourne
    --------
    gmm_all_df      : DataFrame  K × variable × métriques
    gmm_best_df     : DataFrame  K* par variable
    fitted_gmm_dict : Dict  variable → FittedGMM
    """
    print('\n' + '=' * 70)
    print('  3.3 : ESTIMATION SEMI-PARAMÉTRIQUE GMM')
    print(f'  K = {K_RANGE_GLOBAL.start} → {K_RANGE_GLOBAL.stop - 1}')
    print('=' * 70)

    variables      = sensors_keep + ['RUL']
    all_rows:  List[Dict] = []
    best_rows: List[Dict] = []
    fitted_gmm_dict: Dict[str, FittedGMM] = {}

    for var in variables:
        if var not in df_train_filtered.columns:
            print(f'  [WARN 3.3] Variable {var} absente ; ignorée.')
            continue

        data = df_train_filtered[var].dropna().values
        if len(data) < MLE_MIN_N:
            print(f'  [WARN 3.3] {var} : n={len(data)} < {MLE_MIN_N} ; ignorée.')
            continue

        print(f'\n  GMM : {var} (n={len(data):,})')
        k_results: List[Optional[Dict]] = []

        for k in K_RANGE_GLOBAL:
            res = fit_gmm_single_k(data, k, var)
            k_results.append(res)
            if res:
                conv = '✓' if res['converged'] else '✗'
                print(f'    K={k:>2}  BIC={res["bic"]:>10.1f}  '
                      f'AIC={res["aic"]:>10.1f}  conv={conv}')
                all_rows.append({
                    'Variable':      var,
                    'K':             k,
                    'AIC':           res['aic'],
                    'BIC':           res['bic'],
                    'GMM_Converged': res['converged'],
                    'N':             min(len(data), MAX_FIT_SAMPLE),
                })

        valid = [r for r in k_results if r]
        if not valid:
            print(f'  [WARN 3.3] {var} : aucun GMM ajusté.')
            continue

        best     = min(valid, key=lambda r: r['bic'])
        best_k   = best['k']
        best_aic_k = min(valid, key=lambda r: r['aic'])['k']

        if best_aic_k != best_k:
            print(f'    [INFO 3.3] {var} : K*_BIC={best_k} ≠ K*_AIC={best_aic_k}')

        gmm     = best['gmm']
        weights = gmm.weights_.flatten()
        means   = gmm.means_.flatten()
        stds    = np.sqrt(gmm.covariances_.flatten())

        print(f'    K*={best_k} | BIC={best["bic"]:.1f} | AIC={best["aic"]:.1f}')
        for j, (w, mu, sg) in enumerate(zip(weights, means, stds)):
            print(f'      k={j+1} : π={w:.3f}  μ={mu:.3f}  σ={sg:.3f}')

        # Log-vraisemblance pour 3.5
        sample = _sample(data, MAX_FIT_SAMPLE)
        log_lik_mean = float(gmm.score(sample.reshape(-1, 1)))  # score() = log-lik moyenne

        fitted_gmm_dict[var] = FittedGMM(
            variable   = var,
            k_optimal  = best_k,
            aic        = best['aic'],
            bic        = best['bic'],
            converged  = best['converged'],
            weights    = weights,
            means      = means,
            stds       = stds,
            gmm_object = gmm,
        )

        best_rows.append({
            'Variable':           var,
            'K_optimal':          best_k,
            'K_optimal_AIC':      best_aic_k,
            'AIC':                best['aic'],
            'BIC':                best['bic'],
            'GMM_Converged':      best['converged'],
            'LogLikelihood_Mean': log_lik_mean,
            'Weights':            str(weights.tolist()),
            'Means':              str(means.tolist()),
            'Stds':               str(stds.tolist()),
        })

        plot_best_bic_models_m3(data, var, valid, best_k)

    gmm_all_df  = pd.DataFrame(all_rows)
    gmm_best_df = pd.DataFrame(best_rows)

    gmm_all_df.to_csv( REPORTS_DIR / 'phase3_33_gmm_all.csv',  index=False)
    gmm_best_df.to_csv(REPORTS_DIR / 'phase3_33_gmm_best.csv', index=False)
    print(f'\n  [3.3] {len(best_rows)} variables traitées. Rapports → {REPORTS_DIR}')

    return gmm_all_df, gmm_best_df, fitted_gmm_dict


# =============================================================================
# 3.4 : ESTIMATION NON-PARAMÉTRIQUE KDE
# =============================================================================

@dataclass
class KDEResult:
    """Résultat KDE optimal pour une variable."""
    variable:     str
    bw_selected:  str       # 'scott' | 'silverman' | 'isj' | 'cv'
    bw_value:     float
    kernel_best:  str
    log_lik_mean: float
    n_peaks:      int
    entropy_kde:  float
    x_grid:       np.ndarray
    density:      np.ndarray
    success_isj:  bool


def bandwidth_scott(data: np.ndarray) -> float:
    """
    h_scott = 1.06 x sigma x n^(-1/5).

    Plancher h_min = max(sigma*0.01, 1e-4) pour eviter h=0
    sur distributions quasi-discretes (ex. sensor_19 : 2 valeurs, sigma faible).
    Sans ce plancher : ValueError sklearn 'bandwidth must be in range (0.0, inf)'.
    """
    n     = len(data)
    sigma = np.std(data, ddof=1)
    h     = 1.06 * sigma * n ** (-0.2)
    h_min = max(sigma * 0.01, 1e-4)
    return max(h, h_min)


def bandwidth_silverman(data: np.ndarray) -> float:
    """
    h_silverman = 0.9 x min(sigma, IQR/1.34) x n^(-1/5).

    Double protection contre h=0 :
    1) Si IQR=0 (distribution discrete : ex. sensor_19 Q1=Q3=100),
       min(sigma, 0/1.34) = 0 → on utilise sigma seul comme referent.
    2) Plancher h_min = max(sigma*0.01, 1e-4) applique apres calcul.
    Symptome sans fix : [WARN] 'Got np.float64(0.0)' x 4 noyaux x 2 methodes.
    """
    n     = len(data)
    sigma = np.std(data, ddof=1)
    iqr   = np.percentile(data, 75) - np.percentile(data, 25)
    spread = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    h      = 0.9 * spread * n ** (-0.2)
    h_min  = max(sigma * 0.01, 1e-4)
    return max(h, h_min)


def bandwidth_isj(data: np.ndarray) -> Tuple[float, bool]:
    """
    Bandwidth ISJ via KDEpy.FFTKDE.
    Retourne (h, success). Si KDEpy absent → fallback Silverman.
    """
    if not ISJ_AVAILABLE:
        return bandwidth_silverman(data), False
    try:
        kde_obj = FFTKDE(bw='ISJ')
        kde_obj.fit(data)
        return float(kde_obj.bw), True
    except Exception as exc:
        print(f'  [WARN 3.4] ISJ failed : {exc} : fallback Silverman')
        return bandwidth_silverman(data), False


def fit_kde_density(
    data: np.ndarray,
    kernel: str,
    bandwidth: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Ajuste une KDE et retourne (x_grid, densite, log-lik MOYENNE).

    kde.score() retourne la SOMME des log-densites, pas la moyenne.
    On divise par n pour obtenir une metrique comparable entre methodes
    (GMM et KDE doivent etre sur la meme echelle).
    Evaluation du LL sur un sous-echantillon (max 5000 pts) pour
    eviter le blocage sur 61k observations avec plusieurs noyaux.
    """
    kde = KernelDensity(kernel=kernel, bandwidth=bandwidth)
    kde.fit(data.reshape(-1, 1))
    x_grid   = np.linspace(data.min(), data.max(), KDE_GRID_POINTS)
    log_dens = kde.score_samples(x_grid.reshape(-1, 1))
    density  = np.exp(log_dens)
    # sous-echantillon pour le score (performance) puis moyenne
    eval_data = _sample(data, 5_000)
    log_lik_sum  = float(kde.score(eval_data.reshape(-1, 1)))
    log_lik_mean = log_lik_sum / len(eval_data)   # MOYENNE — comparable GMM/MLE
    return x_grid, density, log_lik_mean


def _kde_n_peaks(density: np.ndarray) -> int:
    """Nombre de modes locaux dans la densité KDE."""
    n = 0
    for i in range(1, len(density) - 1):
        if density[i] > density[i - 1] and density[i] > density[i + 1]:
            n += 1
    return max(1, n)


def _kde_entropy(x_grid: np.ndarray, density: np.ndarray) -> float:
    """Entropie de Shannon discrétisée H = −Σ p(x) log(p(x)) dx — normalisée."""
    dx = x_grid[1] - x_grid[0] if len(x_grid) > 1 else 1.0
    p  = np.clip(density * dx, 1e-15, None)
    p /= p.sum()  # normalisation
    return float(-np.sum(p * np.log(p)))


def run_global_kde(data: np.ndarray, variable: str) -> KDEResult:
    """
    Évalue les 3-4 bandwidths × 4 noyaux pour une variable.
    Sélectionne le meilleur selon log-lik moyenne.
    Priorité ISJ en cas de tie-break (Δ < 1%).
    """
    h_scott     = bandwidth_scott(data)
    h_silverman = bandwidth_silverman(data)
    h_isj, isj_ok = bandwidth_isj(data)

    bandwidths: Dict[str, Optional[float]] = {
        'scott':     h_scott,
        'silverman': h_silverman,
        'isj':       h_isj if isj_ok else None,
    }

    if USE_CV:
        grid = np.logspace(-2, 0, 20) * np.std(data, ddof=1)
        cv_kde = GridSearchCV(KernelDensity(kernel='gaussian'),
                              param_grid={'bandwidth': grid}, cv=5)
        cv_kde.fit(data.reshape(-1, 1))
        bandwidths['cv'] = float(cv_kde.best_params_['bandwidth'])

    best_ll      = -np.inf
    best_bw_name = 'silverman'
    best_kernel  = 'gaussian'
    best_x       = None
    best_density = None
    all_ll: Dict[str, float] = {}

    for bw_name, h in bandwidths.items():
        if h is None:
            continue
        for kernel in KDE_KERNELS:
            try:
                x_g, dens, ll = fit_kde_density(data, kernel, h)
                all_ll[f'{bw_name}_{kernel}'] = ll
                if ll > best_ll:
                    best_ll, best_bw_name, best_kernel = ll, bw_name, kernel
                    best_x, best_density = x_g, dens
            except Exception as exc:
                print(f'  [WARN 3.4] {variable} {bw_name}/{kernel} : {exc}')

    # Tie-break en faveur d'ISJ (plus robuste théoriquement)
    key_isj = 'isj_gaussian'
    key_best = f'{best_bw_name}_{best_kernel}'
    if isj_ok and key_isj in all_ll and key_best != key_isj:
        if abs(all_ll[key_best] - all_ll[key_isj]) / max(abs(all_ll[key_isj]), 1e-6) < 0.01:
            best_bw_name = 'isj'
            best_kernel  = 'gaussian'
            h_best = bandwidths['isj']
            best_x, best_density, best_ll = fit_kde_density(data, 'gaussian', h_best)

    h_final  = bandwidths.get(best_bw_name, h_silverman) or h_silverman
    n_peaks  = _kde_n_peaks(best_density) if best_density is not None else 1
    entropy  = _kde_entropy(best_x, best_density) if best_x is not None and best_density is not None else np.nan

    return KDEResult(
        variable     = variable,
        bw_selected  = best_bw_name,
        bw_value     = float(h_final),
        kernel_best  = best_kernel,
        log_lik_mean = float(best_ll),
        n_peaks      = n_peaks,
        entropy_kde  = float(entropy),
        x_grid       = best_x if best_x is not None else np.linspace(data.min(), data.max(), KDE_GRID_POINTS),
        density      = best_density if best_density is not None else np.zeros(KDE_GRID_POINTS),
        success_isj  = isj_ok,
    )


def _compute_per_kernel_bw(
    data: np.ndarray,
    bw_map: Dict[str, float],
) -> Dict[str, Tuple[float, float, np.ndarray, np.ndarray]]:
    """
    Pour chaque noyau, sélectionne le bandwidth optimal (max log-lik).
    Retourne {kernel: (best_h, best_ll, x_grid, density)}.
    """
    per_kernel: Dict[str, Tuple[float, float, np.ndarray, np.ndarray]] = {}
    for kernel in KDE_KERNELS:
        best_ll = -np.inf
        best_h  = list(bw_map.values())[0]
        best_x  = best_d = None
        for bw_name, h in bw_map.items():
            try:
                x_g, dens, ll = fit_kde_density(data, kernel, h)
                if ll > best_ll:
                    best_ll, best_h, best_x, best_d = ll, h, x_g, dens
            except Exception:
                pass
        if best_x is not None:
            per_kernel[kernel] = (best_h, best_ll, best_x, best_d)
    return per_kernel


def plot_global_sensors_m4(
    data: np.ndarray,
    variable: str,
    per_kernel_results: Dict[str, Tuple[float, float, np.ndarray, np.ndarray]],
) -> None:
    """
    Histogramme + 4 courbes KDE — chaque noyau avec son meilleur bandwidth.
    """
    kernel_colors = {
        'gaussian':     PALETTE['mle'],
        'epanechnikov': PALETTE['gmm'],
        'cosine':       PALETTE['kde'],
        'tophat':       PALETTE['danger'],
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    k_hist = _sturges_bins(len(data))
    ax.hist(data, bins=k_hist, density=True,
            color=PALETTE['neutral'], alpha=0.35, edgecolor='white', label='Empirique')

    for kernel, (h, ll, x_g, dens) in per_kernel_results.items():
        color = kernel_colors.get(kernel, '#999999')
        ax.plot(x_g, dens, lw=1.8, color=color,
                label=f'{kernel} ; h={h:.4f} ; LL={ll:.2f}')

    ax.set_title(f'3.4 | {variable} : KDE 4 noyaux (best h par noyau)',
                 fontweight='bold')
    ax.set_xlabel(variable)
    ax.set_ylabel('Densité')
    ax.legend(fontsize=8)
    fig.tight_layout()
    _savefig(fig, f'phase3_34_{variable}_kde_global')


def _plot_bandwidth_biasvariance(data: np.ndarray, variable: str) -> None:
    """Biais-variance : h×0.5 / h×1 / h×2 sur une variable."""
    h_ref = bandwidth_silverman(data)
    configs = [
        (h_ref * 0.5, 'h×0.5 (sous-lissage)', PALETTE['danger']),
        (h_ref * 1.0, f'h×1.0 = {h_ref:.4f} (optimal)', PALETTE['gmm']),
        (h_ref * 2.0, 'h×2.0 (sur-lissage)', PALETTE['histogram']),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (h, title, color) in zip(axes, configs):
        k_hist = _sturges_bins(len(data))
        ax.hist(data, bins=k_hist, density=True,
                color=PALETTE['neutral'], alpha=0.35, edgecolor='white')
        try:
            x_grid = np.linspace(data.min(), data.max(), KDE_GRID_POINTS)
            _, dens, _ = fit_kde_density(data, 'gaussian', h)
            ax.plot(x_grid, dens, color=color, lw=2)
        except Exception:
            pass
        ax.set_title(title, fontsize=8, fontweight='bold')
        ax.set_xlabel(variable, fontsize=8)

    fig.suptitle(f'3.4 | {variable} : Compromis biais-variance bandwidth',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    _savefig(fig, f'phase3_34_bandwidth_biasvariance_{variable}')


def _run_kde_by_regime(
    variable: str,
    df_train_filtered: pd.DataFrame,
    h_opt: float,
    kernel: str = 'gaussian',
) -> None:
    """
    KDE par régime opérationnel (K=6) pour les capteurs pivots.
    """
    if 'regime' not in df_train_filtered.columns:
        return

    regimes = sorted(df_train_filtered['regime'].unique())
    palette_reg = plt.cm.tab10(np.linspace(0, 1, len(regimes)))

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, reg in enumerate(regimes):
        subset = df_train_filtered[df_train_filtered['regime'] == reg][variable].dropna().values
        if len(subset) < MLE_MIN_N:
            continue
        x_grid = np.linspace(subset.min(), subset.max(), KDE_GRID_POINTS)
        try:
            kde = KernelDensity(kernel=kernel, bandwidth=h_opt)
            kde.fit(subset.reshape(-1, 1))
            dens = np.exp(kde.score_samples(x_grid.reshape(-1, 1)))
            ax.plot(x_grid, dens, color=palette_reg[idx], lw=1.8,
                    label=f'Régime {reg} (N={len(subset):,})')
        except Exception:
            pass

    ax.set_xlabel(variable, fontsize=9)
    ax.set_ylabel('Densité', fontsize=9)
    ax.set_title(f'3.4 | {variable} : KDE par régime (K=6)',
                 fontweight='bold')
    ax.legend(fontsize=7)
    fig.tight_layout()
    _savefig(fig, f'phase3_34_by_regime_{variable}')


def section_34_kde(
    df_train_filtered: pd.DataFrame,
    sensors_keep: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    3.4 — Estimation non-paramétrique KDE.

    Évalue Scott / Silverman / ISJ (/ CV) × 4 noyaux.
    Sélectionne le meilleur par log-vraisemblance.
    Trace per-kernel (chaque noyau avec son best-h) + biais-variance + KDE/régime.

    Retourne
    --------
    kde_summary_df    : variable × bandwidth × métriques
    kde_best_df       : une ligne par variable
    kde_densities_dict : variable → KDEResult
    """
    print('\n' + '=' * 70)
    print('  3.4 : ESTIMATION NON-PARAMÉTRIQUE KDE')
    print('=' * 70)

    variables = sensors_keep + ['RUL']
    summary_rows: List[Dict] = []
    best_rows:    List[Dict] = []
    kde_densities_dict: Dict[str, KDEResult] = {}

    for var in variables:
        if var not in df_train_filtered.columns:
            print(f'  [WARN 3.4] Variable {var} absente ; ignorée.')
            continue

        data = df_train_filtered[var].dropna().values
        if len(data) < MLE_MIN_N:
            print(f'  [WARN 3.4] {var} : n={len(data)} < {MLE_MIN_N} ; ignorée.')
            continue

        print(f'\n  KDE : {var} (n={len(data):,})')

        # Sélection globale optimale
        kde_res = run_global_kde(data, var)
        kde_densities_dict[var] = kde_res

        # Bandwidths disponibles (pour per-kernel + CSV)
        h_scott     = bandwidth_scott(data)
        h_silverman = bandwidth_silverman(data)
        h_isj, isj_ok = bandwidth_isj(data)
        bw_map: Dict[str, float] = {'scott': h_scott, 'silverman': h_silverman}
        if isj_ok:
            bw_map['isj'] = h_isj

        # CSV résumé par bandwidth (noyau gaussien de référence)
        for bw_name, h in bw_map.items():
            try:
                x_g, dens, ll = fit_kde_density(data, 'gaussian', h)
                summary_rows.append({
                    'Variable':          var,
                    'BW_method':         bw_name,
                    'BW_value':          float(h),
                    'LogLikelihood_Mean': float(ll),
                    'N_peaks_KDE':       _kde_n_peaks(dens),
                    'Entropy_KDE':       float(_kde_entropy(x_g, dens)),
                    'ISJ_available':     ISJ_AVAILABLE,
                })
            except Exception as exc:
                print(f'  [WARN 3.4] {var}/{bw_name} : {exc}')

        best_rows.append({
            'Variable':          var,
            'BW_Selected':       kde_res.bw_selected,
            'BW_Value':          kde_res.bw_value,
            'Kernel_Best':       kde_res.kernel_best,
            'LogLikelihood_Mean': kde_res.log_lik_mean,
            'N_peaks_KDE':       kde_res.n_peaks,
            'Entropy_KDE':       kde_res.entropy_kde,
            'ISJ_success':       kde_res.success_isj,
        })

        print(f'    BW={kde_res.bw_selected} ({kde_res.bw_value:.4f}) '
              f'| kernel={kde_res.kernel_best} '
              f'| LL={kde_res.log_lik_mean:.2f} '
              f'| N_peaks={kde_res.n_peaks}')

        # Visualisation per-kernel
        per_kernel = _compute_per_kernel_bw(data, bw_map)
        plot_global_sensors_m4(data, var, per_kernel)

        # Biais-variance pour RUL
        if var == 'RUL':
            _plot_bandwidth_biasvariance(data, var)

        # KDE stratifiée par régime pour capteurs pivots
        if var in PIVOT_SENSORS:
            _run_kde_by_regime(var, df_train_filtered, kde_res.bw_value, kde_res.kernel_best)

    kde_summary_df = pd.DataFrame(summary_rows)
    kde_best_df    = pd.DataFrame(best_rows)

    kde_summary_df.to_csv(REPORTS_DIR / 'phase3_34_kde_summary.csv', index=False)
    kde_best_df.to_csv(   REPORTS_DIR / 'phase3_34_kde_best.csv',    index=False)
    print(f'\n  [3.4] {len(best_rows)} variables traitées. Rapports → {REPORTS_DIR}')

    return kde_summary_df, kde_best_df, kde_densities_dict


# =============================================================================
# 3.5 — COMPARAISON DES 4 MÉTHODES
# =============================================================================

def build_comparison_table(
    sensors_keep: List[str],
    bins_map: Dict,
    report_bins: pd.DataFrame,
    mle_best_df: pd.DataFrame,
    gmm_best_df: pd.DataFrame,
    kde_best_df: pd.DataFrame,
    kde_densities_dict: Dict[str, KDEResult],
) -> pd.DataFrame:
    """
    Construit la table unifiée de comparaison (une ligne par variable × méthode).
    Colonnes : Variable | Method | Best_Distribution | KS_stat | KS_pvalue |
               AD_stat | Chi2_stat | Chi2_pvalue | AIC | BIC | LogLikelihood_Mean |
               Bandwidth | K_optimal | N_peaks | Entropy_KDE | Rank_per_variable
    """
    variables = sensors_keep + ['RUL']
    rows: List[Dict] = []

    def _get(df: pd.DataFrame, var: str, col: str, default=np.nan):
        mask = df['Variable'] == var if 'Variable' in df.columns else pd.Series([], dtype=bool)
        if mask.any() and col in df.columns:
            val = df.loc[mask, col].values[0]
            return val
        return default

    for var in variables:
        kde_res  = kde_densities_dict.get(var)
        # L'histogramme n'a pas de log-vraisemblance au sens parametrique.
        # Utiliser kde_res.log_lik_mean ici serait une erreur conceptuelle : ce serait
        # attribuer a la methode histogramme le score de la KDE.
        # La comparaison des methodes pour l'histogramme repose sur N_peaks et K_optimal.
        ll_hist   = np.nan
        n_peaks_h = int(_get(report_bins, var, 'N_peaks', 1))
        k_opt    = int(_get(report_bins, var, 'k_Optimal', bins_map.get(var, {}).get('optimal', 0)))

        # ── Histogramme ──
        rows.append({
            'Variable': var, 'Method': 'histogram',
            'Best_Distribution': f'K={k_opt}',
            'KS_stat': np.nan, 'KS_pvalue': np.nan, 'AD_stat': np.nan,
            'Chi2_stat': np.nan, 'Chi2_pvalue': np.nan,
            'AIC': np.nan, 'BIC': np.nan,
            'LogLikelihood_Mean': ll_hist,
            'Bandwidth': np.nan, 'K_optimal': np.nan,
            'N_peaks': float(n_peaks_h), 'Entropy_KDE': np.nan,
        })

        # ── MLE ──
        rows.append({
            'Variable': var, 'Method': 'mle',
            'Best_Distribution': str(_get(mle_best_df, var, 'Best_AIC_dist', '')),
            'KS_stat':   _get(mle_best_df, var, 'KS_stat'),
            'KS_pvalue': _get(mle_best_df, var, 'KS_pvalue'),
            'AD_stat':   _get(mle_best_df, var, 'AD_stat'),
            'Chi2_stat': np.nan, 'Chi2_pvalue': np.nan,
            'AIC':       _get(mle_best_df, var, 'AIC'),
            'BIC':       _get(mle_best_df, var, 'BIC'),
            'LogLikelihood_Mean': _get(mle_best_df, var, 'LogLik'),
            'Bandwidth': np.nan, 'K_optimal': np.nan,
            'N_peaks': np.nan, 'Entropy_KDE': np.nan,
        })

        # ── GMM ──
        rows.append({
            'Variable': var, 'Method': 'gmm',
            'Best_Distribution': f'K={_get(gmm_best_df, var, "K_optimal", "")}',
            'KS_stat': np.nan, 'KS_pvalue': np.nan, 'AD_stat': np.nan,
            'Chi2_stat': np.nan, 'Chi2_pvalue': np.nan,
            'AIC':       _get(gmm_best_df, var, 'AIC'),
            'BIC':       _get(gmm_best_df, var, 'BIC'),
            'LogLikelihood_Mean': _get(gmm_best_df, var, 'LogLikelihood_Mean'),
            'Bandwidth': np.nan,
            'K_optimal': _get(gmm_best_df, var, 'K_optimal'),
            'N_peaks': np.nan, 'Entropy_KDE': np.nan,
        })

        # ── KDE ──
        rows.append({
            'Variable': var, 'Method': 'kde',
            'Best_Distribution': str(_get(kde_best_df, var, 'BW_Selected', '')),
            'KS_stat': np.nan, 'KS_pvalue': np.nan, 'AD_stat': np.nan,
            'Chi2_stat': np.nan, 'Chi2_pvalue': np.nan,
            'AIC': np.nan, 'BIC': np.nan,
            'LogLikelihood_Mean': _get(kde_best_df, var, 'LogLikelihood_Mean'),
            'Bandwidth':  _get(kde_best_df, var, 'BW_Value'),
            'K_optimal':  np.nan,
            'N_peaks':    _get(kde_best_df, var, 'N_peaks_KDE'),
            'Entropy_KDE': _get(kde_best_df, var, 'Entropy_KDE'),
        })

    df = pd.DataFrame(rows)
    # Le rang est calcule uniquement sur les methodes ayant un LL comparable
    # (mle, gmm, kde). L'histogramme n'a pas de LL — il recoit un rang NaN.
    # Cela evite un biais dans le classement du quadrant de la section 3.5.
    mask_ll = df['Method'] != 'histogram'
    df.loc[mask_ll, 'Rank_per_variable'] = (
        df[mask_ll]
        .groupby('Variable')['LogLikelihood_Mean']
        .rank(ascending=False, method='min', na_option='bottom')
    )
    df.loc[~mask_ll, 'Rank_per_variable'] = np.nan
    return df


def plot_quadrant_interpretability(comparison_df: pd.DataFrame) -> None:
    """
    Quadrant Interprétabilité × Puissance Prédictive (4 méthodes).
    Reproduit la figure Comparaison_des_3_Familles_de_Modèles.png + Histogramme.
    """
    methods = ['histogram', 'mle', 'gmm', 'kde']
    interp_scores = {'histogram': 5, 'mle': 4, 'kde': 3, 'gmm': 2}

    ll_means: Dict[str, float] = {}
    for m in methods:
        subset = comparison_df[comparison_df['Method'] == m]['LogLikelihood_Mean'].dropna()
        ll_means[m] = float(subset.mean()) if len(subset) > 0 else 0.0

    ll_arr  = np.array(list(ll_means.values()))
    ll_range = (ll_arr.max() - ll_arr.min()) or 1.0
    power = {m: (v - ll_arr.min()) / ll_range for m, v in ll_means.items()}

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(0.5, color='grey', lw=0.8, ls='--', alpha=0.5)
    ax.axvline(3.0, color='grey', lw=0.8, ls='--', alpha=0.5)

    for label, x_pos, y_pos in [
        ('Recherche avancée', 1.0, 0.75),
        ('Idéal métier',      4.5, 0.75),
        ('À éviter',          1.0, 0.25),
        ('Usage pédagogique', 4.5, 0.25),
    ]:
        ax.text(x_pos, y_pos, label, ha='center', fontsize=9, color='grey')

    for m in methods:
        x, y = interp_scores[m], power[m]
        color = PALETTE[m]
        ax.scatter(x, y, s=160, color=color, zorder=5)
        ax.annotate(m, (x, y), textcoords='offset points',
                    xytext=(8, 4), fontsize=10, fontweight='bold', color=color)

    ax.set_xlim(0.5, 6)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel('Interprétabilité (score)', fontsize=11)
    ax.set_ylabel('Puissance prédictive (LL normalisé)', fontsize=11)
    ax.set_title(
        '3.5 | Comparaison Familles : Interprétabilité vs Puissance Prédictive',
        fontweight='bold', fontsize=10)
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xticklabels(['Faible\ninterprétabilité', '', '', 'Haute\ninterprétabilité'])
    fig.tight_layout()
    _savefig(fig, 'phase3_35_quadrant_interpretability')


def plot_method_ranking_per_variable(comparison_df: pd.DataFrame) -> None:
    """Heatmap Ranking 1–4 par variable × méthode."""
    pivot = comparison_df.pivot_table(
        index='Variable', columns='Method', values='Rank_per_variable'
    )
    fig, ax = plt.subplots(figsize=(8, max(5, len(pivot) * 0.5)))
    sns.heatmap(pivot, annot=True, fmt='.0f', cmap='RdYlGn_r',
                vmin=1, vmax=4, ax=ax, linewidths=0.5, linecolor='white',
                annot_kws={'size': 9})
    ax.set_title('3.5 | Ranking méthodes par variable (1=meilleur)',
                 fontweight='bold')
    fig.tight_layout()
    _savefig(fig, 'phase3_35_ranking_heatmap')


def _plot_loglikelihood_comparison(
    comparison_df: pd.DataFrame,
    variables: List[str],
) -> None:
    """Log-vraisemblance moyenne par méthode et variable, <= 4 variables par image."""
    methods = ['histogram', 'mle', 'gmm', 'kde']

    for part, group in enumerate(chunk_list(list(variables), 4), start=1):
        n     = len(group)
        ncols = 2 if n > 1 else 1
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(13, 4.6 * nrows),
                                 squeeze=False, constrained_layout=True)
        axes = axes.reshape(-1)
        fig.suptitle('Log-vraisemblance par méthode et variable',
                     fontweight='bold', fontsize=16, color=PALETTE.get('mle', '#1a3a5c'))

        for i, var in enumerate(group):
            ax     = axes[i]
            subset = comparison_df[comparison_df['Variable'] == var]
            ll_vals = []
            for m in methods:
                sub_m = subset[subset['Method'] == m]
                val = float(sub_m['LogLikelihood_Mean'].values[0]) \
                      if len(sub_m) > 0 and np.isfinite(sub_m['LogLikelihood_Mean'].values[0]) \
                      else 0.0
                ll_vals.append(val)
            ax.bar(methods, ll_vals, color=[PALETTE[m] for m in methods],
                   alpha=0.85, edgecolor='white')
            ax.set_title(sensor_title(var))
            ax.set_ylabel('LL moyen')
            ax.tick_params(axis='x', rotation=15)

        for j in range(n, len(axes)):
            axes[j].set_visible(False)

        _savefig(fig, f'phase3_35_loglikelihood_{part}')


def _plot_overlay_methods(
    data: np.ndarray,
    variable: str,
    bins_map: Dict,
    mle_best_df: pd.DataFrame,
    fitted_gmm_dict: Dict,
    kde_densities_dict: Dict,
) -> None:
    """Superposition des 4 estimations pour une variable sur le même graphique."""
    fig, ax = plt.subplots(figsize=(10, 5))

    k_opt = bins_map.get(variable, {}).get('optimal', _sturges_bins(len(data)))
    ax.hist(data, bins=k_opt, density=True,
            color=PALETTE['neutral'], alpha=0.35, edgecolor='white',
            label=f'Histogramme (k={k_opt})')

    x_grid = np.linspace(data.min(), data.max(), 300)

    # MLE — loi Best_AIC
    mle_mask = mle_best_df['Variable'] == variable if not mle_best_df.empty else pd.Series([], dtype=bool)
    if isinstance(mle_mask, pd.Series) and mle_mask.any():
        dist_name  = mle_best_df.loc[mle_mask, 'Best_AIC_dist'].values[0]
        params_str = mle_best_df.loc[mle_mask, 'Params'].values[0]
        try:
            params = ast.literal_eval(params_str)
            dist_obj = getattr(stats, dist_name)
            pdf_vals = dist_obj.pdf(x_grid, *params)
            ax.plot(x_grid, pdf_vals, lw=2, color=PALETTE['mle'],
                    label=f'MLE ({dist_name})')
        except Exception:
            pass

    # GMM — K* composantes
    if variable in fitted_gmm_dict:
        fg = fitted_gmm_dict[variable]
        try:
            log_dens = fg.gmm_object.score_samples(x_grid.reshape(-1, 1))
            ax.plot(x_grid, np.exp(log_dens), lw=2, color=PALETTE['gmm'],
                    label=f'GMM (K*={fg.k_optimal})')
        except Exception:
            pass

    # KDE — bandwidth optimal
    if variable in kde_densities_dict:
        kr = kde_densities_dict[variable]
        ax.plot(kr.x_grid, kr.density, lw=2, color=PALETTE['kde'],
                label=f'KDE ({kr.bw_selected}, {kr.kernel_best})')

    ax.set_title(f'3.5 | {variable} : Superposition 4 estimations',
                 fontweight='bold')
    ax.set_xlabel(variable)
    ax.set_ylabel('Densité')
    ax.legend(fontsize=9)
    fig.tight_layout()
    _savefig(fig, f'phase3_35_overlay_{variable}')


def export_comparison_report(
    comparison_df: pd.DataFrame,
    recommended_df: pd.DataFrame,
    sensors_keep: List[str],
    gmm_best_df: pd.DataFrame,
    kde_best_df: pd.DataFrame,
    mle_best_df: pd.DataFrame,
    report_bins: pd.DataFrame,
) -> None:
    """Rapport texte synthétique — méthode recommandée + justification par variable."""
    report_path = REPORTS_DIR / 'phase3_35_comparison_report.txt'

    def _get(df: pd.DataFrame, var: str, col: str, default='N/A'):
        mask = df['Variable'] == var if 'Variable' in df.columns else pd.Series([], dtype=bool)
        if isinstance(mask, pd.Series) and mask.any() and col in df.columns:
            return df.loc[mask, col].values[0]
        return default

    lines: List[str] = [
        '=' * 80,
        '  SAMP : Rapport de comparaison des méthodes FDP',
        '  Dataset : NASA C-MAPSS FD004',
        '=' * 80,
        '',
    ]

    variables = sensors_keep + ['RUL']
    for var in variables:
        rec_row = recommended_df[recommended_df['Variable'] == var]
        if rec_row.empty:
            continue

        rec_method = str(rec_row['Recommended_Method'].values[0])
        rec_ll     = float(rec_row['Best_LL'].values[0]) \
                     if not rec_row['Best_LL'].isna().all() else np.nan
        n_peaks_h  = int(_get(report_bins, var, 'N_peaks', 1))
        k_gmm      = _get(gmm_best_df,    var, 'K_optimal', 1)
        bw_sel     = _get(kde_best_df,    var, 'BW_Selected', 'N/A')
        n_peaks_k  = _get(kde_best_df,    var, 'N_peaks_KDE', 1)
        ks_pval    = _get(mle_best_df,    var, 'KS_pvalue', np.nan)
        best_dist  = _get(mle_best_df,    var, 'Best_AIC_dist', 'N/A')

        ks_str = f'{ks_pval:.4f}' if isinstance(ks_pval, float) else str(ks_pval)
        ll_str = f'{rec_ll:.2f}'  if np.isfinite(rec_ll) else 'N/A'

        lines.append(f'Variable : {var}')
        lines.append(f'  Méthode recommandée : {rec_method} (LL moyen = {ll_str})')
        lines.append(f'  Best loi MLE (AIC)  : {best_dist} | KS p-value = {ks_str}')
        lines.append(f'  GMM K*              : {k_gmm}')
        lines.append(f'  KDE bandwidth       : {bw_sel} | N_peaks KDE = {n_peaks_k}')

        if int(n_peaks_h) > 1 or int(n_peaks_k) > 1:
            lines.append('  → Modes multiples détectés : GMM ou KDE recommandé.')
        else:
            lines.append('  → Distribution unimodale.')

        try:
            ks_ok = isinstance(ks_pval, float) and ks_pval > 0.05
            k_int = int(float(k_gmm)) if str(k_gmm).replace('.', '').isdigit() else 0
            if k_int <= 1 and ks_ok:
                lines.append('  → MLE suffisant (K*=1, KS accepté).')
            if k_int > 3:
                lines.append('  → K*>3 : structure complexe : KDE ou GMM multi-modal plus adapté.')
        except Exception:
            pass

        if var == 'RUL':
            lines.append('  Métier : RUL bimodal (sain RUL>30 vs critique RUL≤30).')
            lines.append('           KDE ou GMM K=2 pour modéliser les deux états.')
        else:
            lines.append(f'  Métier : capteur {var} ; signal de dégradation moteur.')
            lines.append('           Comparer distribution saine vs dégradée (RUL≤30 / RUL>30).')
        lines.append('')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'  → Rapport texte : {report_path}')


def section_35_compare_four_methods(
    df_train_filtered: pd.DataFrame,
    sensors_keep: List[str],
    bins_map: Dict,
    mle_best_df: pd.DataFrame,
    gmm_best_df: pd.DataFrame,
    kde_best_df: pd.DataFrame,
    fitted_gmm_dict: Optional[Dict] = None,
    kde_densities_dict: Optional[Dict] = None,
    report_bins: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    3.5 — Comparaison systématique des 4 méthodes d'estimation FDP.

    Retourne
    --------
    comparison_df  : table unifiée (variable × méthode × métriques)
    recommended_df : une ligne par variable (méthode recommandée par LL)
    """
    print('\n' + '=' * 70)
    print('  3.5 : COMPARAISON DES 4 MÉTHODES')
    print('=' * 70)

    if fitted_gmm_dict    is None: fitted_gmm_dict    = {}
    if kde_densities_dict is None: kde_densities_dict = {}
    if report_bins        is None: report_bins = pd.DataFrame(
        columns=['Variable', 'N_peaks', 'k_Optimal'])

    # Table de comparaison
    comparison_df = build_comparison_table(
        sensors_keep, bins_map, report_bins,
        mle_best_df, gmm_best_df, kde_best_df,
        kde_densities_dict,
    )

    # Table recommandations (meilleure LL par variable)
    variables = sensors_keep + ['RUL']
    rec_rows: List[Dict] = []
    for var in variables:
        subset = comparison_df[comparison_df['Variable'] == var].copy()
        valid  = subset.dropna(subset=['LogLikelihood_Mean'])
        if valid.empty:
            continue
        best_row = valid.loc[valid['LogLikelihood_Mean'].idxmax()]
        rec_rows.append({
            'Variable':          var,
            'Recommended_Method': best_row['Method'],
            'Best_LL':           best_row['LogLikelihood_Mean'],
            'Best_Distribution': best_row['Best_Distribution'],
        })
    recommended_df = pd.DataFrame(rec_rows)

    # ── Visualisations ──
    print('\n  Génération des visualisations 3.5...')
    plot_quadrant_interpretability(comparison_df)
    plot_method_ranking_per_variable(comparison_df)
    _plot_loglikelihood_comparison(comparison_df, variables)

    for var in variables:
        if var in df_train_filtered.columns:
            data = df_train_filtered[var].dropna().values
            if len(data) >= MLE_MIN_N:
                _plot_overlay_methods(
                    data, var, bins_map,
                    mle_best_df, fitted_gmm_dict, kde_densities_dict,
                )

    # ── Exports CSV + rapport ──
    comparison_df.to_csv(  REPORTS_DIR / 'phase3_35_comparison_table.csv',    index=False)
    recommended_df.to_csv( REPORTS_DIR / 'phase3_35_recommended_methods.csv', index=False)

    # ── NEW P3-4 : Export phase3_decisions.csv for Phase 4 consumption ───────
    _anomalous  = {'sensor_16', 'sensor_19'}    # K=2 GMM → quasi-discrets
    _lognorm    = {'sensor_10', 'sensor_16'}    # MLE best_law = lognorm
    decisions_rows = []
    for _, row in recommended_df.iterrows():
        var         = row['Variable']
        best_law    = str(row.get('Best_Distribution', 'unknown'))
        n_comp      = int(gmm_best_df.loc[
                          gmm_best_df['Variable'] == var, 'K_optimal'
                      ].values[0]) if 'Variable' in gmm_best_df.columns and \
                      var in gmm_best_df['Variable'].values else 1
        is_anomalous  = var in _anomalous
        is_lognormal  = (var in _lognorm) or ('lognorm' in best_law.lower())
        decisions_rows.append({
            'variable':           var,
            'best_method':        row['Recommended_Method'],
            'best_law':           best_law,
            'n_components':       n_comp,
            'is_anomalous':       is_anomalous,
            'is_lognormal':       is_lognormal,
            'suggested_transform': 'log' if is_lognormal else 'none',
        })
    decisions_df = pd.DataFrame(decisions_rows)
    decisions_path = REPORTS_DIR / 'phase3_decisions.csv'
    decisions_df.to_csv(decisions_path, index=False, encoding='utf-8-sig')
    print(f'\n  [P3-4] Décisions Phase 4 exportées : {decisions_path}')
    print(f'         Anomalous: {sorted(_anomalous)} | Lognormal: {sorted(_lognorm)}')
    # ── END P3-4 ─────────────────────────────────────────────────────────────

    export_comparison_report(
        comparison_df, recommended_df, sensors_keep,
        gmm_best_df, kde_best_df, mle_best_df, report_bins,
    )

    print(f'\n  [3.5] Table comparative : {len(comparison_df)} lignes '
          f'({len(variables)} variables × 4 méthodes)')
    print(f'  Recommandations → {REPORTS_DIR / "phase3_35_recommended_methods.csv"}')

    # Résumé console
    print('\n  MÉTHODES RECOMMANDÉES PAR VARIABLE :')
    print(f'  {"Variable":<14} {"Méthode":<12} {"LL moyen":<12}')
    print('  ' + '-' * 42)
    for _, row in recommended_df.iterrows():
        ll_s = f'{row["Best_LL"]:.2f}' if not pd.isna(row['Best_LL']) else 'N/A'
        print(f'  {row["Variable"]:<14} {row["Recommended_Method"]:<12} {ll_s:<12}')

    return comparison_df, recommended_df


# =============================================================================
# MAIN — ORCHESTRATION COMPLÈTE
# =============================================================================

def main() -> None:
    """
    Pipeline Estimation de la FDP.

    load_dataset → compute_RUL → filter_constant_sensors →
    KMeans K=6 (régimes) → compute_window_features W=30 →
    3.1 → 3.2 → 3.3 → 3.4 → 3.5
    """
    print('\n' + '█' * 80)
    print('  SAMP : Estimation de la Fonction de Densité de Probabilité')
    print('  Dataset : NASA C-MAPSS FD004')
    print('█' * 80)

    _setup_dirs()

    # ── Read Phase 2 handoff for shared constants ─────────────────
    import json as _json
    _p2_handoff_path = REPORTS_DIR / 'phase2_handoff.json'
    _p2_handoff: Dict = {}
    if _p2_handoff_path.exists():
        with open(_p2_handoff_path, 'r', encoding='utf-8') as _f:
            _p2_handoff = _json.load(_f)
        print(f'\n[OK] Handoff Phase 2 chargé : {_p2_handoff_path}')
        # Override global constants with Phase 2 validated values
        global WINDOW_SIZE, RUL_THRESHOLD, K_MEANS_REGIMES
        WINDOW_SIZE     = _p2_handoff.get('window_size',    WINDOW_SIZE)
        RUL_THRESHOLD   = _p2_handoff.get('rul_threshold',  RUL_THRESHOLD)
        K_MEANS_REGIMES = _p2_handoff.get('n_regimes',      K_MEANS_REGIMES)
        print(f'     W={WINDOW_SIZE} | RUL_seuil={RUL_THRESHOLD} | K_régimes={K_MEANS_REGIMES}')
    else:
        print(f'\n[WARN] phase2_handoff.json absent : constantes par défaut conservées.')
        print(f'       (Exécutez phase2_preprocessing_features.py en premier)')
    # ── END ─────────────────────────────────────────────────────────────

    # ── Chargement unique des données ──
    train_path = str(DATA_DIR / 'train_FD004.txt')
    test_path  = str(DATA_DIR / 'test_FD004.txt')
    rul_path   = str(DATA_DIR / 'RUL_FD004.txt')

    df_train_raw, df_test_raw, rul_values = load_dataset(train_path, test_path, rul_path)

    # Calcul RUL
    df_train = compute_RUL(df_train_raw)

    # Filtrage des capteurs constants
    sensors_keep, sensors_drop, _ = filter_constant_sensors(df_train)
    df_train_filtered = df_train.drop(columns=sensors_drop, errors='ignore')

    # KMeans K=6 — régimes opératoires
    print(f'\n[INFO] Attribution des régimes KMeans K={K_MEANS_REGIMES} ...')
    try:
        regime_labels = _fit_kmeans_regimes(df_train_filtered)
        df_train_filtered = df_train_filtered.copy()
        df_train_filtered['regime'] = regime_labels
        regime_counts = dict(zip(*np.unique(regime_labels, return_counts=True)))
        print(f'  Distribution régimes : {regime_counts}')
    except Exception as exc:
        print(f'  [WARN] Clustering régimes échoué : {exc} ; regime=0 appliqué.')
        df_train_filtered['regime'] = 0

    # Features W=30
    print(f'\n[INFO] Calcul features W={WINDOW_SIZE} ...')
    try:
        df_train_feat = compute_window_features(df_train_filtered, sensors_keep, WINDOW_SIZE)
        print(f'  df_train_feat : {df_train_feat.shape}')
    except Exception as exc:
        print(f'  [WARN] compute_window_features échoué : {exc} ; utilisation du dataset brut.')
        df_train_feat = df_train_filtered.copy()

    # ── Initialisation des artefacts intermédiaires ──
    bins_map        = {}
    report_bins     = pd.DataFrame()
    report_sensors  = pd.DataFrame()
    report_rul      = pd.DataFrame()
    mle_summary_df  = pd.DataFrame()
    mle_best_df     = pd.DataFrame()
    gmm_all_df      = pd.DataFrame()
    gmm_best_df     = pd.DataFrame()
    fitted_gmm_dict = {}
    kde_summary_df  = pd.DataFrame()
    kde_best_df     = pd.DataFrame()
    kde_densities_dict = {}

    # ── 3.1 ──
    if RUN_SECTIONS.get('3.1_histogramme', True):
        bins_map, report_bins, report_sensors, report_rul = \
            section_31_histogrammes(df_train_filtered, df_train_feat, sensors_keep)
    else:
        print('\n[SKIP] 3.1 : bins_map minimal calculé...')
        for var in sensors_keep + ['RUL']:
            data = df_train_filtered[var].dropna().values \
                   if var in df_train_filtered.columns else np.array([])
            if len(data) >= MLE_MIN_N:
                k_opt, rule = _optimal_bins(data)
                bins_map[var] = {
                    'sturges': _sturges_bins(len(data)),
                    'scott':   _scott_bins(data),
                    'fd':      _fd_bins(data),
                    'optimal': k_opt,
                    'k_opt':   k_opt,
                    'rule':    rule,
                }

    # ── NEW P3-2 : Section 3.1b — Density on Phase 2 engineered features ─────
    if RUN_SECTIONS.get('3.1_histogramme', True):
        _p2_feat_path = _p2_handoff.get(
            'train_features_file',
            str(REPORTS_DIR / 'phase2_25_train_features.csv')
        )
        if os.path.exists(_p2_feat_path):
            print('\n' + '─' * 70)
            print('  3.1b : Analyse des distributions des features ingéniérées (Phase 2)')
            print('─' * 70)
            df_feat_p2 = pd.read_csv(_p2_feat_path)
            # Select 4 pivot engineered feature families for analysis
            pivot_sensors = ['sensor_2', 'sensor_11', 'sensor_14']
            feat_types    = ['rms', 'entropy', 'p2p', 'crest', 'clearance']
            pivot_cols    = [f'{s}_{t}' for s in pivot_sensors
                             for t in feat_types if f'{s}_{t}' in df_feat_p2.columns]
            if 'RUL' in df_feat_p2.columns:
                pivot_cols += ['RUL']

            from scipy.stats import skew, kurtosis, gaussian_kde as _gkde
            FEAT_LBL = {'rms': 'RMS', 'entropy': 'Entropie', 'p2p': 'Peak-to-Peak',
                        'crest': 'Crest Factor', 'clearance': 'Clearance'}

            def _feat_title(col: str) -> str:
                for suff, lbl in FEAT_LBL.items():
                    if col.endswith('_' + suff):
                        return f'{col[:-(len(suff) + 1)]} ({lbl})'
                return col

            valid_cols = [c for c in pivot_cols
                          if df_feat_p2[c].dropna().shape[0] >= 10]

            # Une image par lot de 4 features : histogramme + KDE + skew/kurtosis.
            for part, group in enumerate(chunk_list(valid_cols, 4), start=1):
                n     = len(group)
                ncols = 2 if n > 1 else 1
                nrows = int(np.ceil(n / ncols))
                fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.6 * nrows),
                                         squeeze=False, constrained_layout=True)
                axes = axes.reshape(-1)
                fig.suptitle('Distributions des features de fenêtre (W=30)',
                             fontsize=16, fontweight='bold')
                for i, feat in enumerate(group):
                    data = df_feat_p2[feat].dropna().values
                    ax   = axes[i]
                    ax.hist(data, bins='scott', density=True, color=PALETTE['histogram'],
                            alpha=0.6, edgecolor='white', linewidth=0.3)
                    try:
                        kde_vals = _gkde(data)
                        xr = np.linspace(data.min(), data.max(), 300)
                        ax.plot(xr, kde_vals(xr), color=PALETTE['kde'], lw=2, label='KDE')
                    except Exception:
                        pass
                    ax.axvline(np.mean(data), color=PALETTE['danger'], ls='--',
                               lw=1.5, label='Moyenne')
                    sk, ku = skew(data), kurtosis(data)
                    ax.text(0.97, 0.85, f'skew = {sk:.2f}\nkurt = {ku:.2f}',
                            transform=ax.transAxes, ha='right', va='top', fontsize=11,
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75))
                    ax.set_title(_feat_title(feat))
                    ax.set_xlabel('Valeur')
                    ax.set_ylabel('Densité')
                    ax.legend(framealpha=0.85)
                for j in range(n, len(axes)):
                    axes[j].set_visible(False)
                _path = str(FIGURES_DIR / f'phase3_31b_engineered_{part}.png')
                fig.savefig(_path, dpi=DPI, bbox_inches='tight', facecolor='white')
                plt.close(fig)
                print(f'  [OK] Figure sauvegardée : {_path}')

            stats_rows = []
            for feat in valid_cols:
                data   = df_feat_p2[feat].dropna().values
                sk, ku = skew(data), kurtosis(data)
                stats_rows.append({
                    'feature':  feat,
                    'n':        len(data),
                    'mean':     float(np.mean(data)),
                    'std':      float(np.std(data)),
                    'min':      float(np.min(data)),
                    'max':      float(np.max(data)),
                    'skewness': float(sk),
                    'kurtosis': float(ku),
                    'cv_pct':   float(np.std(data) / np.mean(data) * 100)
                                if np.mean(data) != 0 else float('nan'),
                })

            if stats_rows:
                df_stats_31b = pd.DataFrame(stats_rows)
                stats_path   = str(REPORTS_DIR / 'phase3_31b_engineered_features_stats.csv')
                df_stats_31b.to_csv(stats_path, index=False, encoding='utf-8-sig')
                print(f'  [OK] Stats exportées   : {stats_path}  ({len(stats_rows)} features analysées)')
        else:
            print(f'\n[WARN] phase2_25_train_features.csv absent : section 3.1b ignorée.')
            print(f'       (Exécutez phase2_preprocessing_features.py en premier)')
    # ── END P3-2 ─────────────────────────────────────────────────────────────

    # ── 3.2 ──
    if RUN_SECTIONS.get('3.2_mle', True):
        mle_summary_df, mle_best_df = \
            section_32_parametric_mle(df_train_filtered, sensors_keep, bins_map)
    else:
        print('\n[SKIP] 3.2 : MLE Paramétrique (RUN_SECTIONS désactivé)')

    # ── 3.3 ──
    if RUN_SECTIONS.get('3.3_gmm', True):
        gmm_all_df, gmm_best_df, fitted_gmm_dict = \
            section_33_gmm(df_train_filtered, sensors_keep)
    else:
        print('\n[SKIP] 3.3 : GMM (RUN_SECTIONS désactivé)')

    # ── 3.4 ──
    if RUN_SECTIONS.get('3.4_kde', True):
        kde_summary_df, kde_best_df, kde_densities_dict = \
            section_34_kde(df_train_filtered, sensors_keep)
    else:
        print('\n[SKIP] 3.4 : KDE (RUN_SECTIONS désactivé)')

    # ── 3.5 ──
    comparison_df  = pd.DataFrame()
    recommended_df = pd.DataFrame()
    if RUN_SECTIONS.get('3.5_comparaison', True):
        comparison_df, recommended_df = section_35_compare_four_methods(
            df_train_filtered = df_train_filtered,
            sensors_keep      = sensors_keep,
            bins_map          = bins_map,
            mle_best_df       = mle_best_df,
            gmm_best_df       = gmm_best_df,
            kde_best_df       = kde_best_df,
            fitted_gmm_dict   = fitted_gmm_dict,
            kde_densities_dict = kde_densities_dict,
            report_bins       = report_bins,
        )
    else:
        print('\n[SKIP] 3.5 : Comparaison (RUN_SECTIONS désactivé)')

    # ── Résumé final ──
    n_figs = len(list(FIGURES_DIR.glob('phase3_*.png')))
    n_rpts = len(list(REPORTS_DIR.glob('phase3_*.csv'))) + \
             len(list(REPORTS_DIR.glob('phase3_*.txt')))

    top_method = 'N/A'
    if not comparison_df.empty:
        best_mask = comparison_df['Rank_per_variable'] == 1
        if best_mask.any():
            top_method = comparison_df[best_mask]['Method'].value_counts().idxmax()

    print(f"""
{'█' * 80}
  RÉSUMÉ FINAL COMPLÉTÉ
{'█' * 80}

  ┌───────────────────────────────────────────────────────────────────────────┐
  │  3.1 HISTOGRAMME    {len(bins_map):3d} variables  |  règles Sturges/Scott/FD          │
  │  3.2 MLE            {len(mle_best_df):3d} variables  |  6 lois | KS + AD(2.492) + Chi²  │
  │  3.3 GMM            {len(gmm_best_df):3d} variables  |  K=1..{K_RANGE_GLOBAL.stop-1} | sélection BIC           │
  │  3.4 KDE            {len(kde_best_df):3d} variables  |  4 noyaux | Scott/Silverman/ISJ  │
  │  3.5 COMPARAISON    4 méthodes × {len(sensors_keep)+1:2d} variables                       │
  │  OUTPUTS             {n_figs:3d} figures PNG | {n_rpts:3d} rapports CSV/TXT              │
  │  Méthode dominante   {top_method:<55}│
  └───────────────────────────────────────────────────────────────────────────┘
""")

    print('[NEXT] Phase 4 : phase4_modeling_comparison.py')

    # ── Export phase3_handoff.json for Phase 4 consumption ────────
    import json as _json_p3
    _anomalous_sensors = ['sensor_16', 'sensor_19']
    _lognorm_sensors   = ['sensor_10', 'sensor_16']
    _dominant_method   = top_method if top_method != 'N/A' else 'mle'
    _gmm_k_dominant    = 6   # confirmed from phase3_33_gmm_best.csv

    p3_handoff = {
        'decisions_file':            str(REPORTS_DIR / 'phase3_decisions.csv'),
        'anomalous_sensors':         _anomalous_sensors,
        'lognormal_sensors':         _lognorm_sensors,
        'dominant_method':           _dominant_method,
        'gmm_k_dominant':            _gmm_k_dominant,
        'engineered_features_analyzed': True,
        'n_variables_analyzed':      len(sensors_keep) + 1,
        'kde_best_file':             str(REPORTS_DIR / 'phase3_34_kde_best.csv'),
        'mle_best_file':             str(REPORTS_DIR / 'phase3_32_mle_best.csv'),
        'gmm_best_file':             str(REPORTS_DIR / 'phase3_33_gmm_best.csv'),
        'recommended_file':          str(REPORTS_DIR / 'phase3_35_recommended_methods.csv'),
    }

    handoff_path_p3 = REPORTS_DIR / 'phase3_handoff.json'
    with open(handoff_path_p3, 'w', encoding='utf-8') as _f3:
        _json_p3.dump(p3_handoff, _f3, indent=2, ensure_ascii=False)
    print(f'\n[OK] Handoff Phase 3 exporté : {handoff_path_p3}')
    print(f'     Anomalous: {_anomalous_sensors} | Lognormal: {_lognorm_sensors}')
    print(f'     Méthode dominante: {_dominant_method} | GMM K*: {_gmm_k_dominant}')
    # ── END ─────────────────────────────────────────────────────────────


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == '__main__':
    main()


# =============================================================================
# FIN DE phase3_density_estimation.py
# =============================================================================
