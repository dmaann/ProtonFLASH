"""
Advanced Markus Chamber — k_s Analysis
=======================================
Calcule et trace le facteur de correction de recombinaison k_s en fonction
du débit de dose pour une chambre d'ionisation Advanced Markus, à partir de
mesures de Gain (Q/Q_IC) à plusieurs tensions de polarisation.

Méthode :
    1/Gain est ajusté en fonction de 1/U par un modèle ODR dépendant du débit :
        - 3 Gy/s        → fit linéaire         : a + b/U
        - 30 Gy/s       → fit quadratique       : a/U² + b/U + c
        - 150/300/400 Gy/s → fit quadratique sans terme linéaire : a + c/U²
    k_s(U) = (1/Gain)(U) / (1/Gain)(U→∞)  = Inv_Gain_fit(U) / Q_sat

Incertitudes :
    Paramètres du fit via ODR (prend en compte σ_U et σ_Gain).
    Incertitudes des paramètres estimées par polyfit OLS (résidus réels),
    car scipy ODR retourne sd_beta=0 quand res_var≈0 (mesures très reproductibles).
    Propagation analytique exacte sur k_s (sans double-comptage des paramètres partagés).

Auteur      : [Votre Nom]
Affiliation : [Votre laboratoire]
Date        : 2025-09-11
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.odr import ODR, Model, RealData

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
# Dossier de sortie des figures : même dossier que ce script
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Incertitude sur la tension de polarisation (V)
VOLTAGE_UNCERTAINTY_V = 3

# Points de tension exclus du fit (ex. : 400 V retiré pour cette analyse)
EXCLUDE_VOLTAGES_V = {400}

# Modèle de fit assigné à chaque débit (Gy/s)
#   "linear"     : a + b*x          (x = 1/U)
#   "quadratic"  : a*x² + b*x + c
#   "quad_nolin" : a + c*x²
FIT_MODEL_BY_RATE = {
    3:   "linear",
    30:  "quadratic",
    150: "quad_nolin",
    300: "quad_nolin",
    400: "quad_nolin",
}

# Colonnes de données selon le type de détecteur
DETECTOR_COLUMNS = {
    "IC": {"gain": "Gain_IC Q/Q_IC", "inv_gain": "1/Gain_IC"},
    "FC": {"gain": "Gain Q/Q_F",     "inv_gain": "1/Gain_F"},
}


# ── DATA PROCESSING ───────────────────────────────────────────────────────────

def process_data(df: pd.DataFrame, detector_type: str) -> pd.DataFrame:
    """Groupe les données brutes par (débit, tension) et calcule les statistiques.

    Pour chaque combinaison (Rate, Tension), calcule la moyenne et l'écart-type
    du Gain, ainsi que les colonnes 1/U et leurs incertitudes associées.

    Args:
        df: DataFrame brut issu du fichier Excel.
        detector_type: 'IC' ou 'FC'.

    Returns:
        DataFrame groupé avec colonnes :
            Moyenne_Gain_{detector_type}, Ecart_type_Gain_{detector_type},
            Ecart_type_Tension, 1/U, Ecart_type_1/U, 1/U², Ecart_type_1/U².
    """
    cols = DETECTOR_COLUMNS[detector_type]
    gain_col = cols["gain"]
    inv_gain_col = cols["inv_gain"]

    df_filtered = df[~df["Tension U (V)"].isin(EXCLUDE_VOLTAGES_V)][
        ["Rate (Gy/s)", "Tension U (V)", gain_col, inv_gain_col]
    ]

    grouped = df_filtered.groupby(["Rate (Gy/s)", "Tension U (V)"]).agg(
        **{
            f"Moyenne_Gain_{detector_type}":        (gain_col, "mean"),
            f"Ecart_type_Gain_{detector_type}":     (gain_col, "std"),
            f"Moyenne_1_sur_Gain_{detector_type}":  (inv_gain_col, "mean"),
            f"Ecart_type_1_sur_Gain_{detector_type}": (inv_gain_col, "std"),
        }
    ).reset_index()

    u = grouped["Tension U (V)"]
    grouped["Ecart_type_Tension"] = VOLTAGE_UNCERTAINTY_V
    grouped["1/U"]           = 1.0 / u
    grouped["Ecart_type_1/U"]  = VOLTAGE_UNCERTAINTY_V / u**2
    grouped["1/U²"]          = 1.0 / u**2
    grouped["Ecart_type_1/U²"] = 2.0 * VOLTAGE_UNCERTAINTY_V / u**3

    return grouped


# ── FIT UTILITIES ─────────────────────────────────────────────────────────────

def _inv_gain_columns(d: pd.DataFrame, gcol: str, gerr: str) -> pd.DataFrame:
    """Ajoute les colonnes Inv_Gain, Inv_U et leurs incertitudes au sous-DataFrame.

    Args:
        d: Sous-DataFrame pour un débit donné.
        gcol: Nom de la colonne Moyenne_Gain.
        gerr: Nom de la colonne Ecart_type_Gain.

    Returns:
        DataFrame enrichi des colonnes Inv_Gain, Err_Inv_Gain, Inv_U, Err_Inv_U.
    """
    d = d.copy()
    d["Inv_Gain"]     = 1.0 / d[gcol]
    d["Inv_U"]        = 1.0 / d["Tension U (V)"]
    d["Err_Inv_Gain"] = d[gerr] / d[gcol]**2
    d["Err_Inv_U"]    = d["Ecart_type_Tension"] / d["Tension U (V)"]**2
    return d


def _odr_fit(model_func, xdata, ydata, xerrdata, yerrdata, beta0):
    """Lance un fit ODR et retourne l'objet Output.

    Args:
        model_func: Fonction de modèle ODR, signature f(B, x).
        xdata, ydata: Données.
        xerrdata, yerrdata: Incertitudes.
        beta0: Paramètres initiaux.

    Returns:
        scipy.odr.Output
    """
    model   = Model(model_func)
    data    = RealData(xdata, ydata, sx=xerrdata, sy=yerrdata)
    odr_obj = ODR(data, model, beta0=beta0)
    return odr_obj.run()


def _polyfit_uncertainties(xdata, ydata, degree):
    """Retourne l'écart-type des coefficients polyfit via la matrice de covariance OLS.

    Utilisé comme estimateur robuste des incertitudes quand ODR retourne sd_beta=0
    (ce qui arrive quand res_var≈0, c.-à-d. mesures très reproductibles).
    Le résultat reflète la dispersion réelle des données autour du fit.

    Args:
        xdata, ydata: Données.
        degree: Degré du polynôme (1 ou 2).

    Returns:
        Array des écarts-types des coefficients, dans l'ordre polyfit
        (degré décroissant : [a_deg, ..., a_0]).
    """
    _, pcov = np.polyfit(xdata, ydata, degree, cov=True)
    return np.sqrt(np.diag(pcov))


def quad_func(B, x):
    """Modèle quadratique complet pour ODR : B[0]*x² + B[1]*x + B[2]."""
    return B[0] * x**2 + B[1] * x + B[2]


def fit_odr_quadratic(xdata, ydata, xerrdata, yerrdata):
    """Régression quadratique ODR : a*x² + b*x + c.

    Args:
        xdata, ydata: Données (arrays 1-D).
        xerrdata, yerrdata: Incertitudes sur x et y.

    Returns:
        tuple: ((a, b, c), (a_err, b_err, c_err), R²)
            Les incertitudes sont estimées par polyfit OLS.
    """
    beta0 = np.polyfit(xdata, ydata, 2)
    out   = _odr_fit(quad_func, xdata, ydata, xerrdata, yerrdata, beta0)
    a, b, c = out.beta

    a_err, b_err, c_err = _polyfit_uncertainties(xdata, ydata, degree=2)

    yfit  = quad_func(out.beta, xdata)
    ss_res = np.sum((ydata - yfit)**2)
    ss_tot = np.sum((ydata - np.mean(ydata))**2)
    r2    = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return (a, b, c), (a_err, b_err, c_err), r2


# ── PLOTTING ──────────────────────────────────────────────────────────────────

def plot_inverse_gain_vs_inverse_tension_mixed_fit(
    data: pd.DataFrame,
    detector_type: str,
    label: str = "",
    save_fig: bool = True,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """Trace 1/Gain vs 1/U pour tous les débits avec le fit ODR adapté à chaque débit.

    Modèles appliqués selon FIT_MODEL_BY_RATE :
        - linear     : a + b*x
        - quadratic  : a*x² + b*x + c
        - quad_nolin : a + c*x²

    Les équations de fit et le χ²_red sont annotés sur la figure.

    Args:
        data: DataFrame groupé produit par process_data().
        detector_type: 'IC' ou 'FC'.
        save_fig: Si True, sauvegarde en PDF dans output_dir.
        output_dir: Dossier de sortie pour les figures.
    """
    def _lin(B, x):      return B[0] + B[1] * x
    def _quad_nolin(B, x): return B[0] + B[1] * x**2

    gcol  = f"Moyenne_Gain_{detector_type}"
    gerr  = f"Ecart_type_Gain_{detector_type}"
    rates = sorted(data["Rate (Gy/s)"].unique())
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(rates)))

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.rcParams.update({"font.size": 18, "axes.labelweight": "bold"})

    for i, rate in enumerate(rates):
        model_type = FIT_MODEL_BY_RATE.get(rate)
        if model_type is None:
            continue

        d = _inv_gain_columns(data[data["Rate (Gy/s)"] == rate], gcol, gerr)
        x, y      = d["Inv_U"].values,       d["Inv_Gain"].values
        xerr, yerr = d["Err_Inv_U"].values,  d["Err_Inv_Gain"].values
        xr = np.linspace(0, max(x) * 1.1, 100)

        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            fmt="o", capsize=4, label=f"{rate} Gy/s", color=colors[i],
            markersize=8, elinewidth=2, markeredgecolor="black", markeredgewidth=1,
        )

        if model_type == "linear":
            p_init = np.polyfit(x, y, 1)
            out = _odr_fit(_lin, x, y, xerr, yerr, beta0=[p_init[1], p_init[0]])
            a, b = out.beta
            ax.plot(xr, _lin([a, b], xr), "-", color=colors[i], linewidth=3)
            eq = rf"$y = ({a:.2e}) + ({b:.2e})x$" + "\n" + rf"$\chi^2_{{\rm red}} = {out.res_var:.2f}$"

        elif model_type == "quadratic":
            (a, b, c), _, _ = fit_odr_quadratic(x, y, xerr, yerr)
            out = _odr_fit(quad_func, x, y, xerr, yerr, beta0=np.polyfit(x, y, 2))
            ax.plot(xr, quad_func([a, b, c], xr), "-", color=colors[i], linewidth=3)
            eq = rf"$y = ({a:.2e})x^2 + ({b:.2e})x + ({c:.2e})$" + "\n" + rf"$\chi^2_{{\rm red}} = {out.res_var:.2f}$"

        elif model_type == "quad_nolin":
            p_init = np.polyfit(x**2, y, 1)
            out = _odr_fit(_quad_nolin, x, y, xerr, yerr, beta0=[p_init[1], p_init[0]])
            a, c = out.beta
            ax.plot(xr, _quad_nolin([a, c], xr), "-.", color=colors[i], linewidth=3)
            eq = rf"$y = ({a:.2e}) + ({c:.2e})x^2$" + "\n" + rf"$\chi^2_{{\rm red}} = {out.res_var:.2f}$"

        ax.annotate(
            eq, xy=(0.21, 0.9 - i * 0.11), xycoords="axes fraction",
            fontsize=12, color=colors[i],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
        )

    ax.set_xlabel(r"$HV^{-1}\ (\mathrm{V}^{-1})$", fontsize=22, fontweight="bold")
    ax.set_ylabel(r"$\mathrm{Gain}^{-1}$",          fontsize=22, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.legend(
        title="Dose rate:", frameon=True, framealpha=0.9,
        edgecolor="gray", fancybox=False, fontsize=12, title_fontsize=18,
    )
    for axis in [ax.xaxis, ax.yaxis]:
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_scientific(False)
        axis.set_major_formatter(fmt)

    fig.tight_layout()
    if save_fig:
        prefix = f"{label}_" if label else ""
        path = os.path.join(output_dir, f"{prefix}Inverse_Gain_{detector_type}_vs_Inverse_Voltage_mixed_fit.pdf")
        fig.savefig(path, format="pdf", bbox_inches="tight")
        print(f"Figure sauvegardée : {path}")
    plt.close(fig)


def plot_k_s_mixed_fit(
    data: pd.DataFrame,
    detector_type: str,
    tension: float = 300,
    label: str = "",
    save_fig: bool = True,
    output_dir: str = OUTPUT_DIR,
) -> tuple:
    """Calcule et trace k_s à la tension donnée pour chaque débit de dose.

    k_s(U) = Inv_Gain_fit(U) / Q_sat
    où Q_sat = Inv_Gain extrapolé à U→∞ (ordonnée à l'origine du fit).

    Propagation des incertitudes (formule exacte, sans double-comptage) :
        - linear     : σ_ks = √[ (b·x/a²)²σ_a² + (x/a)²σ_b² ]
        - quadratic  : σ_ks = √[ (x²/c)²σ_a² + (x/c)²σ_b² + ((ax²+bx)/c²)²σ_c² ]
        - quad_nolin : σ_ks = √[ (c·x²/a²)²σ_a² + (x²/a)²σ_c² ]

    Imprime k_s ± σ_ks pour chaque débit, puis la moyenne pondérée globale.

    Args:
        data: DataFrame groupé produit par process_data().
        detector_type: 'IC' ou 'FC'.
        tension: Tension (V) à laquelle calculer k_s.
        save_fig: Si True, sauvegarde en PDF dans output_dir.
        output_dir: Dossier de sortie.

    Returns:
        (rate_list, ks_list, ks_err_list)
    """
    def _lin(B, x):        return B[0] + B[1] * x
    def _quad_nolin(B, x): return B[0] + B[1] * x**2

    gcol  = f"Moyenne_Gain_{detector_type}"
    gerr  = f"Ecart_type_Gain_{detector_type}"
    x_eval = 1.0 / tension          # point d'évaluation en 1/U

    rate_list, ks_list, ks_err_list = [], [], []

    for rate in sorted(data["Rate (Gy/s)"].unique()):
        model_type = FIT_MODEL_BY_RATE.get(rate)
        if model_type is None:
            continue

        d = _inv_gain_columns(data[data["Rate (Gy/s)"] == rate], gcol, gerr)
        xdata, ydata   = d["Inv_U"].values,      d["Inv_Gain"].values
        xerrdata, yerrdata = d["Err_Inv_U"].values, d["Err_Inv_Gain"].values

        # ── Fit ODR (paramètres) + polyfit OLS (incertitudes) ──────────────
        if model_type == "linear":
            p_init = np.polyfit(xdata, ydata, 1)
            out    = _odr_fit(_lin, xdata, ydata, xerrdata, yerrdata, beta0=[p_init[1], p_init[0]])
            a, b   = out.beta
            b_err, a_err = _polyfit_uncertainties(xdata, ydata, degree=1)  # polyfit: [slope, intercept]

            qsat      = a
            inv_gain  = _lin([a, b], x_eval)
            # σ_ks = √[ (b·x/a²)²σ_a² + (x/a)²σ_b² ]
            ks_err = np.sqrt((b * x_eval / a**2)**2 * a_err**2 + (x_eval / a)**2 * b_err**2)

        elif model_type == "quadratic":
            (a, b, c), (a_err, b_err, c_err), _ = fit_odr_quadratic(xdata, ydata, xerrdata, yerrdata)

            qsat     = c
            inv_gain = a * x_eval**2 + b * x_eval + c
            num      = a * x_eval**2 + b * x_eval   # numérateur sans c
            # σ_ks = √[ (x²/c)²σ_a² + (x/c)²σ_b² + ((ax²+bx)/c²)²σ_c² ]
            ks_err = np.sqrt(
                (x_eval**2 / c)**2 * a_err**2
                + (x_eval / c)**2 * b_err**2
                + (num / c**2)**2 * c_err**2
            )

        elif model_type == "quad_nolin":
            p_init = np.polyfit(xdata**2, ydata, 1)
            out    = _odr_fit(_quad_nolin, xdata, ydata, xerrdata, yerrdata, beta0=[p_init[1], p_init[0]])
            a, c   = out.beta
            c_err, a_err = _polyfit_uncertainties(xdata**2, ydata, degree=1)  # polyfit sur z=x²: [slope, intercept]

            qsat     = a
            inv_gain = _quad_nolin([a, c], x_eval)
            # σ_ks = √[ (c·x²/a²)²σ_a² + (x²/a)²σ_c² ]
            ks_err = np.sqrt(
                (c * x_eval**2 / a**2)**2 * a_err**2
                + (x_eval**2 / a)**2 * c_err**2
            )

        if qsat == 0 or np.isnan(qsat):
            continue

        ks = inv_gain / qsat
        rate_list.append(rate)
        ks_list.append(ks)
        ks_err_list.append(ks_err)

    # ── Tracé ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        rate_list, ks_list, yerr=ks_err_list,
        fmt="o", capsize=4, markersize=10,
        color="#0057b8", ecolor="#0057b8", elinewidth=2,
        markerfacecolor="#0057b8", markeredgecolor="white", markeredgewidth=2, alpha=0.85,
    )
    ax.set_xlabel("Dose rate (Gy/s)", fontsize=16)
    ax.set_ylabel(fr"$k_s({tension}\ \mathrm{{V}})$", fontsize=18)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save_fig:
        prefix = f"{label}_" if label else ""
        path = os.path.join(output_dir, f"{prefix}ks_{detector_type}_{tension}V.pdf")
        fig.savefig(path, format="pdf", bbox_inches="tight")
        print(f"Figure sauvegardée : {path}")
    plt.close(fig)

    # ── Résultats numériques ─────────────────────────────────────────────────
    print(f"\nk_s à {tension} V ({detector_type}) :")
    for r, ks, err in zip(rate_list, ks_list, ks_err_list):
        print(f"  {r:>4} Gy/s :  k_s = {ks:.4f} ± {err:.2e}")

    ks_arr, ks_err_arr = np.array(ks_list), np.array(ks_err_list)
    valid = (~np.isnan(ks_arr)) & (~np.isnan(ks_err_arr)) & (ks_err_arr > 0)
    if np.any(valid):
        weights     = 1.0 / ks_err_arr[valid]**2
        ks_mean     = np.sum(ks_arr[valid] * weights) / np.sum(weights)
        ks_mean_err = np.sqrt(1.0 / np.sum(weights))
        print(f"\n  Moyenne pondérée : k_s = {ks_mean:.4f} ± {ks_mean_err:.2e}")
    else:
        print("\n  Impossible de calculer la moyenne pondérée (valeurs invalides).")

    return rate_list, ks_list, ks_err_list


# ── MAIN ──────────────────────────────────────────────────────────────────────

# Définition des deux jeux de données à analyser
DATASETS = {
    "BP":   {"file": "BP_AM_Jaffe.xlsx",   "sheet": "5eme"},
    "SOBP": {"file": "SOBP_AM_jaffe.xlsx", "sheet": "7eme"},
}

if __name__ == "__main__":
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))

    for label, cfg in DATASETS.items():
        print("\n" + "=" * 60)
        print(f"Analyse : {label}  ({cfg['file']})")
        print("=" * 60)

        # Sous-dossier de sortie dédié à chaque dataset
        out_dir = os.path.join(DATA_DIR, label)
        os.makedirs(out_dir, exist_ok=True)

        df = pd.read_excel(
            os.path.join(DATA_DIR, cfg["file"]),
            sheet_name=cfg["sheet"],
            engine="openpyxl",
        )
        grouped_IC = process_data(df, "IC")

        # 1. Courbes 1/Gain vs 1/U avec fits mixtes
        plot_inverse_gain_vs_inverse_tension_mixed_fit(grouped_IC, "IC", label=label, output_dir=out_dir)

        # 2. k_s à 300 V
        print(f"\nk_s at 300 V — {label}")
        plot_k_s_mixed_fit(grouped_IC, "IC", tension=300, label=label, output_dir=out_dir)
