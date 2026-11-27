"""
¿Destruyó empleo la subida del salario mínimo de 2019 (+22 %)? Diferencias en
diferencias por intensidad con las 17 comunidades autónomas.

La subida fue igual en toda España, pero no muerde igual en todas partes:
900 € al mes pesan más donde los salarios son bajos. La intensidad de cada
comunidad es el índice de Kaitz, el SMI anual de 2019 dividido por el salario
mediano de 2018. Si la subida destruyó empleo, las comunidades más expuestas
deberían empeorar más que las demás a partir de 2019.

Las comunidades más expuestas (salarios bajos) ya venían recuperando empleo
más deprisa antes de la subida. Por eso la estimación principal compara cada
comunidad con su propia tendencia previa (2015–2018) y no solo con su nivel:
sin ese ajuste, la convergencia previa se confundiría con un efecto positivo.

    python smi/ine.py       # descarga el panel (ya incluido en el repositorio)
    python smi/smi_did.py   # estimaciones, figuras y smi/resultados.json
    python smi/smi_did.py --solo-figuras
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AQUI = Path(__file__).resolve().parent
FIGURAS = AQUI.parent / "figuras"
SALIDA = AQUI / "resultados.json"

# SMI mensual en 14 pagas (BOE). En 2021 subió a 965 € en septiembre.
SMI = {2015: 648.60, 2016: 655.20, 2017: 707.70, 2018: 735.90, 2019: 900.00, 2020: 950.00,
       2021: 950.00, 2022: 1000.00, 2023: 1080.00, 2024: 1134.00, 2025: 1184.00}
VARIABLES = {
    "empleo": "Tasa de empleo (%)",
    "paro": "Tasa de paro (%)",
    "paro_menores25": "Paro de menores de 25 años (%)",
}
DOSIS = 0.10       # los efectos se expresan por cada 10 puntos de Kaitz
B_BOOT = 9999
N_PERM = 5000
SEMILLA = 2019


# ---------------------------------------------------------------- datos

def cargar() -> pd.DataFrame:
    p = pd.read_csv(AQUI / "panel_ccaa.csv")
    base = p[p["anio"] == 2018].groupby("ccaa")[["salario_mediano", "salario_p10"]].first()
    kaitz = SMI[2019] * 14 / base["salario_mediano"]
    kaitz_p10 = SMI[2019] * 14 / base["salario_p10"]
    p["kaitz"] = p["ccaa"].map(kaitz)
    p["kaitz_p10"] = p["ccaa"].map(kaitz_p10)
    p["t"] = (p["anio"] - 2015) * 4 + p["trimestre"] - 1
    return p.sort_values(["ccaa", "t"]).reset_index(drop=True)


# ---------------------------------------------------------------- MCO con efectos fijos

def exposicion(d: pd.DataFrame, columna: str = "kaitz") -> np.ndarray:
    """Exposición de cada fila, centrada en la media de las comunidades."""
    return (d[columna] - d.groupby("ccaa")[columna].first().mean()).to_numpy()


def efectos_fijos(d: pd.DataFrame, tendencia: str | None = None, columna: str = "kaitz") -> np.ndarray:
    """
    Comunidad × trimestre del año (estacionalidad propia de cada comunidad) y periodo.
    tendencia="exposicion": tendencia lineal proporcional a la exposición.
    tendencia="comunidad": una tendencia lineal libre por comunidad.
    """
    partes = [pd.get_dummies(d["ccaa"] + "_" + d["trimestre"].astype(str), dtype=float),
              pd.get_dummies(d["t"], dtype=float)]
    tc = (d["t"] - d["t"].mean()).to_numpy()
    if tendencia == "exposicion":
        partes.append(pd.DataFrame({"tend": exposicion(d, columna) * tc}, index=d.index))
    elif tendencia == "comunidad":
        partes.append(pd.get_dummies(d["ccaa"], dtype=float).mul(tc, axis=0))
    return pd.concat(partes, axis=1).to_numpy()


def proyector(F: np.ndarray) -> tuple[np.ndarray, int]:
    """Matriz que quita los efectos fijos (Frisch-Waugh-Lovell) y su rango."""
    P = F @ np.linalg.pinv(F)
    return np.eye(len(F)) - P, int(np.linalg.matrix_rank(F))


def mco_cluster(y, X, M, rango, grupos):
    """MCO tras quitar efectos fijos, con varianza robusta por comunidad (CR1)."""
    Xt, yt = M @ X, M @ y
    XtX_inv = np.linalg.inv(Xt.T @ Xt)
    b = XtX_inv @ Xt.T @ yt
    e = yt - Xt @ b
    G = len(np.unique(grupos))
    n, k = len(y), rango + X.shape[1]
    carne = sum(np.outer(Xt[grupos == g].T @ e[grupos == g], Xt[grupos == g].T @ e[grupos == g])
                for g in np.unique(grupos))
    V = (G / (G - 1)) * ((n - 1) / (n - k)) * XtX_inv @ carne @ XtX_inv
    return b, V, G, (G / (G - 1)) * ((n - 1) / (n - k))


def bootstrap_wild(y, D, M, c, grupos, rng, B=B_BOOT):
    """
    Wild cluster bootstrap restringido (WCR) con pesos de Webb para un único
    regresor, recomendado con pocos clústeres (aquí 17). Devuelve una función
    que da el p-valor de H0: beta = beta0; el intervalo sale de invertirla.
    """
    ids, g_idx = np.unique(grupos, return_inverse=True)
    G = len(ids)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    W = webb[rng.integers(0, 6, size=(B, G))][:, g_idx]          # B × n
    Dt, yt = M @ D, M @ y
    DD = Dt @ Dt
    b_hat = Dt @ yt / DD
    S = np.zeros((G, len(y)))
    S[g_idx, np.arange(len(y))] = 1.0                             # suma por clúster

    e_hat = yt - b_hat * Dt
    se_obs = np.sqrt(c * ((S @ (Dt * e_hat)) ** 2).sum()) / DD

    # Bajo H0 los residuos restringidos son M(y - beta0 D) = yt - beta0 Dt.
    A = (W * yt) @ M.T                                            # M(yt ∘ w), B × n
    C = (W * Dt) @ M.T                                            # M(Dt ∘ w), B × n

    def p_valor(beta0):
        t0 = (b_hat - beta0) / se_obs
        E = A - beta0 * C                                         # residuos remuestreados ya proyectados
        num = (E @ Dt) / DD                                       # beta* - beta0
        e_star = E - num[:, None] * Dt
        scores = (e_star * Dt) @ S.T                              # B × G
        se = np.sqrt(c * (scores ** 2).sum(1)) / DD
        return float(np.mean(np.abs(num / se) >= abs(t0)))

    return b_hat, se_obs, p_valor


def intervalo_por_inversion(b, se, p_valor, nivel=0.05):
    rejilla = np.linspace(b - 5 * se, b + 5 * se, 201)
    dentro = [x for x in rejilla if p_valor(x) > nivel]
    return [float(min(dentro)), float(max(dentro))]


def permutacion(d, y, columna_exp, post, M, rng, tendencia=None, n=N_PERM):
    """Inferencia por aleatorización: reasigna la exposición entre comunidades."""
    ccaa = d["ccaa"].to_numpy()
    nombres = np.unique(ccaa)
    exp = d.groupby("ccaa")[columna_exp].first().reindex(nombres).to_numpy()
    exp = exp - exp.mean()
    pos = np.searchsorted(nombres, ccaa)
    yt = M @ y
    tc = (d["t"] - d["t"].mean()).to_numpy()
    if tendencia == "exposicion":
        M0, _ = proyector(efectos_fijos(d, None))
        y0 = M0 @ y

    def beta(e):
        D = e[pos] * post
        if tendencia == "exposicion":
            Z = M0 @ (e[pos] * tc)                                # tendencia con esta exposición
            def Mz(v):
                return v - Z * (Z @ v) / (Z @ Z)
            Dt, yy = Mz(M0 @ D), Mz(y0)
        else:
            Dt, yy = M @ D, yt
        return Dt @ yy / (Dt @ Dt)

    obs = beta(exp)
    nulos = np.array([beta(rng.permutation(exp)) for _ in range(n)])
    return float(obs), float(np.mean(np.abs(nulos) >= abs(obs))), nulos


# ---------------------------------------------------------------- estimaciones

def estimar(d, var, columna_exp="kaitz", post_desde=2019, tendencia="exposicion", rng=None, completo=True):
    y = d[var].to_numpy(float)
    post = (d["anio"] >= post_desde).to_numpy(float)
    D = exposicion(d, columna_exp) * post
    M, rango = proyector(efectos_fijos(d, tendencia, columna_exp))
    grupos = d["ccaa"].to_numpy()
    b, V, G, c = mco_cluster(y, D[:, None], M, rango, grupos)
    se = float(np.sqrt(V[0, 0]))
    out = {
        "efecto": float(b[0]) * DOSIS,
        "ee_cr1": se * DOSIS,
        "ic95_cr1": [(float(b[0]) + s * stats.t.ppf(0.975, G - 1) * se) * DOSIS for s in (-1, 1)],
        "n": len(y), "comunidades": G,
    }
    if completo:
        b_w, se_w, p_valor = bootstrap_wild(y, D, M, c, grupos, rng)
        out["p_wild"] = p_valor(0.0)
        out["ic95_wild"] = [x * DOSIS for x in intervalo_por_inversion(b_w, se_w, p_valor)]
        # En la permutación, la tendencia por exposición se recalcula con la exposición permutada.
        _, out["p_permutacion"], _ = permutacion(d, y, columna_exp, post, M, rng, tendencia)
    return out


def estudio_de_eventos(d, var):
    """
    Coeficiente por año de la exposición, con 2018 como referencia, sin imponer
    tendencias. Devuelve también la tendencia previa (recta ajustada a 2015–2018)
    para ver qué habría pasado si las comunidades hubieran seguido igual.
    """
    anios = sorted(a for a in d["anio"].unique() if a != 2018)
    exp = exposicion(d)
    X = np.column_stack([exp * (d["anio"] == a).to_numpy(float) for a in anios])
    M, rango = proyector(efectos_fijos(d))
    b, V, G, _ = mco_cluster(d[var].to_numpy(float), X, M, rango, d["ccaa"].to_numpy())
    tcrit = stats.t.ppf(0.975, G - 1)
    filas = [{"anio": a, "coef": b[i] * DOSIS, "lo": (b[i] - tcrit * np.sqrt(V[i, i])) * DOSIS,
              "hi": (b[i] + tcrit * np.sqrt(V[i, i])) * DOSIS} for i, a in enumerate(anios)]
    filas.append({"anio": 2018, "coef": 0.0, "lo": 0.0, "hi": 0.0})
    ev = pd.DataFrame(filas).sort_values("anio").reset_index(drop=True)
    pre = ev[ev["anio"] <= 2018]
    pendiente, corte = np.polyfit(pre["anio"], pre["coef"], 1)
    ev["tendencia_previa"] = corte + pendiente * ev["anio"]
    return ev


def efectos_anuales(d, var):
    """Desviación de cada año posterior a 2018 respecto a la tendencia previa por exposición."""
    anios = sorted(a for a in d["anio"].unique() if a >= 2019)
    X = np.column_stack([exposicion(d) * (d["anio"] == a).to_numpy(float) for a in anios])
    M, rango = proyector(efectos_fijos(d, "exposicion"))
    b, V, G, _ = mco_cluster(d[var].to_numpy(float), X, M, rango, d["ccaa"].to_numpy())
    tcrit = stats.t.ppf(0.975, G - 1)
    return [{"anio": int(a), "efecto": float(b[i]) * DOSIS,
             "ic95_cr1": [float(b[i] + s * tcrit * np.sqrt(V[i, i])) * DOSIS for s in (-1, 1)]}
            for i, a in enumerate(anios)]


# ---------------------------------------------------------------- figuras

TINTA, GRIS, AZUL, OCRE = "#1f2430", "#8a8f99", "#2f6f9f", "#c98a2b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRIS, "figure.dpi": 150,
})


def fig_exposicion(d, ruta):
    k = d.groupby("ccaa")["kaitz"].first().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colores = plt.cm.YlOrBr(np.interp(k.values, [k.min(), k.max()], [0.35, 0.85]))
    ax.barh(k.index, k.values * 100, color=colores, height=0.7)
    for i, v in enumerate(k.values):
        ax.text(v * 100 + 0.6, i, f"{v * 100:.0f}", va="center", fontsize=8.5, color=TINTA)
    ax.set_xlim(40, 78)
    ax.set_xlabel("SMI anual de 2019 sobre el salario mediano de 2018 (%)")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def fig_eventos(eventos, ruta):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharex=True)
    for ax, (var, titulo) in zip(axes, VARIABLES.items()):
        e = eventos[var]
        ax.axvspan(2019.5, 2021.5, color=GRIS, alpha=0.15, lw=0)
        ax.axvline(2018.5, color=GRIS, lw=0.9, ls=":")
        ax.axhline(0, color=TINTA, lw=0.8)
        ax.plot(e["anio"], e["tendencia_previa"], color=OCRE, lw=1.3, ls=(0, (4, 3)), label="Tendencia 2015–2018 prolongada")
        ax.fill_between(e["anio"], e["lo"], e["hi"], color=AZUL, alpha=0.18, lw=0)
        ax.plot(e["anio"], e["coef"], "o-", color=AZUL, ms=3.5, lw=1.4, label="Diferencia anual frente a 2018 (IC 95 %)")
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_xticks([2015, 2017, 2019, 2021, 2023, 2025])
    axes[0].set_ylabel("Puntos porcentuales por cada\n10 puntos de Kaitz")
    axes[0].text(2020.5, axes[0].get_ylim()[1], "covid", ha="center", va="top", fontsize=8, color=GRIS)
    asas, etiquetas = axes[0].get_legend_handles_labels()
    fig.legend(asas, etiquetas, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ruta)
    plt.close(fig)


# ---------------------------------------------------------------- principal

def figuras(p, res):
    FIGURAS.mkdir(exist_ok=True)
    fig_exposicion(p, FIGURAS / "smi_exposicion.png")
    fig_eventos({v: pd.DataFrame(res["eventos"][v]) for v in VARIABLES}, FIGURAS / "smi_eventos.png")


def main():
    rng = np.random.default_rng(SEMILLA)
    p = cargar()
    if "--solo-figuras" in sys.argv:
        figuras(p, json.loads(SALIDA.read_text(encoding="utf-8")))
        return
    principal = p[p["anio"].between(2015, 2019)].reset_index(drop=True)
    sin_turismo = principal[~principal["ccaa"].isin(["Baleares", "Canarias"])].reset_index(drop=True)
    sin_covid = p[~p["anio"].isin([2020, 2021])].reset_index(drop=True)

    res = {"kaitz": p.groupby("ccaa")["kaitz"].first().round(4).to_dict(), "dosis": DOSIS,
           "principal": {}, "robustez": {}, "efectos_anuales": {}, "eventos": {}}
    for var in VARIABLES:
        print(f"· {var}")
        res["principal"][var] = estimar(principal, var, rng=rng)
        res["robustez"][var] = {
            "sin_tendencia": estimar(principal, var, tendencia=None, rng=rng),
            "tendencia_libre_por_comunidad": estimar(principal, var, tendencia="comunidad", rng=rng),
            "kaitz_sobre_p10": estimar(principal, var, columna_exp="kaitz_p10", rng=rng),
            "sin_baleares_ni_canarias": estimar(sin_turismo, var, rng=rng),
        }
        res["efectos_anuales"][var] = efectos_anuales(sin_covid, var)
        res["eventos"][var] = estudio_de_eventos(p, var).round(4).to_dict("records")

    SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    figuras(p, res)

    print("\nEfecto de 10 puntos más de Kaitz en 2019, frente a la tendencia previa:")
    for var, r in res["principal"].items():
        print(f"  {var:>15}: {r['efecto']:+.2f} pp  IC95 wild [{r['ic95_wild'][0]:+.2f}, {r['ic95_wild'][1]:+.2f}]"
              f"  p wild {r['p_wild']:.2f}  p perm {r['p_permutacion']:.2f}")


if __name__ == "__main__":
    main()
