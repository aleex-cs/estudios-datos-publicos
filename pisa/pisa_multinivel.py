"""
¿Cuánto de la nota de matemáticas en PISA 2022 depende del centro y cuánto
de la comunidad autónoma? Modelo bayesiano jerárquico de tres niveles
(alumno, centro, comunidad) con los diez valores plausibles.

Uso:
    python pisa/pisa_multinivel.py            # análisis completo (10 PV)
    python pisa/pisa_multinivel.py --rapido   # 2 PV y menos muestras, para probar

Salidas: figuras en figuras/ y resultados numéricos en pisa/resultados.json.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import nutpie

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "pisa_espana_completo.parquet"
URL_DATOS = "https://data.pisa.victoriano.me/pisa_espana_2000_2025_estudiantes_todas_las_columnas.parquet"
FIGURAS = RAIZ / "figuras"
SALIDA = Path(__file__).resolve().parent / "resultados.json"

ANIO = 2022
N_PV = 10
N_REP = 80          # réplicas BRR
FAY = 0.5           # factor de Fay de PISA
ESCALA = 100.0      # el modelo trabaja en centenas de puntos

# Etiquetas de REGION según el diccionario de PISA 2022 (no siguen el orden del INE).
REGIONES = {
    72401: "Andalucía", 72402: "Aragón", 72403: "Asturias", 72404: "Baleares",
    72405: "Canarias", 72406: "Cantabria", 72407: "Castilla y León",
    72408: "Castilla-La Mancha", 72409: "Cataluña", 72410: "Extremadura",
    72411: "Galicia", 72412: "La Rioja", 72413: "Madrid", 72414: "Murcia",
    72415: "Navarra", 72416: "País Vasco", 72417: "C. Valenciana",
    72418: "Ceuta", 72419: "Melilla",
}

PV = [f"PV{k}MATH" for k in range(1, N_PV + 1)]
REPS = [f"W_FSTURWT{r}" for r in range(1, N_REP + 1)]


# ---------------------------------------------------------------- datos

def descargar_si_falta() -> None:
    if DATOS.exists():
        return
    DATOS.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {URL_DATOS} (~160 MB)...")
    urllib.request.urlretrieve(URL_DATOS, DATOS)


def cargar() -> tuple[pd.DataFrame, dict]:
    """Alumnos de España en PISA 2022 con los códigos de no respuesta ya limpios."""
    descargar_si_falta()
    cols = ["pisa_year", "REGION", "CNTSCHID", "ESCS", "ST004D01T", "IMMIG", "W_FSTUWT"] + PV + REPS
    df = pd.read_parquet(DATOS, columns=cols)
    df = df[df["pisa_year"] == ANIO].copy()
    n_total = len(df)

    # Códigos de no respuesta según la metadata de PISA 2022:
    # ESCS 95-99, IMMIG y ST004D01T 5-9. No son valores reales.
    df.loc[df["ESCS"] >= 95, "ESCS"] = np.nan
    df.loc[df["IMMIG"] >= 5, "IMMIG"] = np.nan
    df.loc[df["ST004D01T"] >= 5, "ST004D01T"] = np.nan

    df["region"] = df["REGION"].astype(int).map(REGIONES)
    df["mujer"] = (df["ST004D01T"] == 1).astype(float)            # 1 = mujer, 2 = hombre
    df["inmig_2g"] = (df["IMMIG"] == 2).astype(float)              # segunda generación
    df["inmig_1g"] = (df["IMMIG"] == 3).astype(float)              # primera generación
    df.loc[df["IMMIG"].isna(), ["inmig_2g", "inmig_1g"]] = np.nan
    df.loc[df["ST004D01T"].isna(), "mujer"] = np.nan

    info = {
        "alumnos_ciclo": n_total,
        "escs_sin_dato": int(df["ESCS"].isna().sum()),
        "inmig_sin_dato": int(df["IMMIG"].isna().sum()),
    }
    return df, info


def muestra_modelo(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Casos completos y variables centradas para el modelo."""
    d = df.dropna(subset=["ESCS", "mujer", "inmig_2g", "region"]).copy()
    # Centros con un solo alumno no informan de la varianza dentro del centro.
    tam = d.groupby("CNTSCHID")["ESCS"].transform("size")
    d = d[tam >= 2].copy()
    media_centro = d.groupby("CNTSCHID")["ESCS"].transform("mean")
    d["escs_dentro"] = d["ESCS"] - media_centro                    # posición del alumno en su centro
    d["escs_centro"] = media_centro - d["ESCS"].mean()             # composición social del centro
    d["i_centro"] = pd.factorize(d["CNTSCHID"])[0]
    orden = sorted(d["region"].unique(), key=list(REGIONES.values()).index)
    d["i_region"] = d["region"].map({r: i for i, r in enumerate(orden)})
    return d.reset_index(drop=True), orden


# ---------------------------------------------------------------- estimación por diseño (pesos y BRR)

def media_ponderada_brr(d: pd.DataFrame) -> tuple[float, float]:
    """Media con peso final, error con 80 réplicas BRR (Fay 0,5) y los 10 PV (reglas de Rubin)."""
    w0 = d["W_FSTUWT"].to_numpy()
    wr = d[REPS].to_numpy()
    est, v_muestreo = [], []
    for pv in PV:
        y = d[pv].to_numpy()
        t0 = np.sum(w0 * y) / np.sum(w0)
        tr = (wr * y[:, None]).sum(0) / wr.sum(0)
        est.append(t0)
        v_muestreo.append(np.sum((tr - t0) ** 2) / (N_REP * (1 - FAY) ** 2))
    est = np.array(est)
    v_imput = (1 + 1 / N_PV) * est.var(ddof=1)
    return float(est.mean()), float(np.sqrt(np.mean(v_muestreo) + v_imput))


# ---------------------------------------------------------------- modelos

def construir(d: pd.DataFrame, y: np.ndarray, n_reg: int, con_covariables: bool) -> pm.Model:
    i_c = d["i_centro"].to_numpy()
    n_c = int(i_c.max()) + 1
    # Comunidad de cada centro (los centros están anidados en una sola comunidad).
    reg_centro = d.groupby("i_centro")["i_region"].first().sort_index().to_numpy()
    with pm.Model() as m:
        mu = pm.Normal("mu", 0, 1)
        s_reg = pm.HalfNormal("s_region", 0.5)
        # Parametrización centrada en los tres niveles: cada comunidad tiene ~1.500
        # alumnos y cada centro ~30, así que los datos identifican bien cada nivel.
        a_reg = pm.Normal("a_region", mu, s_reg, shape=n_reg)
        pm.Deterministic("u_region", a_reg - mu)
        s_cen = pm.HalfNormal("s_centro", 0.5)
        a_cen = pm.Normal("a_centro", a_reg[reg_centro], s_cen, shape=n_c)
        media = a_cen[i_c]
        if con_covariables:
            b = pm.Normal("b", 0, 1, shape=5)
            X = d[["escs_dentro", "escs_centro", "mujer", "inmig_2g", "inmig_1g"]].to_numpy()
            media = media + pm.math.dot(X, b)
        s_al = pm.HalfNormal("s_alumno", 1)
        pm.Normal("y", media, s_al, observed=y)
    return m


def ajustar(d, n_reg, con_cov, pvs, draws, tune, semilla):
    """Ajusta el modelo a cada PV y apila las muestras posteriores."""
    apiladas, diag = [], []
    for k, pv in enumerate(pvs):
        y = (d[pv].to_numpy() - 500) / ESCALA
        m = construir(d, y, n_reg, con_cov)
        comp = nutpie.compile_pymc_model(m, backend="numba")
        tr = nutpie.sample(comp, draws=draws, tune=tune, chains=4, seed=semilla + k, progress_bar=False)
        post = tr.posterior
        nombres = ["mu", "s_region", "s_centro", "s_alumno", "u_region"] + (["b"] if con_cov else [])
        muestras = {v: post[v].values.reshape(-1, *post[v].shape[2:]) for v in nombres}
        apiladas.append(muestras)
        diag.append(_diagnostico(tr, nombres))
        print(f"  {pv}: r_hat máx {diag[-1]['rhat_max']:.3f}, ESS mín {diag[-1]['ess_min']:.0f}")
    juntas = {v: np.concatenate([a[v] for a in apiladas]) for v in apiladas[0]}
    return juntas, diag


def _diagnostico(tr, nombres):
    import arviz as az
    s = az.summary(tr, var_names=nombres)
    return {"rhat_max": float(s["r_hat"].astype(float).max()), "ess_min": float(s["ess_bulk"].astype(float).min())}


# ---------------------------------------------------------------- resumen

def intervalo(x, q=0.94):
    lo, hi = np.quantile(x, [(1 - q) / 2, 1 - (1 - q) / 2])
    return [float(lo), float(hi)]


def resumir(x):
    return {"media": float(np.mean(x)), "i94": intervalo(x)}


def varianzas(post):
    v = {k: (post[f"s_{k}"] * ESCALA) ** 2 for k in ("region", "centro", "alumno")}
    total = v["region"] + v["centro"] + v["alumno"]
    return v, total


# ---------------------------------------------------------------- figuras

TINTA = "#1f2430"
GRIS = "#8a8f99"
AZUL = "#2f6f9f"
OCRE = "#c98a2b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRIS, "axes.labelcolor": TINTA,
    "xtick.color": TINTA, "ytick.color": TINTA, "figure.dpi": 150,
})


def fig_varianza(v0, t0, v1, t1, ruta):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    etiquetas = ["Sin variables\nde alumno", "Con origen social,\nsexo e inmigración"]
    colores = {"region": OCRE, "centro": AZUL, "alumno": "#c9ccd2"}
    nombres = {"region": "Comunidad", "centro": "Centro", "alumno": "Alumno"}
    base = np.mean(t0)
    for i, (v, t) in enumerate([(v0, t0), (v1, t1)]):
        izq = 0.0
        for k in ("region", "centro", "alumno"):
            ancho = np.mean(v[k]) / base * 100
            ax.barh(i, ancho, left=izq, color=colores[k], height=0.55,
                    label=nombres[k] if i == 0 else None)
            if ancho > 6:
                ax.text(izq + ancho / 2, i, f"{ancho:.0f} %", ha="center", va="center",
                        color="white" if k != "alumno" else TINTA, fontsize=9)
            izq += ancho
    ax.set_yticks([0, 1], etiquetas)
    ax.invert_yaxis()
    ax.set_xlabel("Porcentaje de la varianza total del modelo sin variables")
    ax.set_xlim(0, 100)
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0))
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def fig_regiones(regiones, u0, u1, mu0, mu1, ruta):
    """Efecto de cada comunidad en puntos, bruto y descontando la composición del alumnado."""
    e0 = u0 * ESCALA
    e1 = u1 * ESCALA
    orden = np.argsort(e0.mean(0))
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    y = np.arange(len(regiones))
    for e, color, desp, nombre in [(e0, GRIS, -0.17, "Bruto"), (e1, AZUL, 0.17, "Con la composición social descontada")]:
        lo, hi = np.quantile(e, [0.03, 0.97], axis=0)
        ax.hlines(y + desp, lo[orden], hi[orden], color=color, lw=1.6)
        ax.plot(e.mean(0)[orden], y + desp, "o", color=color, ms=4.5, label=nombre)
    ax.axvline(0, color=TINTA, lw=0.8)
    ax.set_yticks(y, [regiones[i] for i in orden])
    ax.set_xlabel("Diferencia con la media de España (puntos PISA, intervalo del 94 %)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def fig_escs(d, b, ruta):
    """Medias de centro: la composición social pesa más que la posición del alumno dentro del centro."""
    g = d.assign(nota=d[PV].mean(axis=1)).groupby("i_centro").agg(escs=("ESCS", "mean"), nota=("nota", "mean"), n=("nota", "size"))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(g["escs"], g["nota"], s=g["n"] / 2, color=AZUL, alpha=0.28, lw=0)
    x = np.linspace(g["escs"].quantile(0.01), g["escs"].quantile(0.99), 50)
    media_escs = d["ESCS"].mean()
    centro = np.mean(g["nota"]) - (np.mean(b[:, 1]) * ESCALA) * (g["escs"].mean() - media_escs)
    pend_entre = np.mean(b[:, 1]) * ESCALA
    pend_dentro = np.mean(b[:, 0]) * ESCALA
    ax.plot(x, centro + pend_entre * (x - media_escs), color=OCRE, lw=2.2,
            label=f"Entre centros: {pend_entre:.0f} puntos por unidad de ESCS medio")
    for x0 in np.quantile(g["escs"], [0.1, 0.5, 0.9]):
        xs = np.array([x0 - 0.5, x0 + 0.5])
        y0 = centro + pend_entre * (x0 - media_escs)
        ax.plot(xs, y0 + pend_dentro * (xs - x0), color=TINTA, lw=1.4)
    ax.plot([], [], color=TINTA, lw=1.4, label=f"Dentro de un centro: {pend_dentro:.0f} puntos por unidad de ESCS")
    ax.set_xlabel("ESCS medio del centro (índice de nivel socioeconómico y cultural)")
    ax.set_ylabel("Nota media del centro en matemáticas")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


# ---------------------------------------------------------------- principal

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    pvs = PV[:2] if args.rapido else PV
    draws, tune = (300, 500) if args.rapido else (1000, 1000)

    t = time.time()
    df, info = cargar()
    d, regiones = muestra_modelo(df)
    info.update({"alumnos_modelo": len(d), "centros_modelo": int(d["i_centro"].nunique()),
                 "comunidades": len(regiones)})
    print(f"PISA {ANIO}: {info['alumnos_ciclo']} alumnos; modelo con {len(d)} alumnos "
          f"en {info['centros_modelo']} centros y {len(regiones)} comunidades")

    media, ee = media_ponderada_brr(df)
    print(f"Media ponderada de España: {media:.1f} (EE {ee:.1f})")
    por_region = {r: media_ponderada_brr(df[df["region"] == r]) for r in regiones}

    print("Modelo nulo (M0)")
    p0, diag0 = ajustar(d, len(regiones), False, pvs, draws, tune, 100)
    print("Modelo con variables de alumno y centro (M1)")
    p1, diag1 = ajustar(d, len(regiones), True, pvs, draws, tune, 200)

    v0, t0 = varianzas(p0)
    v1, t1 = varianzas(p1)
    n = min(len(t0), len(t1))
    rng = np.random.default_rng(7)
    i0, i1 = rng.permutation(len(t0))[:n], rng.permutation(len(t1))[:n]

    b = p1["b"] * ESCALA
    res = {
        "anio": ANIO, "pv_usados": len(pvs), "muestras_posteriores": int(len(t0)), "datos": info,
        "media_ponderada_espana": {"media": media, "ee": ee},
        "medias_ponderadas_region": {r: {"media": m, "ee": e} for r, (m, e) in por_region.items()},
        "m0": {
            "cuota_region": resumir(v0["region"] / t0),
            "cuota_centro": resumir(v0["centro"] / t0),
            "cuota_alumno": resumir(v0["alumno"] / t0),
            "icc_centro_y_region": resumir((v0["region"] + v0["centro"]) / t0),
            "de_alumno_puntos": resumir(np.sqrt(v0["alumno"])),
            "de_centro_puntos": resumir(np.sqrt(v0["centro"])),
            "de_region_puntos": resumir(np.sqrt(v0["region"])),
        },
        "m1": {
            "escs_dentro_centro": resumir(b[:, 0]),
            "escs_medio_centro": resumir(b[:, 1]),
            "efecto_contextual": resumir(b[:, 1] - b[:, 0]),
            "mujer": resumir(b[:, 2]),
            "inmigrante_2a_generacion": resumir(b[:, 3]),
            "inmigrante_1a_generacion": resumir(b[:, 4]),
            "varianza_centro_explicada": resumir(1 - v1["centro"][i1] / v0["centro"][i0]),
            "varianza_region_explicada": resumir(1 - v1["region"][i1] / v0["region"][i0]),
            "varianza_alumno_explicada": resumir(1 - v1["alumno"][i1] / v0["alumno"][i0]),
            "cuota_centro_restante": resumir((v1["region"] + v1["centro"])[i1] / t0[i0]),
        },
        "efecto_region_bruto": {r: resumir(p0["u_region"][:, i] * ESCALA) for i, r in enumerate(regiones)},
        "efecto_region_ajustado": {r: resumir(p1["u_region"][:, i] * ESCALA) for i, r in enumerate(regiones)},
        "diagnostico": {"m0": diag0, "m1": diag1},
        "segundos": round(time.time() - t),
    }
    SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    FIGURAS.mkdir(exist_ok=True)
    fig_varianza(v0, t0, v1, t1, FIGURAS / "pisa_varianza.png")
    fig_regiones(regiones, p0["u_region"], p1["u_region"], p0["mu"], p1["mu"], FIGURAS / "pisa_comunidades.png")
    fig_escs(d, p1["b"], FIGURAS / "pisa_escs.png")
    print(f"Hecho en {res['segundos']} s. Resultados en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
