"""
Descarga del INE (API Tempus3) el panel por comunidad autónoma que usa el
estudio del salario mínimo y lo guarda en smi/panel_ccaa.csv.

    python smi/ine.py

Tablas:
  65310  EPA. Tasa de empleo por sexo, nacionalidad y comunidad (trimestral)
  65334  EPA. Tasa de paro por sexo, edad y comunidad (trimestral)
  28191  Encuesta anual de estructura salarial. Media y percentiles por comunidad (anual)
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/{tabla}"
SALIDA = Path(__file__).resolve().parent / "panel_ccaa.csv"
DESDE, HASTA = 2015, 2025

CCAA = {
    "01": "Andalucía", "02": "Aragón", "03": "Asturias", "04": "Baleares",
    "05": "Canarias", "06": "Cantabria", "07": "Castilla y León", "08": "Castilla-La Mancha",
    "09": "Cataluña", "10": "C. Valenciana", "11": "Extremadura", "12": "Galicia",
    "13": "Madrid", "14": "Murcia", "15": "Navarra", "16": "País Vasco", "17": "La Rioja",
}   # Ceuta (18) y Melilla (19) quedan fuera: la EAES no las publica por separado.


def descargar(tabla: str) -> list[dict]:
    r = requests.get(URL.format(tabla=tabla), params={"tip": "AM", "date": f"{DESDE}0101:{HASTA}1231"}, timeout=60)
    r.raise_for_status()
    time.sleep(1)
    return r.json()


def a_filas(series: list[dict], quiero: set[str], nombre: str) -> pd.DataFrame:
    """Se queda con las series cuyo nombre contiene todos los términos de `quiero`."""
    filas = []
    for s in series:
        terminos = {t.strip() for t in s["Nombre"].strip(" .").split(". ")}
        if not quiero <= terminos:
            continue
        codigo = next((m["Codigo"] for m in s["MetaData"] if m.get("Codigo") in CCAA), None)
        if codigo is None:
            continue
        for d in s["Data"]:
            if d["Valor"] is None:
                continue
            periodo = d["T3_Periodo"]
            filas.append({
                "ccaa": CCAA[codigo], "anio": d["Anyo"],
                "trimestre": int(periodo[1]) if periodo.startswith("T") else 0,
                nombre: d["Valor"],
            })
    df = pd.DataFrame(filas)
    clave = ["ccaa", "anio", "trimestre"]
    assert not df.duplicated(clave).any(), f"{nombre}: más de una serie por comunidad y periodo"
    return df


def main():
    empleo = a_filas(descargar("65310"), {"Tasa de empleo de la población", "Ambos sexos", "Total"}, "empleo")
    paro_series = descargar("65334")
    paro = a_filas(paro_series, {"Tasa de paro de la población", "Ambos sexos", "Total"}, "paro")
    paro_j = a_filas(paro_series, {"Tasa de paro de la población", "Ambos sexos", "Menores de 25 años"}, "paro_menores25")
    sal_series = descargar("28191")
    mediana = a_filas(sal_series, {"Ambos sexos", "Dato base", "Mediana"}, "salario_mediano")
    p10 = a_filas(sal_series, {"Ambos sexos", "Dato base", "Percentil 10"}, "salario_p10")

    clave = ["ccaa", "anio", "trimestre"]
    panel = empleo.merge(paro, on=clave).merge(paro_j, on=clave)
    anual = mediana.drop(columns="trimestre").merge(p10.drop(columns="trimestre"), on=["ccaa", "anio"])
    panel = panel.merge(anual, on=["ccaa", "anio"], how="left").sort_values(clave)
    panel.to_csv(SALIDA, index=False)
    print(f"{len(panel)} filas ({panel['ccaa'].nunique()} comunidades, "
          f"{panel['anio'].min()}–{panel['anio'].max()}) en {SALIDA.name}")


if __name__ == "__main__":
    main()
