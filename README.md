# Estudios con datos públicos

Dos análisis reproducibles con datos abiertos de España: qué parte de la nota de matemáticas en PISA depende del centro y de la comunidad autónoma, y si la subida del salario mínimo de 2019 destruyó empleo en las comunidades donde más pesaba.

*Two reproducible studies on Spanish open data: a three-level Bayesian model of PISA 2022 maths scores, and a difference-in-differences evaluation of the 2019 minimum wage rise. Code, comments and figures are in Spanish.*

| Estudio | Datos | Método |
|---|---|---|
| [PISA 2022](#1-pisa-2022-cuánto-pesa-el-centro) | OCDE, 30.800 alumnos de España | Modelo bayesiano jerárquico de tres niveles con los 10 valores plausibles (PyMC) |
| [Salario mínimo 2019](#2-salario-mínimo-de-2019-destruyó-empleo) | INE: EPA y Encuesta de Estructura Salarial, 17 comunidades | Diferencias en diferencias por intensidad, estudio de eventos, *wild cluster bootstrap* e inferencia por permutación |

---

## 1. PISA 2022: ¿cuánto pesa el centro?

**Pregunta.** De las diferencias de nota en matemáticas entre alumnos españoles, ¿cuánto ocurre dentro de cada centro, cuánto entre centros y cuánto entre comunidades autónomas? ¿Y cuánto de la parte entre centros se explica por quién estudia en cada uno?

**Datos.** Alumnos de España en PISA 2022 desde la [edición en Parquet de pisa.victoriano.me](https://pisa.victoriano.me/), con los ficheros públicos de la OCDE. El script descarga el fichero completo (~160 MB) la primera vez.

**Método.**
- Dos modelos jerárquicos con efectos aleatorios de centro anidados en comunidad: uno sin variables (M0) y otro con el índice socioeconómico ESCS del alumno, el ESCS medio de su centro, el sexo y el origen inmigrante (M1). El ESCS del alumno se centra en la media de su centro para separar el efecto de la posición del alumno del de la composición del centro.
- **Valores plausibles.** Cada alumno tiene 10 notas imputadas. El modelo se ajusta a cada una y las muestras posteriores se apilan, de modo que los intervalos incluyen la incertidumbre de la imputación.
- Muestreo con NUTS (nutpie): 4 cadenas × 1.000 muestras por valor plausible, 40.000 muestras por modelo; r̂ ≤ 1,01 en todos los ajustes.
- **Limpieza.** Los códigos de no respuesta de la OCDE (ESCS 95–99, inmigración y sexo 5–9) pasan a faltantes. El análisis usa los 28.897 alumnos con datos completos.
- **Comprobación.** La media ponderada de España, con el peso final, las 80 réplicas BRR (Fay 0,5) y los 10 valores plausibles, es de **473,1 puntos (EE 1,5)**, la cifra oficial de la OCDE. Las medias por comunidad también coinciden con las publicadas, por ejemplo Castilla y León 499, Canarias 447 y Ceuta 395.

**Resultados.**

![Reparto de la varianza](figuras/pisa_varianza.png)

- El **80 %** de la variación está entre alumnos del mismo centro. El **11 %** está entre centros de una misma comunidad y el **9 %** entre comunidades. La parte de las comunidades es la más incierta (intervalo del 94 %: 4–16 %) y la elevan sobre todo Ceuta y Melilla.
- La composición social del centro explica el **60 %** (51–67 %) de las diferencias entre centros.

![ESCS dentro y entre centros](figuras/pisa_escs.png)

- Un punto más de ESCS se asocia con **+23 puntos** dentro de un mismo centro y con **+51 puntos** entre centros. El efecto contextual es de **+28 puntos** (24–32): un alumno con el mismo nivel socioeconómico saca más nota si sus compañeros tienen más nivel. Esto recoge efectos de los compañeros, pero también la selección de alumnos entre centros y el tipo de centro, así que no es un efecto causal.
- Con lo demás igual, las chicas sacan **13 puntos menos** que los chicos, y el alumnado inmigrante de primera generación **29 puntos menos**. En la segunda generación la diferencia (−3) no se distingue de cero.

![Efecto de cada comunidad](figuras/pisa_comunidades.png)

- Castilla y León, Asturias, Cantabria, La Rioja y Navarra siguen por encima de la media después de descontar la composición social de su alumnado. Madrid pasa de +22 a +7 puntos y el País Vasco de +10 a −3: buena parte de su ventaja corresponde a quién estudia allí.

**Límites.** El modelo no usa los pesos muestrales; las medias de comprobación sí. Son asociaciones, no efectos causales. ESCS es un índice, no una renta. El estudio cubre solo el ciclo 2022.

---

## 2. Salario mínimo de 2019: ¿destruyó empleo?

**Pregunta.** En 2019 el SMI subió un 22 %, de 735,90 € a 900 € al mes. La subida fue igual en toda España, pero no pesa igual en todas partes: 900 € es una parte mucho mayor del salario típico en Extremadura que en el País Vasco. Si la subida destruyó empleo, las comunidades donde más pesaba deberían haber empeorado más a partir de 2019.

**Datos.** API del INE: tasa de empleo y tasa de paro trimestrales de la EPA (total y menores de 25 años) y salario mediano anual de la Encuesta Anual de Estructura Salarial, para las 17 comunidades entre 2015 y 2025. El panel ya descargado está en [`smi/panel_ccaa.csv`](smi/panel_ccaa.csv).

**Exposición.** Para cada comunidad se usa el índice de Kaitz: el SMI anual de 2019 dividido entre el salario mediano de 2018. Va del 50 % en el País Vasco al 73 % en Extremadura.

![Índice de Kaitz por comunidad](figuras/smi_exposicion.png)

**Método.**
- Regresión de cada indicador sobre la exposición × después de 2019, con efectos fijos de comunidad × trimestre del año (la estacionalidad propia de cada comunidad) y de periodo. Los efectos se expresan por cada 10 puntos de Kaitz.
- Con 17 comunidades los errores agrupados convencionales se quedan cortos, así que los p-valores y los intervalos salen de un **wild cluster bootstrap restringido** con pesos de Webb (9.999 réplicas, intervalo por inversión del contraste) y de una **prueba de permutación** que reasigna la exposición entre comunidades (5.000 permutaciones).

**El hallazgo clave está en la tendencia previa.** El estudio de eventos muestra que las comunidades más expuestas ya ganaban empleo más deprisa que las demás entre 2015 y 2018, porque venían de más abajo tras la crisis. Una diferencia en diferencias que solo compara niveles confunde esa convergencia con un efecto de la subida: da +0,6 puntos de empleo por cada 10 puntos de Kaitz, con p = 0,02. Por eso la estimación principal compara cada comunidad con su propia tendencia previa.

![Estudio de eventos](figuras/smi_eventos.png)

**Resultados.** Efecto en 2019 por cada 10 puntos de Kaitz, frente a la tendencia previa:

| Indicador | Efecto (puntos porcentuales) | IC 95 % (wild bootstrap) | p bootstrap | p permutación |
|---|---|---|---|---|
| Tasa de empleo | 0,0 | −0,8 a +0,9 | 1,00 | 1,00 |
| Tasa de paro | 0,0 | −1,8 a +1,2 | 0,99 | 0,98 |
| Paro de menores de 25 años | −1,1 | −4,1 a +3,0 | 0,55 | 0,50 |

- **No se detecta destrucción de empleo** en las comunidades más expuestas. El intervalo descarta caídas de la tasa de empleo mayores de 0,8 puntos por cada 10 puntos de Kaitz, unos 1,8 puntos entre la comunidad menos expuesta y la más expuesta.
- El resultado se mantiene con una tendencia libre por comunidad, con la exposición medida sobre el percentil 10 del salario y sin Baleares ni Canarias, las dos comunidades más turísticas.
- Para 2022–2025 el script estima la desviación de cada año respecto a la tendencia previa. Comparar con una tendencia de 2015–2018 prolongada siete años, con la pandemia y la reforma laboral de por medio, es frágil, así que esos años se muestran solo como descripción.

**Límites.** Son datos agregados por comunidad: no captan efectos sobre las horas, la economía sumergida o los trabajadores concretos que cobraban el mínimo. El salario de la encuesta incluye a quienes trabajan a tiempo parcial. Diecisiete comunidades dan poca potencia para efectos pequeños.

---

## Estructura

| Archivo | Contenido |
|---|---|
| `pisa/pisa_multinivel.py` | Carga y limpieza, medias ponderadas con BRR, modelos M0 y M1, figuras |
| `pisa/resultados.json` | Todas las estimaciones de PISA con sus intervalos y diagnósticos |
| `smi/ine.py` | Descarga del panel desde la API del INE |
| `smi/smi_did.py` | Exposición, estimaciones, bootstrap, permutaciones, estudio de eventos y figuras |
| `smi/panel_ccaa.csv`, `smi/resultados.json` | Panel de datos y estimaciones del salario mínimo |
| `figuras/` | Figuras del README |

## Cómo ejecutarlo

Con Python 3.12:

```bash
pip install -r requirements.txt
python pisa/pisa_multinivel.py      # unos 2 minutos; --rapido para una prueba con 2 valores plausibles
python smi/ine.py                   # opcional: vuelve a descargar el panel del INE
python smi/smi_did.py               # unos 2 minutos
```

## Fuentes

- OCDE, PISA 2022, ficheros públicos de alumnos, en la edición en Parquet de [pisa.victoriano.me](https://pisa.victoriano.me/).
- INE: EPA (tablas 65310 y 65334) y Encuesta Anual de Estructura Salarial (tabla 28191).
- SMI: reales decretos anuales publicados en el BOE.
