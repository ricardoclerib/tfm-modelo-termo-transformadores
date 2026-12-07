"""
Análisis de los registros diarios de tres transformadores
TFM Cleri Bravo, UNIR, 2026

Lee los registros que produce generar_datos.py y calcula todo lo que aparece
en los capítulos 3 y 4 de la memoria:

  * identificación del modelo térmico IEEE C57.91 con la placa fija y libre,
    intervalo de equivalencia y modelos de contraste;
  * efecto de cada decisión de análisis (lectura, carga, placa, ambiente,
    faltantes, celdas copiadas, cobertura horaria);
  * calidad del registro de ambiente (pendiente del residuo);
  * alertas sobre el residuo del modelo, con referencia fija y móvil, y con
    el residuo de los dos modelos de contraste;
  * efecto de la relación de pérdidas R, ajuste sin defectos de registro e
    intercambio de la calidad del registro entre T1 y T2;
  * diagnósticos con la verdad horaria: de dónde sale el sesgo de Δθ_R y de
    la potencia, descomposición de la pendiente del residuo y efecto de la
    escala de la carga;
  * falsas alarmas del residuo IEEE frente al lineal, emparejadas por
    simulación (McNemar exacta, intervalos de Wilson);
  * envejecimiento del aislamiento, prioridad y resumen mensual;
  * todas las figuras.

Uso:
    python generar_datos.py
    python analisis_TFM.py              (simulación de referencia)
    python analisis_TFM.py --robustez   (añade las 200 simulaciones)
"""

import csv
import json
import os
import sys
from datetime import date, timedelta

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
DATOS = os.path.join(RAIZ, "datos")
SALIDA = os.path.join(RAIZ, "resultados")
FIGURAS = os.path.join(RAIZ, "figuras")
CLIMA_HORARIO = os.path.join(RAIZ, "clima", "open-meteo.csv")

R_NOMINAL = 3.2
N_NOMINAL = 0.8
REJILLA_SR = np.linspace(0.30, 3.00, 271)
TOLERANCIA_EQUIVALENCIA = 0.02
COBERTURA_COMPLETA = 18
MAQUINAS = ("T1", "T2", "T3")


# ---------------------------------------------------------------- modelo

def factor_carga(carga_pu, sr_pu, R=R_NOMINAL, n=N_NOMINAL):
    """Término adimensional del modelo normativo."""
    K = np.asarray(carga_pu, dtype=float) / float(sr_pu)
    return ((K ** 2 * R + 1.0) / (R + 1.0)) ** n


def delta_optimo(elevacion, f):
    """Δθ_R por mínimos cuadrados, con la potencia nominal ya fijada."""
    denominador = float(np.sum(f * f))
    if denominador <= 0.0:
        return 0.0
    return float(np.sum(elevacion * f) / denominador)


def ajustar_con_placa(carga, aceite, ambiente, sr_pu=1.0):
    """Ajuste principal: potencia fijada en la placa, un solo parámetro libre."""
    elevacion = np.asarray(aceite, float) - np.asarray(ambiente, float)
    f = factor_carga(carga, sr_pu)
    delta = delta_optimo(elevacion, f)
    residuo = elevacion - delta * f
    return {"sr_pu": float(sr_pu), "delta_r": delta,
            "mae": float(np.mean(np.abs(residuo))),
            "rmse": float(np.sqrt(np.mean(residuo ** 2))),
            "parametros_libres": 1}


def ajustar_libre(carga, aceite, ambiente, rejilla=REJILLA_SR, R=R_NOMINAL):
    """Ajuste con los dos parámetros libres, para estudiar la identificabilidad."""
    elevacion = np.asarray(aceite, float) - np.asarray(ambiente, float)
    mejor, curva = None, []
    for sr in rejilla:
        f = factor_carga(carga, sr, R=R)
        delta = delta_optimo(elevacion, f)
        mae = float(np.mean(np.abs(elevacion - delta * f)))
        curva.append((float(sr), delta, mae))
        if mejor is None or mae < mejor["mae"]:
            mejor = {"sr_pu": float(sr), "delta_r": delta, "mae": mae}
    mejor["curva"] = curva
    mejor["en_el_borde"] = bool(mejor["sr_pu"] <= rejilla[0] + 1e-9
                                or mejor["sr_pu"] >= rejilla[-1] - 1e-9)
    return mejor


def sr_por_ecm(carga, aceite, ambiente, rejilla=REJILLA_SR, R=R_NOMINAL):
    """Potencia que minimiza la raíz del error cuadrático medio en la misma
    rejilla. Comprobación del criterio mixto: Δθ_R se obtiene por mínimos
    cuadrados para cada potencia y la potencia se elige por el error absoluto
    medio; aquí se elige también por el cuadrático."""
    elevacion = np.asarray(aceite, float) - np.asarray(ambiente, float)
    ecm = []
    for sr in rejilla:
        f = factor_carga(carga, sr, R=R)
        ecm.append(float(np.sqrt(np.mean((elevacion - delta_optimo(elevacion, f) * f) ** 2))))
    return float(rejilla[int(np.argmin(ecm))])


def intervalo_equivalencia(ajuste, tolerancia=TOLERANCIA_EQUIVALENCIA):
    """Valores de la potencia nominal cuyo error no se distingue del mínimo."""
    limite = ajuste["mae"] * (1.0 + tolerancia)
    admisibles = [sr for sr, _, mae in ajuste["curva"] if mae <= limite]
    if not admisibles:
        return (ajuste["sr_pu"], ajuste["sr_pu"])
    return (min(admisibles), max(admisibles))


def predecir(carga, ambiente, sr_pu, delta_r, R=R_NOMINAL):
    """Temperatura del aceite que predice el modelo."""
    return np.asarray(ambiente, float) + delta_r * factor_carga(carga, sr_pu, R=R)


def ajustar_lineal(carga, aceite, ambiente):
    """Contraste con dos parámetros y sin justificación física."""
    x = np.asarray(carga, float)
    y = np.asarray(aceite, float) - np.asarray(ambiente, float)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    residuo = y - A @ coef
    return {"intercepto": float(coef[0]), "pendiente": float(coef[1]),
            "mae": float(np.mean(np.abs(residuo)))}


def predecir_lineal(carga, ambiente, ajuste):
    return (np.asarray(ambiente, float) + ajuste["intercepto"]
            + ajuste["pendiente"] * np.asarray(carga, float))


def ajustar_media(aceite, ambiente):
    """Línea base: elevación constante sobre el ambiente."""
    y = np.asarray(aceite, float) - np.asarray(ambiente, float)
    m = float(np.mean(y))
    return {"elevacion_media": m, "mae": float(np.mean(np.abs(y - m)))}


def factor_envejecimiento(theta_punto_caliente):
    """Expresión de Arrhenius de la norma, referida a 110 grados."""
    t = np.asarray(theta_punto_caliente, float)
    return np.exp(15000.0 / 383.0 - 15000.0 / (t + 273.0))


BASE = dict(aceite="max", carga="max", referencia="onan", ambiente="diario",
            faltantes="completos", copias="mantener", cobertura="todas")

ALTERNATIVAS = [
    ("aceite", "ronda", "Lectura de la ronda en lugar del máximo del día"),
    ("carga", "media", "Carga media de las horas anotadas en lugar de la máxima"),
    ("referencia", "onaf", "Placa de referencia ONAF (máxima) en lugar de ONAN"),
    ("ambiente", "registro", "Termómetro de la subestación leído en la ronda"),
    ("faltantes", "imputar", "Máximo faltante sustituido por ronda + diferencia media"),
    ("copias", "quitar", "Se quitan los días con celdas copiadas"),
    ("cobertura", "completa", f"Solo días con {COBERTURA_COMPLETA} h o más de carga anotada"),
]

VERDAD = {"T1": 52.0, "T2": 50.0, "T3": 54.0}   # elevación del aceite a plena carga ONAN usada al simular
ONAN_ONAF = {"T1": 12.5 / 10.0, "T2": 20.0 / 16.0, "T3": 12.5 / 10.0}

# Alertas sobre el residuo. K_ALERTA y PERSISTENCIA salen del estudio de
# robustez (función robustez): se eligen con las simulaciones 1-100 y se
# comprueban con las 101-200.
K_ALERTA = 3.0
PERSISTENCIA = 5
VENTANA = 30
FALLA_INICIO = date(2025, 7, 1)
FALLA_FIN = date(2025, 10, 15)


def leer(ruta):
    with open(ruta, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    for f in filas:
        for k, v in list(f.items()):
            if k in ("transformador", "subestacion", "fecha"):
                continue
            if v in ("", None, "False", "True"):
                f[k] = {"": None, None: None, "False": False, "True": True}[v]
            else:
                f[k] = float(v)
    return filas


def copias_detectables(filas):
    """Un día es sospechoso si sus tres lecturas de ronda (aceite, bobinado y
    ambiente) repiten exactamente las de la fila anterior del libro. Se
    detecta en el propio registro, sin conocer la verdad."""
    sosp = set()
    for a, b in zip(filas, filas[1:]):
        if all(a[c] is not None and a[c] == b[c]
               for c in ("aceite_ronda_c", "bobinado_ronda_c", "ambiente_c")):
            sosp.add(b["fecha"])
    return sosp


def coeficientes_imputacion_carga(filas):
    """Recta de la diferencia máximo - ronda frente a la carga anotada, ajustada
    con los días que tienen las dos lecturas. Solo usa el propio registro."""
    pares = [(f["carga_pu"], f["aceite_max_c"] - f["aceite_ronda_c"]) for f in filas
             if f["aceite_max_c"] is not None]
    if len(pares) < 3:
        return 0.0, 0.0
    x, y = np.array(pares, float).T
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def diferencia_medias_ic95(x, y):
    """Diferencia de medias (x - y) con su intervalo del 95 % (Welch)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return None
    dif = float(x.mean() - y.mean())
    ee = float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)))
    return [round(dif, 4), round(dif - 1.96 * ee, 4), round(dif + 1.96 * ee, 4)]


def preparar(filas, d, nombre):
    """Aplica un juego de decisiones y devuelve los vectores del modelo."""
    # Diferencia media máximo - ronda, para la imputación.
    pares = [f["aceite_max_c"] - f["aceite_ronda_c"] for f in filas
             if f["aceite_max_c"] is not None]
    dif = float(np.mean(pares)) if pares else 0.0
    a_imp, b_imp = coeficientes_imputacion_carga(filas)
    sosp = copias_detectables(filas)
    sel = []
    for f in filas:
        if d["copias"] == "quitar" and f["fecha"] in sosp:
            continue
        if d["cobertura"] == "completa" and f["horas"] < COBERTURA_COMPLETA:
            continue
        if d["aceite"] == "max":
            ac = f["aceite_max_c"]
            if ac is None and d["faltantes"] == "imputar":
                ac = f["aceite_ronda_c"] + dif
            elif ac is None and d["faltantes"] == "imputar_carga":
                ac = f["aceite_ronda_c"] + a_imp + b_imp * f["carga_pu"]
        else:
            ac = f["aceite_ronda_c"]
        amb = {"registro": f["ambiente_c"], "diario": f["ambiente_diario_nasa_c"]}[d["ambiente"]]
        S = f["carga_pu"] if d["carga"] == "max" else f["carga_media_pu"]
        if ac is None or amb is None or S is None:
            continue
        if d["referencia"] == "onaf":
            S = S / ONAN_ONAF[nombre]
        sel.append((f["fecha"], S, ac, amb, int(f["periodo"])))
    fe = [s[0] for s in sel]
    arr = np.array([s[1:] for s in sel], float)
    return fe, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3].astype(int)


def redondear_o_nada(v, cifras):
    return None if v is None else round(v, cifras)


def pendiente_ic95(x, y):
    """Semiancho del intervalo de confianza del 95 % de la pendiente de y frente a x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or float(np.ptp(x)) == 0.0:
        return None
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    s2 = float(r @ r) / max(1, len(x) - 2)
    return 1.96 * float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))


def identificar(fe, S, ac, amb, per, nombre, d):
    """Ajuste en 2024, prueba en el primer semestre de 2025 (antes de la falla)."""
    a = per == 0
    b = np.array([(x >= "2025-01-01") and (x < FALLA_INICIO.isoformat()) for x in fe])
    placa_pu = 1.0 if d["referencia"] == "onan" else 1.0 / ONAN_ONAF[nombre]
    pl = ajustar_con_placa(S[a], ac[a], amb[a], sr_pu=1.0)
    li = ajustar_libre(S[a], ac[a], amb[a])
    lo, hi = intervalo_equivalencia(li)
    pred = predecir(S[b], amb[b], 1.0, pl["delta_r"])
    ln = ajustar_lineal(S[a], ac[a], amb[a])
    me = ajustar_media(ac[a], amb[a])
    pred_li = predecir(S[b], amb[b], li["sr_pu"], li["delta_r"])
    resid = (ac[a] - amb[a]) - pl["delta_r"] * factor_carga(S[a], 1.0)
    return {
        "mae_prueba_libre": round(float(np.mean(np.abs(ac[b] - pred_li))), 2) if b.sum() else None,
        "mae_prueba_lineal": round(float(np.mean(np.abs(ac[b] - predecir_lineal(S[b], amb[b], ln)))), 2) if b.sum() else None,
        "mae_prueba_media": round(float(np.mean(np.abs(ac[b] - amb[b] - me["elevacion_media"]))), 2) if b.sum() else None,
        "pendiente_residuo_ambiente": round(float(np.polyfit(amb[a], resid, 1)[0]), 2),
        "pendiente_ic95": redondear_o_nada(pendiente_ic95(amb[a], resid), 2),
        "curva": [[round(x, 3), round(m, 4)] for x, _, m in li["curva"]],
        "dias_ajuste": int(a.sum()), "dias_prueba": int(b.sum()),
        "recorrido_carga_p10_p90": [round(float(np.percentile(S[a], 10)), 3),
                                    round(float(np.percentile(S[a], 90)), 3)],
        "delta_r_placa": round(pl["delta_r"], 2), "mae_ajuste": round(pl["mae"], 2),
        "mae_prueba": round(float(np.mean(np.abs(ac[b] - pred))), 2) if b.sum() else None,
        "sr_libre": round(li["sr_pu"], 2), "intervalo": [round(lo, 2), round(hi, 2)],
        "sr_libre_ecm": round(sr_por_ecm(S[a], ac[a], amb[a]), 2),
        "en_el_borde": li["en_el_borde"],
        "placa_en_intervalo": bool(lo <= 1.0 <= hi),
        "ancho_relativo": round((hi - lo) / li["sr_pu"], 2),
        "referencia_placa_pu_onan": round(placa_pu, 3),
    }


def veredicto(r):
    if r["dias_ajuste"] < 30:
        return "datos insuficientes"
    if r["en_el_borde"] or r["ancho_relativo"] > 1.0:
        return "no identificable"
    if r["placa_en_intervalo"]:
        return "identificada, concuerda con la placa"
    return "identificada, no concuerda con la placa"


def sensibilidad_R(fe, S, ac, amb, per, nombre):
    """Δθ_R con la placa fija, potencia libre y veredicto para varios valores de R."""
    import generar_datos as G
    a = per == 0
    b = np.array([(x >= "2025-01-01") and (x < FALLA_INICIO.isoformat()) for x in fe])
    out = {}
    for etiqueta, R in (("3.2", R_NOMINAL), ("4.0", 4.0), ("5.0", 5.0),
                        ("simulado", float(G.MAQUINAS[nombre]["R"]))):
        f = factor_carga(S[a], 1.0, R=R)
        delta = delta_optimo(ac[a] - amb[a], f)
        li = ajustar_libre(S[a], ac[a], amb[a], R=R)
        lo, hi = intervalo_equivalencia(li)
        r = {"R": R, "delta_r_placa": round(delta, 2),
             "sesgo_pct": round(100 * (delta / VERDAD[nombre] - 1), 1),
             "mae_prueba": round(float(np.mean(np.abs(ac[b] - predecir(S[b], amb[b], 1.0, delta, R=R)))), 2),
             "sr_libre": round(li["sr_pu"], 2), "intervalo": [round(lo, 2), round(hi, 2)],
             "en_el_borde": li["en_el_borde"], "placa_en_intervalo": bool(lo <= 1.0 <= hi),
             "ancho_relativo": round((hi - lo) / li["sr_pu"], 2), "dias_ajuste": int(a.sum())}
        r["veredicto"] = veredicto(r)
        out[etiqueta] = r
    return out


def sensibilidad(datos):
    tabla = {}
    for n in MAQUINAS:
        filas = datos[n]
        base = identificar(*preparar(filas, BASE, n), n, BASE)
        base["veredicto"] = veredicto(base)
        base["verdad"] = {"sr_pu": 1.0, "delta_r_onan": VERDAD[n]}
        # Efecto de usar n = 0,9 en lugar de 0,8 (limitación 2 de la memoria).
        fe, S, ac, amb, per = preparar(filas, BASE, n)
        a = per == 0
        d09 = delta_optimo(ac[a] - amb[a], factor_carga(S[a], 1.0, n=0.9))
        base["delta_r_placa_n09"] = round(d09, 2)
        base["cambio_n09_pct"] = round(100 * (d09 / base["delta_r_placa"] - 1), 1)
        # Efecto de R (limitación 2): el mismo ajuste con otros valores de R,
        # incluido el que se usó al simular cada máquina.
        base["sensibilidad_R"] = sensibilidad_R(fe, S, ac, amb, per, n)
        # Imputación del máximo que depende de la carga (apartado 4.3.5).
        d_ic = dict(BASE, faltantes="imputar_carga")
        r_ic = identificar(*preparar(filas, d_ic, n), n, d_ic)
        base["imputacion_por_carga"] = {
            "delta_r_placa": r_ic["delta_r_placa"], "sr_libre": r_ic["sr_libre"],
            "intervalo": r_ic["intervalo"], "mae_prueba": r_ic["mae_prueba"],
            "dias_ajuste": r_ic["dias_ajuste"], "veredicto": veredicto(r_ic)}
        tabla[n] = {"base": base, "variantes": []}
        for clave, valor, texto in ALTERNATIVAS:
            d = dict(BASE, **{clave: valor})
            r = identificar(*preparar(filas, d, n), n, d)
            r["veredicto"] = veredicto(r)
            r["decision"] = clave
            r["valor"] = valor
            r["texto"] = texto
            r["cambio_delta_r"] = round(r["delta_r_placa"] - base["delta_r_placa"], 2)
            tabla[n]["variantes"].append(r)
    return tabla


def faltantes(datos, verdades):
    """Cuántos días faltan, por qué, y qué pasa con cada forma de tratarlos."""
    out = {}
    for n in MAQUINAS:
        filas, verd = datos[n], verdades[n]
        cal = len(verd)
        perdidos = sum(1 for v in verd if v["dia_perdido"])
        sin_max = sum(1 for f in filas if f["aceite_max_c"] is None)
        sosp = copias_detectables(filas)
        reales = {v["fecha"] for v in verd if v["celda_copiada"]}
        detectables = {v["fecha"] for i, v in enumerate(verd)
                       if v["celda_copiada"] and not v["dia_perdido"]
                       and i > 0 and not verd[i - 1]["dia_perdido"]}
        # ¿Faltan al azar? Se compara la carga real de los días con y sin
        # máximo anotado: si el operador dejara de anotar en días calientes
        # o cargados, la diferencia sería sistemática.
        vmap = {v["fecha"]: v for v in verd}
        con = [vmap[f["fecha"]]["carga_max_real_pu"] for f in filas if f["aceite_max_c"] is not None]
        sin = [vmap[f["fecha"]]["carga_max_real_pu"] for f in filas if f["aceite_max_c"] is None]
        # Cuánto subestima la carga anotada a la real por las horas sin anotar.
        sesgo_carga = [f["carga_pu"] / vmap[f["fecha"]]["carga_max_real_pu"] - 1 for f in filas]
        res = {"dias_calendario": cal, "dias_perdidos": perdidos,
               "horas_anotadas_mediana": float(np.median([f["horas"] for f in filas])),
               "carga_anotada_menos_real_pct": round(100 * float(np.mean(sesgo_carga)), 2),
               "dias_sin_maximo": sin_max,
               "carga_media_con_maximo": round(float(np.mean(con)), 3) if con else None,
               "carga_media_sin_maximo": round(float(np.mean(sin)), 3) if sin else None,
               "copias_detectadas": len(sosp), "copias_reales": len(reales),
               "copias_acertadas": len(sosp & reales),
               # Una copia solo es detectable si el día y el anterior figuran
               # en el libro: si falta el día, la copia no se ve; si falta el
               # anterior, se copió un día que el libro no contiene.
               "copias_en_dias_perdidos": sum(1 for v in verd if v["celda_copiada"] and v["dia_perdido"]),
               "copias_de_un_dia_perdido": sum(1 for i, v in enumerate(verd)
                                               if v["celda_copiada"] and not v["dia_perdido"]
                                               and i > 0 and verd[i - 1]["dia_perdido"]),
               "copias_en_el_libro": sum(1 for v in verd if v["celda_copiada"] and not v["dia_perdido"]),
               "copias_detectables": len(detectables),
               "copias_detectables_acertadas": len(sosp & detectables),
               "copias_detectadas_pct": round(100 * len(sosp) / len(filas), 1),
               "dias_con_registro": len(filas),
               # Diferencia de medias (días con máximo - días sin máximo) con su
               # intervalo del 95 %: con la carga real y con la carga anotada,
               # que es la única que existe en un archivo real.
               "dif_carga_real_con_sin_max_ic95": diferencia_medias_ic95(con, sin),
               "dif_carga_anotada_con_sin_max_ic95": diferencia_medias_ic95(
                   [f["carga_pu"] for f in filas if f["aceite_max_c"] is not None],
                   [f["carga_pu"] for f in filas if f["aceite_max_c"] is None])}
        # Error de la imputación, medido contra el máximo verdadero.
        pares = [f["aceite_max_c"] - f["aceite_ronda_c"] for f in filas if f["aceite_max_c"] is not None]
        dif = float(np.mean(pares)) if pares else 0.0
        err = [f["aceite_ronda_c"] + dif - vmap[f["fecha"]]["aceite_real_max_c"]
               for f in filas if f["aceite_max_c"] is None]
        res["diferencia_media_max_ronda"] = round(dif, 2)
        res["error_imputacion_medio"] = round(float(np.mean(err)), 2) if err else None
        res["error_imputacion_absoluto"] = round(float(np.mean(np.abs(err))), 2) if err else None
        a_imp, b_imp = coeficientes_imputacion_carga(filas)
        err_c = [f["aceite_ronda_c"] + a_imp + b_imp * f["carga_pu"] - vmap[f["fecha"]]["aceite_real_max_c"]
                 for f in filas if f["aceite_max_c"] is None]
        res["imputacion_carga_coeficientes"] = [round(a_imp, 2), round(b_imp, 2)]
        res["error_imputacion_carga_medio"] = round(float(np.mean(err_c)), 2) if err_c else None
        res["error_imputacion_carga_absoluto"] = round(float(np.mean(np.abs(err_c))), 2) if err_c else None
        # Error del ambiente anotado frente al verdadero en la hora de la ronda.
        e_amb = [f["ambiente_c"] - vmap[f["fecha"]]["ambiente_real_ronda_c"] for f in filas]
        e_pub = [f["ambiente_diario_nasa_c"] - vmap[f["fecha"]]["ambiente_real_media_c"] for f in filas]
        res["nasa_menos_media_real_2024"] = round(float(np.mean([f["ambiente_diario_nasa_c"] - vmap[f["fecha"]]["ambiente_real_media_c"] for f in filas if f["periodo"] == 0])), 2)
        res["nasa_menos_media_real_2025"] = round(float(np.mean([f["ambiente_diario_nasa_c"] - vmap[f["fecha"]]["ambiente_real_media_c"] for f in filas if f["periodo"] == 1])), 2)
        res["ambiente_registro_sesgo"] = round(float(np.mean(e_amb)), 2)
        res["ambiente_registro_desv"] = round(float(np.std(e_amb)), 2)
        res["nasa_sesgo"] = round(float(np.mean(e_pub)), 2)
        res["nasa_desv"] = round(float(np.std(e_pub)), 2)
        amb_real = np.array([vmap[f["fecha"]]["ambiente_real_ronda_c"] for f in filas])
        res["ambiente_real_desv"] = round(float(np.std(amb_real)), 2)
        s2 = float(np.var(amb_real))
        res["fraccion_senal_ambiente_registro"] = round(s2 / (s2 + float(np.var(e_amb))), 2)
        out[n] = res
    return out


VIGILANCIA = dict(BASE, ambiente="registro")


def alertas(datos, verdades, decisiones=VIGILANCIA, k=K_ALERTA, ventana=VENTANA,
            metodo="linea_base", suavizado=7, persistencia=PERSISTENCIA, modelo="ieee"):
    """Alertas sobre el residuo del modelo ajustado en 2024.

    linea_base: media de las 7 últimas lecturas del residuo frente a la media
    y la desviación de esas mismas medias en 2024; alerta cuando la supera en
    k desviaciones durante `persistencia` lecturas seguidas.
    movil: regla de ventana móvil, residuo del día frente a la media
    y la desviación de los 30 días previos.
    modelo: de qué ajuste sale el residuo. ieee (el de la memoria), lineal
    (contraste de dos parámetros) o constante (elevación fija, sin carga).
    """
    out = {}
    for n in MAQUINAS:
        fe, S, ac, amb, per = preparar(datos[n], dict(decisiones), n)
        a = per == 0
        pl = ajustar_con_placa(S[a], ac[a], amb[a])
        if modelo == "lineal":
            res = ac - predecir_lineal(S, amb, ajustar_lineal(S[a], ac[a], amb[a]))
        elif modelo == "constante":
            res = ac - amb - ajustar_media(ac[a], amb[a])["elevacion_media"]
        else:
            res = ac - predecir(S, amb, 1.0, pl["delta_r"])
        alertas_d = []
        mu = sd = 0.0
        if metodo == "movil":
            for i in range(ventana, len(res)):
                prev = res[i - ventana:i]
                if res[i] > prev.mean() + k * prev.std(ddof=1):
                    alertas_d.append(fe[i])
        else:
            mm = np.array([res[max(0, i - suavizado + 1):i + 1].mean() for i in range(len(res))])
            ref = mm[a][suavizado:]
            mu, sd = ref.mean(), ref.std(ddof=1)
            umbral = mu + k * sd
            sobre = (mm > umbral) & ~a
            racha = np.zeros(len(res), int)
            for i in range(len(res)):
                racha[i] = racha[i - 1] + 1 if (sobre[i] and i > 0) else int(sobre[i])
            alertas_d = [fe[i] for i in range(len(res)) if racha[i] >= persistencia]  # fin regla
        ini, fin = FALLA_INICIO.isoformat(), FALLA_FIN.isoformat()
        cola = (FALLA_FIN + timedelta(days=suavizado)).isoformat()
        en_falla = [x for x in alertas_d if ini <= x < fin]
        en_cola = [x for x in alertas_d if fin <= x < cola]
        fuera = [x for x in alertas_d if not (ini <= x < cola) and x >= "2025-01-01"]
        episodios = 0
        previo = None
        for x in fuera:
            if previo is None or (date.fromisoformat(x) - date.fromisoformat(previo)).days > 3:
                episodios += 1
            previo = x
        dias_sin = sum(1 for x in fe if x >= "2025-01-01" and not (ini <= x < fin))
        vmap = {v["fecha"]: v for v in verdades[n]}
        tiene_falla = any(v["factor_falla"] > 1 for v in verdades[n])
        primera = en_falla[0] if en_falla else None
        retraso = (date.fromisoformat(primera) - FALLA_INICIO).days if primera else None
        fija = next((x for x, v in zip(fe, ac) if ini <= x < fin and v >= 75), None)
        out[n] = {"metodo": metodo, "modelo": modelo, "delta_r": round(pl["delta_r"], 2),
                  "residuo_desv_2024": round(float(res[a].std()), 2),
                  "falla_simulada": tiene_falla,
                  "alertas_total_2025": len([x for x in alertas_d if x >= "2025-01-01"]),
                  "alertas_en_falla": len(en_falla),
                  "primera_alerta_en_falla": primera,
                  "dias_desde_inicio_falla": retraso,
                  "severidad_al_detectar_pct": round(100 * (vmap[primera]["factor_falla"] - 1), 1) if primera else None,
                  "dias_antes_del_mantenimiento": (FALLA_FIN - date.fromisoformat(primera)).days if primera else None,
                  "falsas_alarmas_2025": len(fuera),
                  "episodios_falsos_2025": episodios,
                  "alertas_tras_reparacion": len(en_cola),
                  "umbral_c": round(float(mu + k * sd), 2) if metodo != "movil" else None,
                  "persistencia": persistencia,
                  "dias_2025_sin_falla": dias_sin,
                  "tasa_falsas_pct": round(100 * len(fuera) / max(1, dias_sin), 2),
                  "alarma_fija_75c": fija,
                  "residuo": [[x, round(float(r), 2)] for x, r in zip(fe, res)]}
    return out


def envejecimiento(datos, verdades):
    out = {}
    for n in MAQUINAS:
        bob = np.array([f["bobinado_max_c"] for f in datos[n] if f["bobinado_max_c"] is not None])
        pc = np.array([v["punto_caliente_max_c"] for v in verdades[n]])
        out[n] = {"dias_con_lectura": int(len(bob)),
                  "bobinado_max_medio_c": round(float(bob.mean()), 1),
                  "bobinado_max_c": round(float(bob.max()), 1),
                  "dias_eq_anio_registro": round(float(np.mean(factor_envejecimiento(bob)) * 365), 2),
                  "punto_caliente_real_max_c": round(float(pc.max()), 1),
                  "dias_eq_anio_real_max_diario": round(float(np.mean(factor_envejecimiento(pc)) * 365), 2)}
    return out


def resumen_mensual(datos):
    out = []
    for n in MAQUINAS:
        meses = {}
        for f in datos[n]:
            meses.setdefault(f["fecha"][:7], []).append(f)
        for m, fs in sorted(meses.items()):
            mx = [f["aceite_max_c"] for f in fs if f["aceite_max_c"] is not None]
            out.append({"transformador": n, "mes": m, "dias": len(fs), "dias_con_maximo": len(mx),
                        "carga_pu": round(float(np.mean([f["carga_pu"] for f in fs])), 2),
                        "ambiente_c": round(float(np.mean([f["ambiente_c"] for f in fs])), 1),
                        "aceite_max_c": round(float(np.mean(mx)), 1) if mx else None,
                        "aceite_ronda_c": round(float(np.mean([f["aceite_ronda_c"] for f in fs])), 1)})
    return out


def descripcion_simulacion():
    """Cifras descriptivas de la simulación horaria (apartado 4.1 de la memoria).
    Repite la simulación de cada máquina con la misma semilla del generador,
    porque los registros publicados solo guardan valores diarios."""
    import generar_datos as G
    horas, temp = G.leer_horario(CLIMA_HORARIO)
    dias = sorted({h.date() for h in horas})
    amb_h = temp.reshape(len(dias), 24)
    amb_dia = amb_h.mean(axis=1)
    out = {}
    for n, cfg in G.MAQUINAS.items():
        amb_sitio, carga, aceite, punto, _, _ = G.simulacion_horaria(
            n, cfg, dias, amb_h, amb_dia, G.SEMILLA)
        hmax = aceite.argmax(axis=1)
        x = carga.ravel() - carga.mean()
        y = aceite.ravel() - aceite.mean()
        corr = [float(np.corrcoef(x[:len(x) - L], y[L:])[0, 1]) for L in range(7)]
        grad = punto - aceite
        meses = {}
        for d, v in zip(dias, amb_sitio.mean(axis=1)):
            meses.setdefault((d.year, d.month), []).append(v)
        medias = [float(np.mean(v)) for v in meses.values()]
        out[n] = {
            "maximo_aceite_entre_14_y_21_h_pct": round(100 * float(np.mean((hmax >= 14) & (hmax <= 21))), 1),
            "retraso_aceite_carga_h": int(np.argmax(corr)),
            "gradiente_en_maximo_aceite_c": round(float(np.mean(grad[np.arange(len(dias)), hmax])), 1),
            "gradiente_3_a_4_h_c": round(float(np.mean(grad[:, 3:5])), 1),
            "ambiente_rango_diario_medio_c": round(float(np.mean(amb_sitio.max(axis=1) - amb_sitio.min(axis=1))), 1),
            "ambiente_rango_medias_mensuales_c": round(max(medias) - min(medias), 1),
        }
    return out


def identificacion_sin_defectos(verdades):
    """Ajuste con la carga máxima, el aceite máximo y el ambiente medio
    verdaderos de cada día de 2024, sin ningún defecto de registro. Separa el
    efecto del modelo de régimen permanente del efecto del registro."""
    import generar_datos as G
    out = {}
    for n in MAQUINAS:
        v = [x for x in verdades[n] if x["fecha"] < "2025-01-01"]
        S = np.array([x["carga_max_real_pu"] for x in v])
        ac = np.array([x["aceite_real_max_c"] for x in v])
        amb = np.array([x["ambiente_real_media_c"] for x in v])
        out[n] = {}
        for etq, R in (("3.2", R_NOMINAL), ("simulado", float(G.MAQUINAS[n]["R"]))):
            li = ajustar_libre(S, ac, amb, R=R)
            lo, hi = intervalo_equivalencia(li)
            out[n][etq] = {"R": R, "dias": len(v),
                           "delta_r_placa": round(delta_optimo(ac - amb, factor_carga(S, 1.0, R=R)), 2),
                           "sesgo_pct": round(100 * (delta_optimo(ac - amb, factor_carga(S, 1.0, R=R)) / VERDAD[n] - 1), 1),
                           "sr_libre": round(li["sr_pu"], 2), "intervalo": [round(lo, 2), round(hi, 2)]}
    return out


def componentes_diarias(nombre, tau_min=None):
    """Reconstruye la simulación horaria publicada de una máquina y separa el
    aceite de cada hora en sus dos componentes. El modelo exponencial de la
    guía es lineal, así que el aceite es la suma del ambiente filtrado con la
    constante de tiempo y de la elevación última filtrada del mismo modo.
    Para cada día devuelve, en la hora del máximo del aceite, el ambiente
    efectivo (el filtrado) y la carga efectiva (la que, en régimen permanente
    con el R de la máquina, daría la elevación filtrada), junto con la carga
    máxima y el ambiente medio del día. Con tau_min se repite la simulación
    con otra constante de tiempo; el ambiente y la carga no cambian, porque el
    simulador no usa azar."""
    import generar_datos as G
    cfg = dict(G.MAQUINAS[nombre])
    if tau_min is not None:
        cfg["tau_min"] = tau_min
    horas, temp = G.leer_horario(CLIMA_HORARIO)
    dias = sorted({h.date() for h in horas})
    amb_h = temp.reshape(len(dias), 24)
    amb, carga, aceite, _, ventila, _ = G.simulacion_horaria(
        nombre, cfg, dias, amb_h, amb_h.mean(axis=1), G.SEMILLA)
    paso = np.exp(-60.0 / cfg["tau_min"])
    amb_f = np.zeros_like(amb)
    ele_f = np.zeros_like(amb)
    xa, xe = amb[0, 0], 30.0          # el simulador arranca en ambiente + 30
    for i, d in enumerate(dias):
        ff = G.factor_falla(d, cfg)
        for h in range(24):
            if ventila[i, h]:
                K, n_exp = carga[i, h] * cfg["onan"] / cfg["onaf"], G.N_ONAF
            else:
                K, n_exp = carga[i, h], G.N_ONAN
            ult = cfg["dto_r"] * ff * ((K * K * cfg["R"] + 1) / (cfg["R"] + 1)) ** n_exp
            xa = amb[i, h] + (xa - amb[i, h]) * paso
            xe = ult + (xe - ult) * paso
            amb_f[i, h], ele_f[i, h] = xa, xe
    error_max = float(np.max(np.abs(amb_f + ele_f - aceite)))
    hmax = aceite.argmax(axis=1)
    r = np.arange(len(dias))
    u = ele_f[r, hmax] / cfg["dto_r"]
    R = cfg["R"]
    k_ef = np.sqrt(np.clip((u ** (1 / N_NOMINAL)) * (R + 1) - 1, 1e-9, None) / R)
    # Misma precisión que el archivo de verdad publicado (temperaturas con dos
    # decimales, carga con cuatro), para que el caso con ambiente medio y carga
    # máxima coincida exactamente con identificacion_sin_defectos.
    return {"fecha": [d.isoformat() for d in dias],
            "aceite_max": np.round(aceite.max(axis=1), 2), "hora_max": hmax,
            "ambiente_medio": np.round(amb.mean(axis=1), 2),
            "ambiente_efectivo": np.round(amb_f[r, hmax], 2),
            "carga_max": np.round(carga.max(axis=1), 4), "carga_efectiva": np.round(k_ef, 4),
            "error_reconstruccion_c": error_max}


def mecanismo_carga(c, a, R):
    """Por qué resumir la carga por su máximo baja la potencia estimada.
    Una diferencia uniforme entre la carga máxima y la efectiva la subiría (el
    ajuste es equivariante a la escala); lo que la baja es que la diferencia se
    reduce los días de más carga, en que el máximo del aceite llega más tarde,
    junto a la punta. Se compara el ajuste con la carga efectiva escalada por la
    mediana de la relación y se describe la relación por tercios de carga
    efectiva."""
    oil, amb = c["aceite_max"][a], c["ambiente_efectivo"][a]
    km, ke, hora = c["carga_max"][a], c["carga_efectiva"][a], c["hora_max"][a]
    rel = km / ke
    med = float(np.median(rel))
    corte = np.quantile(ke, [1 / 3, 2 / 3])
    tercios = {"bajo": ke <= corte[0], "medio": (ke > corte[0]) & (ke <= corte[1]), "alto": ke > corte[1]}
    return {"maxima_sobre_efectiva_mediana": round(med, 3),
            "sr_carga_efectiva_escalada": round(ajustar_libre(ke * med, oil, amb, R=R)["sr_pu"], 2),
            "sr_carga_efectiva": round(ajustar_libre(ke, oil, amb, R=R)["sr_pu"], 2),
            "sr_carga_maxima": round(ajustar_libre(km, oil, amb, R=R)["sr_pu"], 2),
            "tercios_carga_efectiva": {
                t: {"maxima_sobre_efectiva_mediana": round(float(np.median(rel[m])), 3),
                    "hora_max_mediana": float(np.median(hora[m]))} for t, m in tercios.items()},
            "elasticidad_maxima_efectiva": round(float(np.polyfit(np.log(ke), np.log(km), 1)[0]), 2),
            "correlacion_carga_maxima_hora_max": round(float(np.corrcoef(km, hora)[0, 1]), 2)}


def barrido_tau(taus=(90, 120, 180, 240, 300)):
    """Repite el ajuste sin defectos de 2024 con otras constantes de tiempo del
    aceite, todas las máquinas con la misma. Mide cuánto dependen del valor
    supuesto el desfase del ambiente y la potencia estimada con R = 3,2 y con
    el R de cada máquina."""
    import generar_datos as G
    out = {}
    for tau in taus:
        out[str(tau)] = {}
        for n in MAQUINAS:
            c = componentes_diarias(n, tau_min=tau)
            a = np.array([x < "2025-01-01" for x in c["fecha"]])
            oil, amb, S = c["aceite_max"][a], c["ambiente_medio"][a], c["carga_max"][a]
            out[str(tau)][n] = {
                "desfase_ambiente_c": round(float(np.mean(c["ambiente_efectivo"][a] - amb)), 2),
                "hora_max_mediana": float(np.median(c["hora_max"][a])),
                "sr_libre_R_3.2": round(ajustar_libre(S, oil, amb, R=R_NOMINAL)["sr_pu"], 2),
                "sr_libre_R_simulado": round(ajustar_libre(S, oil, amb, R=float(G.MAQUINAS[n]["R"]))["sr_pu"], 2)}
    return out


def descomposicion_sesgo(comp):
    """Ajuste sin defectos de registro en 2024 con cada combinación de ambiente
    (medio del día o efectivo) y carga (máxima o efectiva). Muestra de dónde
    sale el sesgo de Δθ_R y de la potencia estimada."""
    import generar_datos as G
    out = {}
    for n in MAQUINAS:
        c = comp[n]
        a = np.array([x < "2025-01-01" for x in c["fecha"]])
        oil = c["aceite_max"][a]
        ambientes = {"medio": c["ambiente_medio"][a], "efectivo": c["ambiente_efectivo"][a]}
        cargas = {"maxima": c["carga_max"][a], "efectiva": c["carga_efectiva"][a]}
        R_sim = float(G.MAQUINAS[n]["R"])
        casos = {}
        for ea, eb, etq_R, R in (("medio", "maxima", "3.2", R_NOMINAL),
                                 ("efectivo", "maxima", "3.2", R_NOMINAL),
                                 ("medio", "maxima", "simulado", R_sim),
                                 ("efectivo", "maxima", "simulado", R_sim),
                                 ("medio", "efectiva", "simulado", R_sim),
                                 ("efectivo", "efectiva", "simulado", R_sim)):
            amb, S = ambientes[ea], cargas[eb]
            d = delta_optimo(oil - amb, factor_carga(S, 1.0, R=R))
            li = ajustar_libre(S, oil, amb, R=R)
            casos[f"ambiente_{ea}_carga_{eb}_R_{etq_R}"] = {
                "R": R, "delta_r_placa": round(d, 2),
                "sesgo_pct": round(100 * (d / VERDAD[n] - 1), 1) + 0.0,
                "sr_libre": round(li["sr_pu"], 2)}
        out[n] = {"dias": int(a.sum()),
                  "mecanismo_carga": mecanismo_carga(c, a, R_sim),
                  "error_reconstruccion_c": float(f"{c['error_reconstruccion_c']:.1e}"),
                  "desfase_ambiente_efectivo_menos_medio_c":
                      round(float(np.mean(ambientes["efectivo"] - ambientes["medio"])), 2),
                  "hora_max_mediana": float(np.median(c["hora_max"][a])),
                  "carga_max_sobre_efectiva_mediana":
                      round(float(np.median(cargas["maxima"] / cargas["efectiva"])), 3),
                  "casos": casos}
    return out


def descomposicion_pendiente(datos, comp):
    """Separa la pendiente del residuo frente al ambiente (apartado 4.4) en tres
    sumandos exactos: el error del ambiente usado respecto del efectivo, el
    desajuste del régimen permanente con la carga anotada y el error de lectura
    del aceite. Se hace con la media pública (caso de referencia) y con el
    termómetro de la ronda (vigilancia)."""
    out = {}
    for etq, dec in (("media_publica", BASE), ("termometro", VIGILANCIA)):
        out[etq] = {}
        for n in MAQUINAS:
            c = comp[n]
            pos = {f: i for i, f in enumerate(c["fecha"])}
            fe, S, ac, amb, per = preparar(datos[n], dict(dec), n)
            a = per == 0
            idx = np.array([pos[f] for f, ok in zip(fe, a) if ok])
            eff = c["ambiente_efectivo"][idx]
            oil = c["aceite_max"][idx]
            pl = ajustar_con_placa(S[a], ac[a], amb[a])
            f = factor_carga(S[a], 1.0)
            resid = (ac[a] - amb[a]) - pl["delta_r"] * f
            partes = {"error_ambiente": eff - amb[a],
                      "desajuste_carga": (oil - eff) - pl["delta_r"] * f,
                      "lectura_aceite": ac[a] - oil}
            pend = lambda y: float(np.polyfit(amb[a], y, 1)[0])
            X = np.column_stack([np.ones(a.sum()), amb[a], f, S[a]])
            parcial = float(np.linalg.lstsq(X, resid, rcond=None)[0][1])
            total = pend(resid)
            ic = pendiente_ic95(amb[a], resid)
            out[etq][n] = {"dias": int(a.sum()),
                           "pendiente_total": round(total, 2),
                           "intervalo_95": [round(total - ic, 2), round(total + ic, 2)],
                           **{"pendiente_" + k: round(pend(v), 2) for k, v in partes.items()},
                           "suma_comprobacion": round(sum(pend(v) for v in partes.values()), 2),
                           "pendiente_parcial_con_carga": round(parcial, 2),
                           "correlacion_carga_ambiente": round(float(np.corrcoef(S[a], amb[a])[0, 1]), 2),
                           "correlacion_elevacion_efectiva_ambiente":
                               round(float(np.corrcoef(oil - eff, amb[a])[0, 1]), 2),
                           "correlacion_factor_carga_anotada_ambiente":
                               round(float(np.corrcoef(f, amb[a])[0, 1]), 2),
                           "ambiente_usado_menos_medio_real_c":
                               round(float(np.mean(amb[a] - c["ambiente_medio"][idx])), 2)}
    return out


def termino_independiente(datos):
    """Ajuste con un término independiente además de Δθ_R, en el caso de
    referencia. Con un año de carga en una franja estrecha, los dos
    estimadores quedan casi perfectamente correlacionados."""
    out = {}
    for n in MAQUINAS:
        fe, S, ac, amb, per = preparar(datos[n], dict(BASE), n)
        a = per == 0
        f = factor_carga(S[a], 1.0)
        y = ac[a] - amb[a]
        X = np.column_stack([np.ones(a.sum()), f])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ b
        cov = float(r @ r) / (len(y) - 2) * np.linalg.inv(X.T @ X)
        out[n] = {"termino_c": round(float(b[0]), 2),
                  "termino_ic95": round(1.96 * float(np.sqrt(cov[0, 0])), 2),
                  "delta_r": round(float(b[1]), 2),
                  "delta_r_ic95": round(1.96 * float(np.sqrt(cov[1, 1])), 2),
                  "correlacion_estimadores": round(float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])), 3)}
    return out


def escala_carga(datos, sens):
    """Las decisiones de carga media y placa ONAF multiplican la carga por un
    factor. Como el ajuste libre es equivariante a la escala de la carga, la
    potencia estimada se multiplica por el mismo factor."""
    out = {}
    for n in MAQUINAS:
        f = [x for x in datos[n] if x["periodo"] == 0 and x["aceite_max_c"] is not None
             and x["ambiente_diario_nasa_c"] is not None]
        ratio = float(np.median([x["carga_media_pu"] / x["carga_pu"] for x in f]))
        base = sens[n]["base"]["sr_libre"]
        var = {v["decision"]: v for v in sens[n]["variantes"]}
        out[n] = {"sr_base": base,
                  "sr_onaf": var["referencia"]["sr_libre"],
                  "sr_base_entre_1_25": round(base / ONAN_ONAF[n], 3),
                  "sr_carga_media": var["carga"]["sr_libre"],
                  "media_sobre_maxima_anotada_mediana": round(ratio, 3),
                  "sr_base_por_media_sobre_maxima": round(base * ratio, 3)}
    return out


CAMPOS_REGISTRO = ("cobertura_horas", "anota_maximo", "ambiente_defectuoso", "copia_celdas")


def contrafactual_registro(semilla, carpeta):
    """Intercambia la calidad del registro de T1 y T2 sin tocar la máquina, la
    carga ni el clima, y repite la vigilancia. Aísla el efecto del registro en
    la diferencia de detección entre las dos máquinas."""
    import generar_datos as G
    original = {n: dict(G.MAQUINAS[n]) for n in ("T1", "T2")}
    try:
        for c in CAMPOS_REGISTRO:
            G.MAQUINAS["T1"][c], G.MAQUINAS["T2"][c] = original["T2"][c], original["T1"][c]
        G.main(semilla=semilla, salida=carpeta, mostrar=False)
    finally:
        for n in ("T1", "T2"):
            G.MAQUINAS[n].clear()
            G.MAQUINAS[n].update(original[n])
    datos = {n: leer(os.path.join(carpeta, f"{n}.csv")) for n in MAQUINAS}
    verd = {n: leer(os.path.join(carpeta, f"{n}_verdad.csv")) for n in MAQUINAS}
    r = alertas(datos, verd)
    return {"T1_con_registro_de_T2": r["T1"]["dias_desde_inicio_falla"],
            "T2_con_registro_de_T1": r["T2"]["dias_desde_inicio_falla"],
            "T1_residuo_desv_2024": r["T1"]["residuo_desv_2024"],
            "T2_residuo_desv_2024": r["T2"]["residuo_desv_2024"]}


def residuo_medio_mensual(alr):
    out = {}
    for n, r in alr.items():
        meses = {}
        for x, v in r["residuo"]:
            meses.setdefault(x[:7], []).append(v)
        out[n] = {m: round(float(np.mean(v)), 2) for m, v in sorted(meses.items())}
    return out


def prioridad(datos, verdades, sens, falt, alr):
    tabla = []
    for n in MAQUINAS:
        filas = datos[n]
        bob = np.array([f["bobinado_max_c"] for f in filas if f["bobinado_max_c"] is not None])
        faa = float(np.mean(factor_envejecimiento(bob)) * 365) if len(bob) else None
        tabla.append({
            "transformador": n,
            "veredicto_identificacion": sens[n]["base"]["veredicto"],
            "calidad_ambiente_fraccion_senal": falt[n]["fraccion_senal_ambiente_registro"],
            "dias_con_maximo_pct": round(100 * (1 - falt[n]["dias_sin_maximo"] / len(filas)), 1),
            "alertas_2025": alr[n]["alertas_total_2025"],
            "primera_alerta_en_falla": alr[n]["primera_alerta_en_falla"],
            "bobinado_max_registrado_c": float(bob.max()) if len(bob) else None,
            "dias_equivalentes_envejecimiento_anio": round(faa, 1) if faa else None,
        })
    return tabla


def main():
    os.makedirs(SALIDA, exist_ok=True)
    datos = {n: leer(os.path.join(DATOS, f"{n}.csv")) for n in MAQUINAS}
    verd = {n: leer(os.path.join(DATOS, f"{n}_verdad.csv")) for n in MAQUINAS}
    sens = sensibilidad(datos)
    falt = faltantes(datos, verd)
    alr = alertas(datos, verd)
    alr_pub = alertas(datos, verd, dict(BASE))
    alr_ant = alertas(datos, verd, k=2.5, persistencia=1)
    alr_mov = alertas(datos, verd, metodo="movil")
    alr_lin = alertas(datos, verd, modelo="lineal")
    alr_cte = alertas(datos, verd, modelo="constante")
    import tempfile
    contraf = contrafactual_registro(None, tempfile.mkdtemp())
    comp = {n: componentes_diarias(n) for n in MAQUINAS}
    pri = prioridad(datos, verd, sens, falt, alr)
    env = envejecimiento(datos, verd)
    mensual = resumen_mensual(datos)
    descr = descripcion_simulacion()
    resultado = {"sensibilidad": sens, "faltantes": falt,
                 "alertas": {n: {k: v for k, v in r.items() if k != "residuo"} for n, r in alr.items()},
                 "alertas_ambiente_diario": {n: {k: v for k, v in r.items() if k != "residuo"}
                                             for n, r in alr_pub.items()},
                 "alertas_sin_persistencia_k25": {n: {k: v for k, v in r.items() if k != "residuo"}
                                                  for n, r in alr_ant.items()},
                 "alertas_regla_movil": {n: {k: v for k, v in r.items() if k != "residuo"}
                                         for n, r in alr_mov.items()},
                 "alertas_residuo_lineal": {n: {k: v for k, v in r.items() if k != "residuo"}
                                            for n, r in alr_lin.items()},
                 "alertas_residuo_constante": {n: {k: v for k, v in r.items() if k != "residuo"}
                                               for n, r in alr_cte.items()},
                 "contrafactual_registro": contraf,
                 "identificacion_sin_defectos": identificacion_sin_defectos(verd),
                 "descomposicion_sesgo": descomposicion_sesgo(comp),
                 "descomposicion_pendiente": descomposicion_pendiente(datos, comp),
                 "escala_carga": escala_carga(datos, sens),
                 "termino_independiente": termino_independiente(datos),
                 "barrido_tau": barrido_tau(),
                 "residuo_mensual": residuo_medio_mensual(alr),
                 "prioridad": pri, "envejecimiento": env,
                 "resumen_mensual": mensual,
                 "descripcion_simulacion": descr}
    with open(os.path.join(SALIDA, "resultados.json"), "w", encoding="utf-8") as fh:
        json.dump(resultado, fh, indent=1, ensure_ascii=False)
    return resultado, alr



# ---------------------------------------------------------------- robustez

VARIANTES_ALERTA = [(k, p) for k in (2.5, 3.0) for p in (1, 3, 5, 7)]
SEMILLAS_SELECCION = range(1, 101)
SEMILLAS_EVALUACION = range(101, 201)


def _una_simulacion(semilla, carpeta):
    import generar_datos as G
    G.main(semilla=semilla, salida=carpeta, mostrar=False)
    datos = {n: leer(os.path.join(carpeta, f"{n}.csv")) for n in MAQUINAS}
    verd = {n: leer(os.path.join(carpeta, f"{n}_verdad.csv")) for n in MAQUINAS}
    return datos, verd


def _resumen_alertas(r):
    return {n: [r[n]["dias_desde_inicio_falla"], r[n]["falsas_alarmas_2025"],
                r[n]["severidad_al_detectar_pct"], r[n]["alertas_en_falla"],
                r[n]["alertas_total_2025"]] for n in MAQUINAS}


def _tabla_variante(filas):
    """filas: lista, una por simulación, de
    {maquina: [det, falsas, severidad, n_en_falla, alertas_2025]}.
    En T3, sin falla, cuenta cualquier alerta de 2025; en T1 y T2, las alertas
    fuera de la falla y de la semana que sigue a la reparación."""
    N = len(filas)
    d2 = [f["T2"][0] for f in filas if f["T2"][0] is not None]
    d1 = [f["T1"][0] for f in filas if f["T1"][0] is not None]
    return {"n": N,
            "T2_detecta_pct": 100 * len(d2) / N,
            "T2_mediana": float(np.median(d2)) if d2 else None,
            "T2_p10_p90": [float(x) for x in np.percentile(d2, [10, 90])] if d2 else None,
            "T1_detecta_pct": 100 * len(d1) / N,
            "T1_mediana": float(np.median(d1)) if d1 else None,
            "T1_p10_p90": [float(x) for x in np.percentile(d1, [10, 90])] if d1 else None,
            "T3_simulaciones_con_alerta_pct": 100 * sum(1 for f in filas if f["T3"][4] > 0) / N,
            "T2_simulaciones_con_falsa_pct": 100 * sum(1 for f in filas if f["T2"][1] > 0) / N,
            "T1_simulaciones_con_falsa_pct": 100 * sum(1 for f in filas if f["T1"][1] > 0) / N}


def elegir_regla(tabla):
    """Criterio fijado antes de mirar los resultados: como mucho un 10 % de
    simulaciones con alguna alerta en 2025 en la máquina sana y detección en T2 en al menos el 95 %
    de las simulaciones; entre las que cumplen, la de detección más temprana."""
    validas = [(v["T2_mediana"], v["T3_simulaciones_con_alerta_pct"], clave) for clave, v in tabla.items()
               if v["T3_simulaciones_con_alerta_pct"] <= 10 and v["T2_detecta_pct"] >= 95]
    return sorted(validas)[0][2]


def wilson(k, n, z=1.96):
    """Intervalo de Wilson del 95 % para una proporción, en porcentaje."""
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    semi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (centro - semi), 1), round(100 * (centro + semi), 1)]


def mcnemar_exacta(b, c):
    """Valor p bilateral exacto de McNemar con b y c pares discordantes."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ventana_vigilada(n, suavizado=7):
    """Días de 2025 en que una alerta de la máquina n cuenta como falsa."""
    total = (date(2026, 1, 1) - date(2025, 1, 1)).days
    if n == "T3":
        return total
    return total - (FALLA_FIN + timedelta(days=suavizado) - FALLA_INICIO).days


def falsas_alarmas_pareadas(ieee, lineal):
    """Compara, simulación a simulación, si el residuo del modelo IEEE y el del
    ajuste lineal dan alguna falsa alarma. Mismas simulaciones y misma regla."""
    out = {}
    for n in MAQUINAS:
        col = 4 if n == "T3" else 1
        a = np.array([f[n][col] > 0 for f in ieee])
        b = np.array([f[n][col] > 0 for f in lineal])
        N = len(a)
        dias = ventana_vigilada(n)
        p = a.mean()
        out[n] = {"n": N, "ventana_dias": dias,
                  "ieee_pct": round(100 * p, 1), "ieee_wilson95": wilson(int(a.sum()), N),
                  "lineal_pct": round(100 * b.mean(), 1), "lineal_wilson95": wilson(int(b.sum()), N),
                  "solo_lineal": int(np.sum(~a & b)), "solo_ieee": int(np.sum(a & ~b)),
                  "p_mcnemar": round(mcnemar_exacta(int(np.sum(~a & b)), int(np.sum(a & ~b))), 3),
                  "ieee_pct_equivalente_365_dias": round(100 * (1 - (1 - p) ** (365 / dias)), 1)}
    return out


def robustez():
    import tempfile
    import warnings
    warnings.simplefilter("ignore")
    carpeta = tempfile.mkdtemp()
    sel = {str(v): [] for v in VARIANTES_ALERTA}
    for s in SEMILLAS_SELECCION:
        datos, verd = _una_simulacion(s, carpeta)
        for k, p in VARIANTES_ALERTA:
            sel[str((k, p))].append(_resumen_alertas(alertas(datos, verd, k=k, persistencia=p)))
    tabla_sel = {clave: _tabla_variante(f) for clave, f in sel.items()}
    elegida = elegir_regla(tabla_sel)

    ident = {n: [] for n in MAQUINAS}
    alr_ref, alr_ant, alr_pub, alr_mov = [], [], [], []
    alr_lin, alr_cte, contraf = [], [], []
    carpeta_cf = tempfile.mkdtemp()
    for s in SEMILLAS_EVALUACION:
        datos, verd = _una_simulacion(s, carpeta)
        sens = sensibilidad(datos)
        for n in MAQUINAS:
            b = sens[n]["base"]
            fila = {"concuerda": b["veredicto"] == "identificada, concuerda con la placa",
                    "delta_r": b["delta_r_placa"], "sr": b["sr_libre"],
                    "mae": b["mae_prueba"], "mae_media": b["mae_prueba_media"],
                    "mae_lineal": b["mae_prueba_lineal"],
                    "imputar_carga": b["imputacion_por_carga"]["veredicto"],
                    "dr_imputar_carga": b["imputacion_por_carga"]["delta_r_placa"]}
            for etq, v in b["sensibilidad_R"].items():
                fila["R_" + etq] = v["veredicto"]
                fila["dr_R_" + etq] = v["delta_r_placa"]
            for v in sens[n]["variantes"]:
                fila[v["decision"] + "_" + v["valor"]] = v["veredicto"]
                fila["dr_" + v["decision"] + "_" + v["valor"]] = v["delta_r_placa"]
            ident[n].append(fila)
        alr_ref.append(_resumen_alertas(alertas(datos, verd)))
        alr_ant.append(_resumen_alertas(alertas(datos, verd, k=2.5, persistencia=1)))
        alr_pub.append(_resumen_alertas(alertas(datos, verd, dict(BASE))))
        alr_mov.append(_resumen_alertas(alertas(datos, verd, metodo="movil")))
        alr_lin.append(_resumen_alertas(alertas(datos, verd, modelo="lineal")))
        alr_cte.append(_resumen_alertas(alertas(datos, verd, modelo="constante")))
        cf = contrafactual_registro(s, carpeta_cf)
        cf["T1_original"] = alr_ref[-1]["T1"][0]
        cf["T2_original"] = alr_ref[-1]["T2"][0]
        contraf.append(cf)

    res_ident = {}
    for n in MAQUINAS:
        f = ident[n]
        N = len(f)
        r = {"concuerda_pct": 100 * sum(x["concuerda"] for x in f) / N,
             "delta_r_mediana": float(np.median([x["delta_r"] for x in f])),
             "delta_r_min_max": [float(min(x["delta_r"] for x in f)), float(max(x["delta_r"] for x in f))],
             "sr_mediana": float(np.median([x["sr"] for x in f])),
             "sr_p10_p90": [float(v) for v in np.percentile([x["sr"] for x in f], [10, 90])],
             "mae_mediana": float(np.median([x["mae"] for x in f])),
             "mae_media_mediana": float(np.median([x["mae_media"] for x in f])),
             "mejor_que_constante_pct": 100 * sum(x["mae"] < x["mae_media"] for x in f) / N,
             "mejor_o_igual_que_lineal_pct": 100 * sum(x["mae"] <= x["mae_lineal"] for x in f) / N,
             "sr_valores": [x["sr"] for x in f]}
        for clave in ("aceite_ronda", "carga_media", "referencia_onaf", "ambiente_registro",
                      "faltantes_imputar", "copias_quitar", "cobertura_completa"):
            r["concuerda_pct_" + clave] = 100 * sum(x[clave] == "identificada, concuerda con la placa" for x in f) / N
            r["cambio_delta_r_mediana_" + clave] = float(np.median([x["dr_" + clave] - x["delta_r"] for x in f]))
        r["concuerda_pct_imputar_carga"] = 100 * sum(x["imputar_carga"] == "identificada, concuerda con la placa" for x in f) / N
        r["cambio_delta_r_mediana_imputar_carga"] = float(np.median([x["dr_imputar_carga"] - x["delta_r"] for x in f]))
        for etq in ("3.2", "4.0", "5.0", "simulado"):
            r["concuerda_pct_R_" + etq] = 100 * sum(x["R_" + etq] == "identificada, concuerda con la placa" for x in f) / N
            r["delta_r_mediana_R_" + etq] = float(np.median([x["dr_R_" + etq] for x in f]))
        res_ident[n] = r

    def mediana(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    res_cf = {"n": len(contraf),
              "T1_original_mediana": mediana([c["T1_original"] for c in contraf]),
              "T1_con_registro_de_T2_mediana": mediana([c["T1_con_registro_de_T2"] for c in contraf]),
              "T1_con_registro_de_T2_detecta_pct": 100 * sum(c["T1_con_registro_de_T2"] is not None for c in contraf) / len(contraf),
              "T2_original_mediana": mediana([c["T2_original"] for c in contraf]),
              "T2_con_registro_de_T1_mediana": mediana([c["T2_con_registro_de_T1"] for c in contraf]),
              "T2_con_registro_de_T1_detecta_pct": 100 * sum(c["T2_con_registro_de_T1"] is not None for c in contraf) / len(contraf),
              "T1_ahorro_mediana_pareada": mediana([c["T1_original"] - c["T1_con_registro_de_T2"] for c in contraf
                                                     if c["T1_original"] is not None and c["T1_con_registro_de_T2"] is not None]),
              "T2_retraso_mediana_pareada": mediana([c["T2_con_registro_de_T1"] - c["T2_original"] for c in contraf
                                                      if c["T2_original"] is not None and c["T2_con_registro_de_T1"] is not None]),
              "T1_con_registro_de_T2_menos_T2_mediana_pareada": mediana(
                  [c["T1_con_registro_de_T2"] - c["T2_original"] for c in contraf
                   if c["T1_con_registro_de_T2"] is not None and c["T2_original"] is not None])}

    def detalle(filas):
        t = _tabla_variante(filas)
        for n in ("T1", "T2"):
            sev = [f[n][2] for f in filas if f[n][2] is not None]
            t[n + "_severidad_mediana"] = float(np.median(sev)) if sev else None
            t[n + "_alertas_en_falla_mediana"] = float(np.median([f[n][3] for f in filas]))
        t["T1_menos_T2_mediana"] = float(np.median([f["T1"][0] - f["T2"][0] for f in filas
                                                    if f["T1"][0] is not None and f["T2"][0] is not None]))
        t["detecciones_T1"] = [f["T1"][0] for f in filas]
        t["detecciones_T2"] = [f["T2"][0] for f in filas]
        return t

    out = {"semillas_seleccion": [min(SEMILLAS_SELECCION), max(SEMILLAS_SELECCION)],
           "semillas_evaluacion": [min(SEMILLAS_EVALUACION), max(SEMILLAS_EVALUACION)],
           "seleccion_regla": tabla_sel, "regla_elegida": elegida,
           "regla_en_uso": str((K_ALERTA, PERSISTENCIA)),
           "identificacion": res_ident,
           "alertas_regla_elegida": detalle(alr_ref),
           "alertas_regla_sin_persistencia": detalle(alr_ant),
           "alertas_ambiente_publico": detalle(alr_pub),
           "alertas_ventana_movil": detalle(alr_mov),
           "alertas_residuo_lineal": detalle(alr_lin),
           "alertas_residuo_constante": detalle(alr_cte),
           "contrafactual_registro": res_cf,
           "falsas_alarmas_ieee_frente_lineal": falsas_alarmas_pareadas(alr_ref, alr_lin)}
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "robustez.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    if elegida != out["regla_en_uso"]:
        print("AVISO: la regla elegida", elegida, "no coincide con la que usa el análisis", out["regla_en_uso"])
    return out


# ---------------------------------------------------------------- figuras

COLOR = {"T1": "#1f6fb4", "T2": "#c2600a", "T3": "#8f3f8f"}
TINTA, SUAVE = "#2b2b2b", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": SUAVE, "axes.labelcolor": TINTA,
                     "xtick.color": SUAVE, "ytick.color": SUAVE})


def limpiar(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)


def figura_residuo(datos, verd):
    alr = alertas(datos, verd)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True)
    for ax, n in zip(axes, MAQUINAS):
        fe = [date.fromisoformat(x) for x, _ in alr[n]["residuo"]]
        r = np.array([v for _, v in alr[n]["residuo"]])
        mm = np.array([r[max(0, i - 6):i + 1].mean() for i in range(len(r))])
        ax.plot(fe, r, ".", ms=1.8, color="#bdbdbd", label="residuo diario")
        ax.plot(fe, mm, color=COLOR[n], lw=1.2, label="media de 7 lecturas")
        ax.axhline(alr[n]["umbral_c"], color=TINTA, lw=0.8, ls="--", label=f"umbral (media + {K_ALERTA:g} σ de 2024)".replace(".", ","))
        if alr[n]["falla_simulada"]:
            ax.axvspan(FALLA_INICIO, FALLA_FIN, color="#f2d7c9", alpha=0.6, lw=0,
                       label="falla de refrigeración simulada")
        if alr[n]["primera_alerta_en_falla"]:
            p = date.fromisoformat(alr[n]["primera_alerta_en_falla"])
            ax.annotate(f"primera alerta: día {alr[n]['dias_desde_inicio_falla']}",
                        xy=(p, alr[n]["umbral_c"]), xytext=(p, alr[n]["umbral_c"] + 4.5),
                        fontsize=8, color=TINTA, ha="center",
                        arrowprops=dict(arrowstyle="-", color=SUAVE, lw=0.6))
        ax.axvline(date(2025, 1, 1), color=SUAVE, lw=0.6)
        ax.set_ylabel(f"{n}\nresiduo (°C)")
        ax.set_ylim(-8, 12)
        limpiar(ax)
    axes[0].text(date(2024, 6, 15), 10.2, "ajuste", color=SUAVE, fontsize=8, ha="center")
    axes[0].text(date(2025, 6, 15), 10.2, "vigilancia", color=SUAVE, fontsize=8, ha="center")
    axes[1].legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "residuo_alertas.png"), dpi=200)
    plt.close(fig)


def figura_sensibilidad(res):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.9), sharey=True)
    etiquetas = ["Caso de referencia"] + [
        {"aceite": "Aceite: ronda", "carga": "Carga: media", "referencia": "Placa: ONAF",
         "ambiente": None, "faltantes": "Faltantes: imputar",
         "copias": "Copias: quitar", "cobertura": "Solo ≥18 h"}[v["decision"]]
        or {"registro": "Ambiente: termómetro", "publico": "Ambiente: horario ronda"}[v["valor"]]
        for v in res["sensibilidad"]["T1"]["variantes"]]
    for ax, n in zip(axes, MAQUINAS):
        filas = [res["sensibilidad"][n]["base"]] + res["sensibilidad"][n]["variantes"]
        for i, f in enumerate(filas):
            y = len(filas) - 1 - i
            if f["veredicto"] == "datos insuficientes":
                ax.text(1.0, y, "pocos días", fontsize=7, color=SUAVE, ha="center", va="center")
                continue
            ok = f["placa_en_intervalo"]
            c = COLOR[n] if ok else "#9a9a9a"
            ax.plot(f["intervalo"], [y, y], color=c, lw=2.2, solid_capstyle="butt")
            ax.plot(f["sr_libre"], y, "o", color=c, ms=4.5,
                    mfc=c if ok else "white")
        ax.axvline(1.0, color=TINTA, lw=0.8, ls="--")
        ax.set_title(n, fontsize=9.5, color=TINTA)
        ax.set_xlim(0.5, 1.8)
        limpiar(ax)
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
    fig.supxlabel("$S_R$ estimada, en p.u. de la placa usada como base (línea discontinua = placa)", fontsize=9, color=TINTA)
    axes[0].set_yticks(range(len(etiquetas)))
    axes[0].set_yticklabels(etiquetas[::-1])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "sensibilidad_decisiones.png"), dpi=200)
    plt.close(fig)


def figura_clima_carga(datos, verd):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    v = verd["T2"]
    fe = [date.fromisoformat(x["fecha"]) for x in v]
    axes[0].plot(fe, [x["ambiente_real_media_c"] for x in v], color="#6b8fb3", lw=0.8)
    axes[0].set_ylabel("ambiente medio diario (°C)")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    limpiar(axes[0])
    for n in MAQUINAS:
        c = [x["carga_max_real_pu"] for x in verd[n]]
        axes[1].hist(c, bins=40, histtype="step", color=COLOR[n], lw=1.2, label=n)
    axes[1].set_xlabel("carga máxima diaria (p.u. ONAN)")
    axes[1].set_ylabel("días")
    axes[1].legend(frameon=False, fontsize=8)
    limpiar(axes[1])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "clima_y_carga.png"), dpi=200)
    plt.close(fig)




def figura_curvas(res):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for n in MAQUINAS:
        c = np.array(res["sensibilidad"][n]["base"]["curva"])
        ax.plot(c[:, 0], c[:, 1] / c[:, 1].min(), color=COLOR[n], lw=1.3, label=n)
        lo, hi = res["sensibilidad"][n]["base"]["intervalo"]
    ax.axhline(1.02, color=SUAVE, lw=0.7, ls=":")
    ax.text(2.95, 1.025, "mínimo + 2 %", fontsize=7.5, color=SUAVE, ha="right", va="bottom")
    ax.axvline(1.0, color=TINTA, lw=0.8, ls="--")
    ax.set_xlim(0.3, 3.0)
    ax.set_ylim(0.98, 1.6)
    ax.set_xlabel("potencia nominal supuesta $S_R$ (p.u. de la placa ONAN)")
    ax.set_ylabel("error absoluto medio / mínimo")
    ax.legend(frameon=False, fontsize=8)
    limpiar(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "curva_sr.png"), dpi=200)
    plt.close(fig)


def figura_cadena():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def caja(x, y, w, h, texto, color="#f3f3f3"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color, ec=SUAVE, lw=0.7))
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=7.6, color=TINTA)

    def flecha(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=SUAVE, lw=0.8))

    caja(2, 46, 26, 10, "Informes de pruebas\n(placa ONAN/ONAF)", "#e8eef6")
    caja(37, 46, 26, 10, "Clima público\nOpen-Meteo · NASA POWER", "#e8eef6")
    caja(72, 46, 26, 10, "Modelo IEEE C57.91\n+ parámetros supuestos", "#e8eef6")
    caja(30, 30, 40, 9, "Simulación horaria: carga, aceite y punto caliente\n+ falla de refrigeración en T1 y T2")
    caja(30, 16, 40, 9, "Defectos del libro de registro\nredondeo · días perdidos · copias · termómetro")
    caja(2, 1, 28, 9, "Identificación\n(placa fija y libre)", "#f6ece6")
    caja(36, 1, 28, 9, "Sensibilidad a cada\ndecisión de análisis", "#f6ece6")
    caja(70, 1, 28, 9, "Residuo y alertas\n→ prioridad de mantenimiento", "#f6ece6")
    for x in (15, 50, 85):
        flecha(x, 45.5, 50 if x == 50 else (40 if x == 15 else 60), 39.5)
    flecha(50, 29.5, 50, 25.5)
    for x in (16, 50, 84):
        flecha(50, 15.5, x, 10.5)
    ax.text(73, 20.5, "registros diarios\npublicables", fontsize=7, color=SUAVE, ha="left", va="center")
    ax.text(73, 34.5, "verdad conocida\n(archivo aparte)", fontsize=7, color=SUAVE, ha="left", va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "cadena.png"), dpi=200)
    plt.close(fig)




def figura_semana(datos, verd):
    """Una semana de la simulación horaria de T2, con lo que anota el operador."""
    import generar_datos as G
    horas, temp = G.leer_horario(CLIMA_HORARIO)
    dias = sorted({h.date() for h in horas})
    amb_h = temp.reshape(len(dias), 24)
    amb_sitio, carga, aceite, punto, _, _ = G.simulacion_horaria(
        "T2", G.MAQUINAS["T2"], dias, amb_h, amb_h.mean(axis=1), G.SEMILLA)
    i0 = dias.index(date(2024, 3, 4))
    sl = slice(i0, i0 + 7)
    t = np.arange(7 * 24) / 24.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.6]})
    a1.plot(t, carga[sl].ravel(), color=COLOR["T2"], lw=1.1)
    a1.set_ylabel("carga (p.u.)")
    limpiar(a1)
    a2.plot(t, punto[sl].ravel(), color="#b04a4a", lw=1.0, label="punto caliente")
    a2.plot(t, aceite[sl].ravel(), color=COLOR["T2"], lw=1.2, label="aceite")
    a2.plot(t, amb_sitio[sl].ravel(), color="#6b8fb3", lw=0.9, label="ambiente")
    vmap = {v["fecha"]: v for v in verd["T2"]}
    for k in range(7):
        d = dias[i0 + k].isoformat()
        v = vmap[d]
        h = v["hora_ronda"]
        a2.plot(k + h / 24.0, v["aceite_real_ronda_c"], "o", ms=4, mfc="white", mec=TINTA, mew=0.8)
        jm = int(np.argmax(aceite[i0 + k]))
        a2.plot(k + jm / 24.0, aceite[i0 + k, jm], "v", ms=5, color=TINTA)
    a2.plot([], [], "o", ms=4, mfc="white", mec=TINTA, label="lectura de ronda")
    a2.plot([], [], "v", ms=5, color=TINTA, label="máximo del día")
    a2.set_ylabel("temperatura (°C)")
    a2.set_xlabel("días desde el lunes 4 de marzo de 2024")
    a2.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    a2.set_ylim(18, 92)
    limpiar(a2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "semana.png"), dpi=200)
    plt.close(fig)


def figura_elevacion(datos):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    res = json.load(open(os.path.join(SALIDA, "resultados.json"), encoding="utf-8"))
    for ax, n in zip(axes, MAQUINAS):
        fe, S, ac, am, per = preparar(datos[n], BASE, n)
        a = per == 0
        ax.plot(S[a], (ac - am)[a], ".", ms=2.5, color=COLOR[n], alpha=0.6)
        x = np.linspace(0.2, 1.0, 100)
        dr = res["sensibilidad"][n]["base"]["delta_r_placa"]
        ax.plot(x, dr * factor_carga(x, 1.0), color=TINTA, lw=1.0)
        ax.set_title(n, fontsize=9.5, color=TINTA)
        ax.set_xlim(0.2, 1.0)
        limpiar(ax)
    axes[0].set_ylabel("aceite máximo − ambiente (°C)")
    fig.supxlabel("carga máxima del día (p.u. de la placa ONAN)", fontsize=9, color=TINTA)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "elevacion_vs_carga.png"), dpi=200)
    plt.close(fig)


def figura_max_ronda(datos):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for n in MAQUINAS:
        fs = [f for f in datos[n] if f["aceite_max_c"] is not None]
        S = np.array([f["carga_pu"] for f in fs])
        d = np.array([f["aceite_max_c"] - f["aceite_ronda_c"] for f in fs])
        ax.plot(S, d, ".", ms=2.2, alpha=0.35, color=COLOR[n])
        bins = np.linspace(0.35, 0.85, 11)
        c = 0.5 * (bins[1:] + bins[:-1])
        m = [np.mean(d[(S >= bins[i]) & (S < bins[i + 1])]) if ((S >= bins[i]) & (S < bins[i + 1])).sum() > 5 else np.nan
             for i in range(len(c))]
        ax.plot(c, m, "-", color=COLOR[n], lw=1.6, label=n)
    ax.set_xlabel("carga máxima del día (p.u. de la placa ONAN)")
    ax.set_ylabel("máximo − ronda (°C)")
    ax.set_xlim(0.3, 0.9)
    ax.legend(frameon=False, fontsize=8)
    limpiar(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "max_vs_ronda.png"), dpi=200)
    plt.close(fig)


def figura_pendiente(datos):
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6), sharex=False, sharey=True)
    for j, n in enumerate(MAQUINAS):
        for i, (fuente, et) in enumerate((("registro", "termómetro de la ronda"), ("diario", "media diaria pública"))):
            ax = axes[i, j]
            fe, S, ac, am, per = preparar(datos[n], dict(BASE, ambiente=fuente), n)
            a = per == 0
            pl = ajustar_con_placa(S[a], ac[a], am[a])
            r = (ac - am)[a] - pl["delta_r"] * factor_carga(S[a], 1.0)
            ax.plot(am[a], r, ".", ms=2.5, alpha=0.5, color=COLOR[n])
            b = np.polyfit(am[a], r, 1)
            x = np.linspace(am[a].min(), am[a].max(), 10)
            ax.plot(x, np.polyval(b, x), color=TINTA, lw=1.0)
            ax.text(0.03, 0.92, f"pendiente {b[0]:.2f}".replace(".", ","), transform=ax.transAxes,
                    fontsize=7.5, color=TINTA)
            if i == 0:
                ax.set_title(n, fontsize=9.5, color=TINTA)
            if j == 0:
                ax.set_ylabel(f"residuo (°C)\n{et}", fontsize=8)
            limpiar(ax)
    fig.supxlabel("temperatura ambiente empleada en el ajuste (°C)", fontsize=9, color=TINTA)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "pendiente_residuo.png"), dpi=200)
    plt.close(fig)





def figura_robustez(rob):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    pos = 0
    etiquetas = []
    for n in MAQUINAS:
        v = rob["identificacion"][n]["sr_valores"]
        a1.boxplot([v], positions=[pos], widths=0.55, vert=False, patch_artist=True,
                   boxprops=dict(facecolor=COLOR[n], alpha=0.35, edgecolor=COLOR[n]),
                   medianprops=dict(color=COLOR[n], lw=1.5), whiskerprops=dict(color=COLOR[n]),
                   capprops=dict(color=COLOR[n]), flierprops=dict(marker=".", ms=3, mec=COLOR[n]))
        etiquetas.append(n)
        pos += 1
    a1.axvline(1.0, color=TINTA, lw=0.8, ls="--")
    a1.set_yticks(range(len(etiquetas)))
    a1.set_yticklabels(etiquetas)
    a1.set_xlabel("$S_R$ estimada en 100 simulaciones (p.u.)")
    limpiar(a1)
    d = rob["alertas_regla_elegida"]
    for j, n in enumerate(("T2", "T1")):
        x = [v for v in d["detecciones_" + n] if v is not None]
        a2.boxplot([x], positions=[j], widths=0.55, vert=False, patch_artist=True,
                   boxprops=dict(facecolor=COLOR[n], alpha=0.35, edgecolor=COLOR[n]),
                   medianprops=dict(color=COLOR[n], lw=1.5), whiskerprops=dict(color=COLOR[n]),
                   capprops=dict(color=COLOR[n]), flierprops=dict(marker=".", ms=3, mec=COLOR[n]))
    a2.set_yticks([0, 1])
    a2.set_yticklabels(["T2\nregistro bueno", "T1\nregistro descuidado"])
    a2.set_xlabel("días desde el inicio de la falla hasta la alerta")
    limpiar(a2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURAS, "robustez.png"), dpi=200)
    plt.close(fig)


def ejecutar():
    os.makedirs(FIGURAS, exist_ok=True)
    r, alr = main()
    datos = {n: leer(os.path.join(DATOS, f"{n}.csv")) for n in MAQUINAS}
    verd = {n: leer(os.path.join(DATOS, f"{n}_verdad.csv")) for n in MAQUINAS}
    figura_residuo(datos, verd)
    figura_sensibilidad(r)
    figura_clima_carga(datos, verd)
    figura_curvas(r)
    figura_cadena()
    figura_semana(datos, verd)
    figura_elevacion(datos)
    figura_max_ronda(datos)
    figura_pendiente(datos)
    for n in MAQUINAS:
        b = r["sensibilidad"][n]["base"]
        a = r["alertas"][n]
        print(f"{n}: dR={b['delta_r_placa']} SR={b['sr_libre']} {b['intervalo']} {b['veredicto']}; "
              f"error 2025={b['mae_prueba']}; alerta a los {a['dias_desde_inicio_falla']} días")
    print("Resultados en", SALIDA, "y figuras en", FIGURAS)


if __name__ == "__main__":
    ejecutar()
    if "--robustez" in sys.argv:
        print("Estudio de robustez: 200 simulaciones, unos dos minutos...")
        rob = robustez()
        figura_robustez(rob)
        print("Regla elegida:", rob["regla_elegida"], "| resultados en", os.path.join(SALIDA, "robustez.json"))
