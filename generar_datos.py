"""
Generador de registros de operación sintéticos para tres transformadores.

Todo lo que entra al generador tiene una fuente que se puede citar:

  * Datos de placa: informes de pruebas eléctricas que la distribuidora
    entregó de forma oficial (potencia ONAN/ONAF, tensiones, año, volumen de
    aceite, refrigeración). Solo se usan los valores de placa.
  * Clima: temperatura horaria a 2 m de Open-Meteo (reanálisis ERA5) y media
    diaria de NASA POWER (MERRA-2), 2024-2025, punto -0,95 / -80,72.
  * Parámetros térmicos que la placa no trae: valores supuestos por el autor para unidades
    ONAN/ONAF de 65 °C de elevación (tabla 3.1 y apartado 3.3.1 de la memoria).

La simulación es horaria. El aceite sigue el modelo exponencial de la guía
(cláusula 7) y el punto caliente se suma con su gradiente. Encima de la
simulación se reproducen los defectos de un libro de registro manual:
redondeo, horas sin anotar, días perdidos, celdas copiadas y un termómetro
ambiente mal leído en una de las subestaciones.

La semilla es fija, así que cualquiera obtiene los mismos archivos.
"""

import csv
import json
import os
import sys
from datetime import date, datetime

import numpy as np

SEMILLA = 20261207
RAIZ = os.path.dirname(os.path.abspath(__file__))

CLIMA_HORARIO = os.path.join(RAIZ, "clima", "open-meteo.csv")
CLIMA_DIARIO = os.path.join(RAIZ, "clima", "nasa-power.csv")
SALIDA = os.path.join(RAIZ, "datos")

# --------------------------------------------------------------- máquinas
# Placa: de los informes de pruebas. Térmicos: valores supuestos para unidades
# de 65 °C de elevación.
# La potencia de referencia del modelo es la ONAN; con ventiladores la
# guía usa la potencia ONAF y n = 0,9.
MAQUINAS = {
    "T1": dict(subestacion="S1", onan=10.0, onaf=12.5, anio=1998,
               aceite_l=7200, dto_r=52.0, dh_r=23.0, R=4.5, tau_min=210.0,
               carga_pico=0.62, traslados=8, cobertura_horas=0.55,
               anota_maximo=0.40, ambiente_defectuoso=True,
               copia_celdas=0.07, falla=True),
    "T2": dict(subestacion="S2", onan=16.0, onaf=20.0, anio=2017,
               aceite_l=7650, dto_r=50.0, dh_r=22.0, R=5.0, tau_min=180.0,
               carga_pico=0.55, traslados=8, cobertura_horas=0.90,
               anota_maximo=0.85, ambiente_defectuoso=False,
               copia_celdas=0.0, falla=True),
    "T3": dict(subestacion="S3", onan=10.0, onaf=12.5, anio=2015,
               aceite_l=7416, dto_r=54.0, dh_r=24.0, R=4.0, tau_min=180.0,
               carga_pico=0.60, traslados=2, cobertura_horas=0.90,
               anota_maximo=0.90, ambiente_defectuoso=False,
               copia_celdas=0.0, falla=False),
}
N_ONAN, N_ONAF, M_BOB = 0.8, 0.9, 0.8
ARRANQUE_VENTILADORES = 65.0      # °C de aceite, ajuste supuesto del termostato

# Falla de refrigeración simulada (radiadores sucios, válvula cerrada):
# la elevación a plena carga sube de forma gradual y se corrige en un
# mantenimiento. Solo en T1 y T2; T3 queda como testigo.
FALLA_INICIO = date(2025, 7, 1)
FALLA_RAMPA_DIAS = 45
FALLA_AUMENTO = 0.25
FALLA_FIN = date(2025, 10, 15)

# Perfil diario de una alimentadora mixta residencial-comercial de la costa:
# mínimo de madrugada, meseta de aire acondicionado al mediodía, pico a las
# 19-20 h. Normalizado a 1 en el pico.
PERFIL = np.array([0.62, 0.58, 0.56, 0.55, 0.55, 0.58, 0.64, 0.70, 0.76,
                   0.81, 0.85, 0.88, 0.90, 0.91, 0.90, 0.88, 0.87, 0.89,
                   0.95, 1.00, 0.99, 0.93, 0.83, 0.71])


def leer_horario(ruta):
    horas, temp = [], []
    with open(ruta, encoding="utf-8") as fh:
        for i, linea in enumerate(fh):
            if i < 4 or not linea.strip():
                continue
            t, v = linea.strip().split(",")[:2]
            horas.append(datetime.fromisoformat(t))
            temp.append(float(v))
    return horas, np.array(temp)


def leer_diario(ruta):
    out = {}
    dentro = False
    with open(ruta, encoding="utf-8") as fh:
        for linea in fh:
            if linea.startswith("YEAR"):
                dentro = True
                continue
            if dentro and linea.strip():
                a, m, d, t = linea.strip().split(",")
                t = float(t)
                out[date(int(a), int(m), int(d))] = None if t <= -998 else t
    return out


def carga_horaria(dias, amb_dia, cfg, rng):
    """Carga horaria en p.u. de la potencia ONAN."""
    n = len(dias)
    t = np.arange(n)
    # Estacionalidad: más carga en la época caliente (ene-abr) por aire
    # acondicionado, y un crecimiento de la demanda de 3 % al año.
    estacion = 1.0 + 0.06 * np.cos(2 * np.pi * (t - 75) / 365.25)
    crecimiento = 1.0 + 0.03 * t / 365.25
    semana = np.array([0.90 if d.weekday() == 6 else
                       0.95 if d.weekday() == 5 else 1.0 for d in dias])
    sensib = 1.0 + 0.02 * (amb_dia - amb_dia.mean())
    # Variación día a día con memoria (AR(1)).
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.7 * e[i - 1] + rng.normal(0, 0.035)
    # Traslados de carga entre alimentadoras por mantenimiento o
    # contingencia: unos días con mucha más o mucha menos carga.
    traslado = np.ones(n)
    for _ in range(cfg["traslados"]):
        ini = rng.integers(0, n - 12)
        dur = rng.integers(2, 11)
        traslado[ini:ini + dur] *= rng.choice([0.55, 0.65, 1.30, 1.40])
    pico = cfg["carga_pico"] * estacion * crecimiento * semana * sensib * (1 + e) * traslado
    ruido = rng.normal(0, 0.015, (n, 24))
    return np.clip(pico[:, None] * PERFIL[None, :] * (1 + ruido), 0.05, None)


def factor_falla(d, cfg):
    if not cfg["falla"] or d < FALLA_INICIO or d >= FALLA_FIN:
        return 1.0
    avance = min(1.0, (d - FALLA_INICIO).days / FALLA_RAMPA_DIAS)
    return 1.0 + FALLA_AUMENTO * avance


def simular(cfg, dias, amb_h, carga):
    """Aceite superior y punto caliente, hora a hora (IEEE C57.91 cl. 7).

    Simplificación declarada: con los ventiladores en marcha cambian la
    potencia de referencia (ONAF) y el exponente (0,9), pero se mantiene la
    elevación del aceite a plena carga de la etapa ONAN, y el arranque a 65 °C
    no tiene histéresis. Con las cargas simuladas afecta a muy pocas horas.
    La función es determinista: no usa azar."""
    n = len(dias)
    aceite = np.zeros((n, 24))
    punto = np.zeros((n, 24))
    ventila = np.zeros((n, 24), bool)
    paso = np.exp(-60.0 / cfg["tau_min"])
    theta = amb_h[0, 0] + 30.0
    for i, d in enumerate(dias):
        ff = factor_falla(d, cfg)
        for h in range(24):
            con_ventiladores = theta >= ARRANQUE_VENTILADORES
            if con_ventiladores:
                K = carga[i, h] * cfg["onan"] / cfg["onaf"]
                n_exp = N_ONAF
            else:
                K = carga[i, h]
                n_exp = N_ONAN
            ult = cfg["dto_r"] * ff * ((K * K * cfg["R"] + 1) / (cfg["R"] + 1)) ** n_exp
            objetivo = amb_h[i, h] + ult
            theta = objetivo + (theta - objetivo) * paso
            aceite[i, h] = theta
            punto[i, h] = theta + cfg["dh_r"] * K ** (2 * M_BOB)
            ventila[i, h] = con_ventiladores
    return aceite, punto, ventila


def simulacion_horaria(nombre, cfg, dias, amb_h, amb_dia, semilla):
    """Ambiente del sitio, carga, aceite, punto caliente y ventiladores, hora a
    hora, de una máquina. Devuelve también su generador de azar, que main()
    sigue usando para los defectos del registro. El análisis la llama para
    descomponer el sesgo del modelo de régimen permanente con la verdad horaria."""
    rng_m = np.random.default_rng([semilla, int(nombre[1])])
    # Ninguna subestación está exactamente en el punto de clima: cada una
    # recibe un desplazamiento fijo y su propio ruido.
    desplaz = {"S1": 0.8, "S2": 0.3, "S3": -0.2}[cfg["subestacion"]]
    amb_sitio = amb_h + desplaz + rng_m.normal(0, 0.3, amb_h.shape)
    carga = carga_horaria(dias, amb_dia, cfg, rng_m)
    aceite, punto, ventila = simular(cfg, dias, amb_sitio, carga)
    return amb_sitio, carga, aceite, punto, ventila, rng_m


def redondear(x, paso=1.0):
    return float(np.round(x / paso) * paso)


def main(semilla=None, salida=None, mostrar=True):
    """Genera los registros. Por defecto usa la semilla y la carpeta publicadas."""
    semilla = SEMILLA if semilla is None else semilla
    salida = SALIDA if salida is None else salida
    horas, temp = leer_horario(CLIMA_HORARIO)
    diario = leer_diario(CLIMA_DIARIO)
    dias = sorted({h.date() for h in horas})
    amb_h = temp.reshape(len(dias), 24)
    amb_dia = amb_h.mean(axis=1)
    os.makedirs(salida, exist_ok=True)

    resumen = {"semilla": semilla, "maquinas": {}}
    for nombre, cfg in MAQUINAS.items():
        amb_sitio, carga, aceite, punto, ventila, rng_m = simulacion_horaria(
            nombre, cfg, dias, amb_h, amb_dia, semilla)

        # Días que faltan: un 8 % sueltos y un bloque (libro extraviado).
        falta = rng_m.random(len(dias)) < 0.08
        ini = rng_m.integers(60, len(dias) - 60)
        falta[ini:ini + rng_m.integers(15, 35)] = True

        filas, verdad = [], []
        previo = None
        for i, d in enumerate(dias):
            hora_ronda = int(rng_m.choice([7, 8, 8, 8, 9, 10]))
            # Horas de carga anotadas en el libro.
            anotadas = rng_m.random(24) < cfg["cobertura_horas"]
            anotadas[hora_ronda] = True
            S = carga[i][anotadas]
            # Termómetro ambiente de la subestación, leído en la ronda.
            amb_lect = amb_sitio[i, hora_ronda] + 1.0 + rng_m.normal(0, 0.6)
            if cfg["ambiente_defectuoso"] and rng_m.random() < 0.65:
                # Valor de costumbre: el operador anota lo de siempre.
                amb_lect = rng_m.choice([27.0, 28.0, 30.0], p=[0.3, 0.4, 0.3]) + rng_m.normal(0, 0.4)
            ronda_ac = aceite[i, hora_ronda] + rng_m.normal(0, 0.8)
            max_ac = aceite[i].max() + rng_m.normal(0, 0.8)
            ronda_bo = punto[i, hora_ronda] + rng_m.normal(0, 1.0)
            max_bo = punto[i].max() + rng_m.normal(0, 1.0)
            fila = {
                "transformador": nombre, "subestacion": cfg["subestacion"],
                "fecha": d.isoformat(), "periodo": 0 if d.year == 2024 else 1,
                "carga_pu": round(float(S.max()), 4),
                "carga_media_pu": round(float(S.mean()), 4),
                "horas": int(anotadas.sum()),
                "ambiente_c": redondear(amb_lect),
                "ambiente_diario_nasa_c": diario.get(d),
                "aceite_max_c": redondear(max_ac) if rng_m.random() < cfg["anota_maximo"] else None,
                "aceite_ronda_c": redondear(ronda_ac),
                "bobinado_max_c": redondear(max_bo) if rng_m.random() < cfg["anota_maximo"] else None,
                "bobinado_ronda_c": redondear(ronda_bo),
            }
            copiada = False
            if previo is not None and rng_m.random() < cfg["copia_celdas"]:
                for c in ("aceite_ronda_c", "bobinado_ronda_c", "ambiente_c"):
                    fila[c] = previo[c]
                copiada = True
            verdad.append({
                "transformador": nombre, "fecha": d.isoformat(),
                "carga_max_real_pu": round(float(carga[i].max()), 4),
                "carga_media_real_pu": round(float(carga[i].mean()), 4),
                "ambiente_real_ronda_c": round(float(amb_sitio[i, hora_ronda]), 2),
                "ambiente_real_media_c": round(float(amb_sitio[i].mean()), 2),
                "aceite_real_max_c": round(float(aceite[i].max()), 2),
                "aceite_real_ronda_c": round(float(aceite[i, hora_ronda]), 2),
                "punto_caliente_max_c": round(float(punto[i].max()), 2),
                "horas_ventiladores": int(ventila[i].sum()),
                "factor_falla": round(factor_falla(d, cfg), 4),
                "hora_ronda": hora_ronda, "dia_perdido": bool(falta[i]),
                "celda_copiada": copiada,
            })
            previo = fila
            if not falta[i]:
                filas.append(fila)

        campos = list(filas[0].keys())
        with open(os.path.join(salida, f"{nombre}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for f in filas:
                w.writerow({k: ("" if v is None else v) for k, v in f.items()})
        with open(os.path.join(salida, f"{nombre}_verdad.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(verdad[0].keys()))
            w.writeheader()
            w.writerows(verdad)

        resumen["maquinas"][nombre] = {
            k: v for k, v in cfg.items()} | {
            "dias_con_registro": len(filas), "dias_calendario": len(dias),
            "carga_max_media_pu": round(float(carga.max(axis=1).mean()), 3),
            "carga_media_pu": round(float(carga.mean()), 3),
            "horas_con_ventiladores": int(ventila.sum()),
            "aceite_max_absoluto_c": round(float(aceite.max()), 1),
            "punto_caliente_max_absoluto_c": round(float(punto.max()), 1),
        }
    resumen["falla"] = {"inicio": FALLA_INICIO.isoformat(), "rampa_dias": FALLA_RAMPA_DIAS,
                        "aumento": FALLA_AUMENTO, "fin": FALLA_FIN.isoformat(),
                        "maquinas": [k for k, c in MAQUINAS.items() if c["falla"]]}
    with open(os.path.join(salida, "generacion.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    if mostrar:
        print(json.dumps(resumen, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    # Uso opcional: python generar_datos.py [clima_horario] [clima_diario] [carpeta_salida]
    if len(sys.argv) > 1:
        CLIMA_HORARIO = sys.argv[1]
    if len(sys.argv) > 2:
        CLIMA_DIARIO = sys.argv[2]
    if len(sys.argv) > 3:
        SALIDA = sys.argv[3]
    main()
