"""Ejecución de las simulaciones y escritura de resultados CSV/JSON."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from graficas import guardar_grafica_svg
from modelo import (
    ALPHA, CARPETA_SALIDA, COLORES, INDICES, MASAS_MEV, ME_MEV, NA, RE_CM,
    angulo_cherenkov, beta_energia, beta_momento, borde_compton,
    delta_densidad_electron, eficiencia_contador, frank_tamm, indice_agua,
    integral_gauss, integrar_espectro, media_fotoelectrones, muestrear_klein_nishina,
    muestrear_longitud_onda, n_analitico, parametros_umbral, rendimiento_cuantico,
    rendimiento_detectado, rendimiento_vector_beta, raiz_biseccion,
    stopping_power_electron_water, fotones_electron_CSDA, trapecio,
    scipy_quad, scipy_brentq,
)

def crear_carpetas() -> None:
    """Prepara las carpetas sin sobrescribir el codigo fuente."""
    for etapa in ("cinetica_y_anillos_rich", "umbrales_y_respuesta_compton", "produccion_y_deteccion_fotonica"):
        (CARPETA_SALIDA / etapa / "datos").mkdir(parents=True, exist_ok=True)
        (CARPETA_SALIDA / etapa / "figuras").mkdir(parents=True, exist_ok=True)


def guardar_csv(filas: list[dict[str, Any]], ruta: Path) -> None:
    """Guarda una tabla de diccionarios como CSV UTF-8 compatible con Excel."""
    if not filas:
        return
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def guardar_json(objeto: dict[str, Any], ruta: Path) -> None:
    """Escribe los resultados resumidos con decimales legibles."""
    ruta.write_text(json.dumps(objeto, ensure_ascii=False, indent=2), encoding="utf-8")


def simular_cinematica_y_rich() -> dict[str, Any]:
    """Reproduce curvas de umbral, RICH de aerogel y muones en agua."""
    salida = CARPETA_SALIDA / "cinetica_y_anillos_rich"
    datos, figuras = salida / "datos", salida / "figuras"
    rng = np.random.default_rng(20261010)
    resumen: dict[str, Any] = {}

    # Curva theta(beta) para los medios tabulados en el modelo de referencia.
    beta = np.linspace(0.6, 1.0, 401)
    filas_beta = [{"beta": float(b), **{
        medio: float(np.degrees(angulo_cherenkov(b, n)))
        for medio, n in INDICES.items()
    }} for b in beta]
    guardar_csv(filas_beta, datos / "angulo_vs_beta.csv")
    series_beta = [{"etiqueta": medio, "x": beta,
                    "y": np.degrees(angulo_cherenkov(beta, n)),
                    "color": COLORES[i], "estilo": "linea"}
                   for i, (medio, n) in enumerate(INDICES.items())]
    guardar_grafica_svg(figuras / "01_angulo_vs_beta.svg",
                        "Angulo Cherenkov segun la velocidad y el medio",
                        "beta = v/c", "theta_C (grados)", series_beta,
                        xlim=(0.6, 1.0), ylim=(0, 55))

    # Angulo en agua al variar energia cinetica para cinco especies.
    energia = np.geomspace(0.01, 1e5, 400)
    filas_energia = []
    series_energia = []
    for i, (particula, masa) in enumerate(MASAS_MEV.items()):
        theta = np.degrees(angulo_cherenkov(beta_energia(energia, masa), 1.333))
        filas_energia.extend({"T_MeV": float(t), "particula": particula,
                              "theta_grados": float(a)}
                             for t, a in zip(energia, theta))
        series_energia.append({"etiqueta": particula, "x": energia, "y": theta,
                               "color": COLORES[i], "estilo": "linea"})
    guardar_csv(filas_energia, datos / "angulo_vs_energia_agua.csv")
    guardar_grafica_svg(figuras / "02_angulo_vs_energia_agua.svg",
                        "Angulo de emision en agua", "Energia cinetica T (MeV)",
                        "theta_C (grados)", series_energia,
                        xlim=(0.01, 1e5), ylim=(0, 45), xlog=True)

    # Casos puntuales que aparecen en la tabla explicativa del informe.
    ejemplos = [("electron", 0.1), ("electron", 1.0), ("electron", 10.0),
                ("muon", 50.0), ("muon", 1000.0), ("muon", 4000.0),
                ("pion", 100.0), ("proton", 400.0), ("proton", 1000.0),
                ("proton", 10000.0)]
    filas_ejemplos = []
    for particula, T in ejemplos:
        beta_part = float(beta_energia(T, MASAS_MEV[particula]))
        theta_part = float(np.degrees(angulo_cherenkov(beta_part, 1.333)))
        filas_ejemplos.append({"particula": particula, "T_MeV": T,
                               "beta": beta_part,
                               "emite_en_agua": math.isfinite(theta_part),
                               "theta_grados": theta_part})
    guardar_csv(filas_ejemplos, datos / "ejemplos_particulas_agua.csv")

    # Tabla de umbrales por material; valida la dependencia con el indice n.
    filas_medios = []
    for medio, n in INDICES.items():
        gamma = 1.0 / math.sqrt(1.0 - 1.0 / n**2)
        filas_medios.append({"medio": medio, "n": n, "beta_umbral": 1.0 / n,
                             "theta_max_grados": math.degrees(math.acos(1.0 / n))})
    guardar_csv(filas_medios, datos / "medios_y_umbrales.csv")
    filas_particulas = []
    for medio, n in INDICES.items():
        for particula, masa in MASAS_MEV.items():
            e_tot, e_cin, p_th = parametros_umbral(masa, n)
            filas_particulas.append({"medio": medio, "particula": particula,
                                     "gamma_th": 1.0 / math.sqrt(1.0 - 1.0/n**2),
                                     "E_total_MeV": float(e_tot),
                                     "T_umbral_MeV": float(e_cin),
                                     "p_umbral_MeV_c": float(p_th)})
    guardar_csv(filas_particulas, datos / "umbrales_particulas.csv")

    # Separacion RICH: compara angulos a igual momento y su incertidumbre
    # estadistica por foton, sigma_theta/sqrt(N_fotones).
    rich_n, espesor, brecha = 1.03, 2.0, 20.0
    n0, sigma_foton = 14.0, 6.0e-3
    momentos = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10], dtype=float)
    filas_rich = []
    for p in momentos:
        th = {k: float(angulo_cherenkov(beta_momento(p, MASAS_MEV[k] / 1000), rich_n))
              for k in ("pion", "kaon", "proton")}
        nphot = {k: (n0 * math.sin(th[k])**2 / math.sin(math.acos(1/rich_n))**2
                     if math.isfinite(th[k]) else 0.0) for k in th}
        sig = {k: sigma_foton / math.sqrt(max(nphot[k], 1e-9)) for k in th}
        filas_rich.append({
            "p_GeV_c": p,
            **{f"theta_{k}_mrad": 1000 * th[k] for k in th},
            **{f"fotones_{k}": nphot[k] for k in th},
            "separacion_pi_K_sigma": ((th["pion"] - th["kaon"]) / sig["pion"]
                                      if math.isfinite(th["kaon"]) else math.inf),
            "separacion_K_p_sigma": ((th["kaon"] - th["proton"]) / sig["kaon"]
                                     if math.isfinite(th["kaon"])
                                     and math.isfinite(th["proton"]) else math.inf),
        })
    guardar_csv(filas_rich, datos / "rich_separacion.csv")
    serie_sep = [
        {"etiqueta": "Separacion pion/kaon", "x": momentos,
         "y": [f["separacion_pi_K_sigma"] for f in filas_rich],
         "color": COLORES[0], "estilo": "linea"},
        {"etiqueta": "Separacion kaon/proton", "x": momentos,
         "y": [f["separacion_K_p_sigma"] for f in filas_rich],
         "color": COLORES[1], "estilo": "linea"},
        {"etiqueta": "Referencia 3 sigma", "x": [0.5, 10], "y": [3, 3],
         "color": "#222222", "estilo": "discontinua"},
    ]
    guardar_grafica_svg(figuras / "03_separacion_rich.svg",
                        "Resolucion de identificacion del RICH", "Momento (GeV/c)",
                        "Separacion (sigma)", serie_sep,
                        xlim=(0.5, 10), ylim=(0.1, 100), ylog=True)

    # Anillos de fotones: se emite un numero Poisson y se propaga cada foton
    # desde un punto aleatorio del aerogel, aplicando Snell al salir al aire.
    especies = ("pion", "kaon", "proton")
    filas_eventos = []
    filas_puntos_anillo = []
    resumen_rich = {}
    series_anillos = []
    for i, particula in enumerate(especies):
        masa_gev = MASAS_MEV[particula] / 1000.0
        beta = float(beta_momento(4.0, masa_gev))
        theta = float(angulo_cherenkov(beta, rich_n))
        radios_eventos = []
        fotones_eventos = []
        x_primero = y_primero = np.array([])
        for evento in range(300):
            if not math.isfinite(theta):
                xs = ys = np.array([])
            else:
                theta_max = math.acos(1.0 / rich_n)
                nf = rng.poisson(n0 * math.sin(theta)**2 / math.sin(theta_max)**2)
                z = rng.random(nf) * espesor
                theta_f = theta + sigma_foton * rng.standard_normal(nf)
                theta_air = np.arcsin(np.clip(rich_n * np.sin(theta_f), 0, 0.999))
                radio = (espesor - z) * np.tan(theta_f) + brecha * np.tan(theta_air)
                phi = 2 * np.pi * rng.random(nf)
                xs, ys = radio * np.cos(phi), radio * np.sin(phi)
            radios = np.hypot(xs, ys)
            radios_eventos.append(float(np.mean(radios)) if len(radios) else math.nan)
            fotones_eventos.append(int(len(xs)))
            filas_eventos.append({"particula": particula, "evento": evento,
                                  "n_fotones": int(len(xs)),
                                  "radio_medio_cm": float(np.mean(radios))
                                  if len(radios) else math.nan,
                                  "theta_reconstruido_mrad": float(1000*np.mean(
                                      np.arctan(radios/(brecha+espesor/2))))
                                  if len(radios) else math.nan})
            if evento == 0:
                x_primero, y_primero = xs, ys
        resumen_rich[particula] = {
            "radio_medio_cm": float(np.nanmean(radios_eventos)),
            "radio_desviacion_cm": float(np.nanstd(radios_eventos, ddof=1)),
            "fotones_promedio": float(np.mean(fotones_eventos)),
        }
        filas_puntos_anillo.extend({"particula": particula, "x_cm": float(x),
                                    "y_cm": float(y)}
                                   for x, y in zip(x_primero, y_primero))
        series_anillos.append({"etiqueta": particula, "x": x_primero, "y": y_primero,
                               "color": COLORES[i], "estilo": "puntos"})
    guardar_csv(filas_eventos, datos / "rich_eventos_resumen.csv")
    guardar_csv(filas_puntos_anillo, datos / "rich_anillo_primer_evento.csv")
    guardar_grafica_svg(figuras / "04_anillos_rich.svg", "Impactos de fotones en el sensor",
                        "x (cm)", "y (cm)", series_anillos,
                        xlim=(-7, 7), ylim=(-7, 7), igual=True)
    resumen["rich"] = resumen_rich

    # Muones cosmicos: muestreo inverso de dN/dp proporcional a (p+p0)^(-k).
    rng_mu = rng  # Se conserva la secuencia aleatoria de la versión de referencia.
    n_mu, p_min, p_max, p0, k = 200_000, 0.05, 1000.0, 3.0, 2.7
    a, b = (p_min + p0)**(1-k), (p_max + p0)**(1-k)
    p_mu = (a + rng_mu.random(n_mu) * (b - a))**(1/(1-k)) - p0
    beta_mu = beta_momento(p_mu, MASAS_MEV["muon"] / 1000.0)
    theta_mu = angulo_cherenkov(beta_mu, 1.333)
    p_umbral_mu = float(parametros_umbral(MASAS_MEV["muon"], 1.333)[2]) / 1000
    resumen["muones_agua"] = {
        "eventos": n_mu,
        "momento_medio_GeV_c": float(np.mean(p_mu)),
        "momento_mediano_GeV_c": float(np.median(p_mu)),
        "umbral_GeV_c": p_umbral_mu,
        "fraccion_emite": float(np.isfinite(theta_mu).mean()),
        "theta_mediana_grados": float(np.degrees(np.nanmedian(theta_mu))),
        "fraccion_theta_mayor_40_grados": float((np.degrees(theta_mu) > 40).mean()),
    }
    guardar_csv([{"p_GeV_c": float(p), "theta_grados": float(t)}
                 for p, t in zip(p_mu[:50_000], np.degrees(theta_mu[:50_000]))],
                datos / "muones_cosmicos_muestra.csv")

    # Dispersion cromatica: la longitud de onda se pondera como 1/lambda^2;
    # la QE aproxima la seleccion de los fotones detectados.
    lam = muestrear_longitud_onda(200_000, 300.0, 600.0, rng_mu)
    detectado = rng_mu.random(lam.size) < rendimiento_cuantico(lam) / 0.26
    lam_det = lam[detectado]
    theta_det = np.degrees(np.arccos(1.0 / indice_agua(lam_det)))
    guardar_csv([{"lambda_nm": float(l), "theta_grados": float(t)}
                 for l, t in zip(lam_det[:50_000], theta_det[:50_000])],
                datos / "dispersion_cromatica_agua.csv")
    resumen["dispersion_cromatica"] = {
        "fotones_simulados": int(lam_det.size),
        "theta_min_grados": float(np.min(theta_det)),
        "theta_max_grados": float(np.max(theta_det)),
        "theta_media_grados": float(np.mean(theta_det)),
        "theta_sd_grados": float(np.std(theta_det)),
        "ancho_aproximado_a_1m_cm": float(
            100 * math.tan(math.radians(float(np.mean(theta_det))))
            * math.radians(float(np.std(theta_det)))
            / math.cos(math.radians(float(np.mean(theta_det))))**2),
    }
    guardar_json(resumen, salida / "resumen.json")
    return resumen


def simular_umbral_y_compton() -> dict[str, Any]:
    """Reproduce la tabla de umbrales, el contador y la aplicacion Compton."""
    salida = CARPETA_SALIDA / "umbrales_y_respuesta_compton"
    datos, figuras = salida / "datos", salida / "figuras"
    rng = np.random.default_rng(20261111)
    resumen: dict[str, Any] = {}

    # Tabla relativista de gamma, energia, T y p umbral para ocho medios.
    medios = {k: INDICES[k] for k in (
        "Aire", "CO2", "Aerogel 1.01", "Aerogel 1.03", "Aerogel 1.05",
        "Agua", "Acrilico", "Vidrio de plomo")}
    filas_umbrales = []
    for medio, n in medios.items():
        for particula, masa in MASAS_MEV.items():
            E, T, p = parametros_umbral(masa, n)
            filas_umbrales.append({"medio": medio, "n": n, "particula": particula,
                                   "gamma_umbral": 1/math.sqrt(1-1/n**2),
                                   "E_total_MeV": float(E), "T_umbral_MeV": float(T),
                                   "p_umbral_MeV_c": float(p)})
    guardar_csv(filas_umbrales, datos / "tabla_umbrales.csv")

    # Energia cinetica umbral frente al indice para comparar particulas.
    ns = np.geomspace(1.0001, 2.5, 300)
    filas_n = []
    series_n = []
    for i, (particula, masa) in enumerate(MASAS_MEV.items()):
        _, Tth, _ = parametros_umbral(masa, ns)
        filas_n.extend({"n": float(n), "particula": particula,
                        "T_umbral_MeV": float(t)} for n, t in zip(ns, Tth))
        series_n.append({"etiqueta": particula, "x": ns, "y": Tth,
                         "color": COLORES[i], "estilo": "linea"})
    guardar_csv(filas_n, datos / "energia_umbral_vs_indice.csv")
    guardar_grafica_svg(figuras / "01_energia_umbral_vs_indice.svg",
                        "La masa y el material fijan la energia umbral", "Indice de refraccion n",
                        "T umbral (MeV)", series_n, xlim=(1.0, 2.5),
                        ylim=(1e-3, 1e5), ylog=True)

    # Eficiencia del contador: Poisson de fotoelectrones para cada especie.
    indice_contador, npe_uno = 1.015, 15.0
    pgrid = np.linspace(0.3, 7, 300)
    series_eff = []
    filas_eff = []
    for i, particula in enumerate(("pion", "kaon", "proton")):
        masa_gev = MASAS_MEV[particula] / 1000.0
        eff = eficiencia_contador(pgrid, masa_gev, indice_contador, npe_uno)
        filas_eff.extend({"p_GeV_c": float(p), "particula": particula,
                          "eficiencia": float(e)} for p, e in zip(pgrid, eff))
        series_eff.append({"etiqueta": particula, "x": pgrid, "y": eff,
                           "color": COLORES[i], "estilo": "linea"})
    guardar_csv(filas_eff, datos / "eficiencia_contador.csv")
    guardar_grafica_svg(figuras / "02_eficiencia_contador.svg",
                        "Eficiencia del contador de aerogel", "Momento (GeV/c)",
                        "Probabilidad de disparo", series_eff,
                        xlim=(0.3, 7), ylim=(0, 1.05))

    # Haz mixto: especies 80/15/5 %, momento uniforme entre 0.5 y 6 GeV/c,
    # fluctuacion Poisson del numero de fotoelectrones y seleccion Npe >= 1.
    n_haz = 200_000
    especies = np.array(["pion", "kaon", "proton"])
    tipo = rng.choice(especies, n_haz, p=[0.80, 0.15, 0.05])
    momento = rng.uniform(0.5, 6.0, n_haz)
    masa = np.select([tipo == "pion", tipo == "kaon"],
                     [MASAS_MEV["pion"], MASAS_MEV["kaon"]],
                     default=MASAS_MEV["proton"]) / 1000.0
    npe = rng.poisson(media_fotoelectrones(momento, masa, indice_contador, npe_uno))
    dispara = npe >= 1
    guardar_csv([{"particula": str(t), "p_GeV_c": float(p), "fotoelectrones": int(q)}
                 for t, p, q in zip(tipo[:30_000], momento[:30_000], npe[:30_000])],
                datos / "haz_mixto_muestra.csv")

    pth = {k: float(parametros_umbral(MASAS_MEV[k]/1000, indice_contador)[2])
           for k in ("pion", "kaon", "proton")}
    bordes = np.linspace(0.5, 6.0, 23)
    filas_id = []
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        en_bin = (momento >= lo) & (momento < hi)
        fila: dict[str, Any] = {"p_centro_GeV_c": (lo+hi)/2}
        for particula in especies:
            seleccion = en_bin & (tipo == particula)
            fila[f"eficiencia_{particula}"] = float(np.mean(dispara[seleccion])) if seleccion.any() else math.nan
        tags = en_bin & dispara
        fila["pureza_pion"] = float(np.sum(tags & (tipo == "pion")) / max(1, np.sum(tags)))
        filas_id.append(fila)
    guardar_csv(filas_id, datos / "identificacion_haz_mixto.csv")

    # Ventana diseñada para aceptar piones y dejar kaones bajo el umbral.
    p_lo, p_hi = pth["pion"] + 0.3, pth["kaon"]
    ventana = (momento > p_lo) & (momento < p_hi)
    tag_pi = ventana & dispara & (tipo == "pion")
    summary_ventana = {
        "p_min_GeV_c": p_lo,
        "p_max_GeV_c": p_hi,
        "eficiencia_pion": float(np.mean(dispara[ventana & (tipo == "pion")])),
        "probabilidad_falso_kaon": float(np.mean(dispara[ventana & (tipo == "kaon")])),
        "pureza_pion": float(np.sum(tag_pi) / max(1, np.sum(ventana & dispara))),
    }
    resumen["contador_aerogel"] = summary_ventana
    resumen["umbrales_momento_GeV_c"] = pth

    # Gamma umbral: se invierte el borde Compton para que el electron alcance
    # la energia cinetica umbral de Cherenkov en agua.
    Tth_e = float(parametros_umbral(MASAS_MEV["electron"], 1.333)[1])
    Eg_umbral = raiz_biseccion(lambda E: float(borde_compton(E))-Tth_e,
                              Tth_e, 50*Tth_e+1)
    energias_gamma = [0.3, 0.5, 0.662, 1.0, 2.2233, 6.13, 8.58]
    filas_compton = []
    for E in energias_gamma:
        Eprimado, _ = muestrear_klein_nishina(np.full(200_000, E), rng)
        fraccion = float(np.mean((E - Eprimado) > Tth_e))
        filas_compton.append({"E_gamma_MeV": E,
                              "borde_compton_MeV": float(borde_compton(E)),
                              "fraccion_electron_sobre_umbral": fraccion})
    guardar_csv(filas_compton, datos / "agua_compton.csv")
    series_compton = [{"etiqueta": "Fraccion sobre umbral", "x": energias_gamma,
                       "y": [f["fraccion_electron_sobre_umbral"]*100 for f in filas_compton],
                       "color": COLORES[0], "estilo": "linea"}]
    guardar_grafica_svg(figuras / "03_agua_compton.svg",
                        "Electrones Compton que superan el umbral en agua",
                        "Energia del gamma (MeV)", "Electrones sobre umbral (%)",
                        series_compton, xlim=(0.25, 9), ylim=(0, 105))

    # Sin^2(theta) para electrones: la variable gobierna el rendimiento Frank-Tamm.
    Tgrid = np.geomspace(0.1, 20, 300)
    bgrid = beta_energia(Tgrid, MASAS_MEV["electron"])
    sin2 = np.maximum(1.0 - 1.0/(bgrid*1.333)**2, 0.0)
    guardar_csv([{"T_MeV": float(t), "sin2_theta": float(s)} for t, s in zip(Tgrid, sin2)],
                datos / "electron_agua_sin2.csv")
    resumen["agua_compton"] = {"T_umbral_electron_MeV": Tth_e,
                               "E_gamma_min_MeV": Eg_umbral,
                               "resultados": filas_compton}
    guardar_json(resumen, salida / "resumen.json")
    return resumen


def simular_produccion_y_deteccion_fotonica() -> dict[str, Any]:
    """Reproduce convergencia, espectro, CSDA y estadistica de fotoelectrones."""
    salida = CARPETA_SALIDA / "produccion_y_deteccion_fotonica"
    datos, figuras = salida / "datos", salida / "figuras"
    rng = np.random.default_rng(20261212)
    lam_min, lam_max, n_constante = 300.0, 600.0, 1.333
    ncte = lambda lam: np.full(np.shape(lam), n_constante)
    resumen: dict[str, Any] = {}

    # Convergencia de trapecio, Simpson y Gauss-Legendre frente al valor exacto.
    exacto = n_analitico(1.0, lam_min, lam_max, n_constante)
    filas_conv = []
    for puntos in (3, 5, 9, 17, 33, 65, 129, 257, 513):
        fila: dict[str, Any] = {"puntos": puntos}
        for metodo in ("trapecio", "simpson", "gauss"):
            valor = integrar_espectro(1.0, lam_min, lam_max, ncte, metodo, puntos)
            fila[metodo] = valor
            fila[f"error_{metodo}"] = abs(valor-exacto)/exacto
        filas_conv.append(fila)
    guardar_csv(filas_conv, datos / "convergencia_integracion.csv")
    series_conv = [{"etiqueta": metodo, "x": [r["puntos"] for r in filas_conv],
                    "y": [r[f"error_{metodo}"] for r in filas_conv],
                    "color": COLORES[i], "estilo": "linea"}
                   for i, metodo in enumerate(("trapecio", "simpson", "gauss"))]
    guardar_grafica_svg(figuras / "01_convergencia.svg",
                        "Convergencia de los metodos de integracion", "Numero de puntos",
                        "Error relativo", series_conv, xlim=(3, 513), ylim=(1e-16, 1),
                        xlog=True, ylog=True)
    resumen["fotones_cm_beta1_n_constante"] = exacto
    resumen["quad_o_gauss_alto_orden"] = integrar_espectro(
        1.0, lam_min, lam_max, ncte, "quad")
    resumen["fotones_cm_eV_n_constante"] = (
        ALPHA / (1.0545718e-27 * 2.99792458e10)
        * (1.0 - 1.0/n_constante**2) * 1.602176634e-12)

    # Dispersión: se compara agua con n(lambda) frente a un indice constante.
    N_agua = integrar_espectro(1.0, lam_min, lam_max, indice_agua, "quad")
    N_pe_cm = rendimiento_detectado(1.0, lam_min, lam_max)
    resumen["fotones_cm_agua_dispersa_beta1"] = N_agua
    resumen["fotoelectrones_cm_beta1_coleccion_total"] = N_pe_cm
    betas = np.linspace(0.74, 1.0, 120)
    filas_beta = []
    Nconst = []
    Ndisp = []
    for b in betas:
        nc = integrar_espectro(float(b), lam_min, lam_max, ncte)
        nd = integrar_espectro(float(b), lam_min, lam_max, indice_agua)
        filas_beta.append({"beta": float(b), "N_constante": nc, "N_dispersivo": nd})
        Nconst.append(nc)
        Ndisp.append(nd)
    guardar_csv(filas_beta, datos / "fotones_vs_beta.csv")

    # Curva Frank-Tamm y eficiencia cuantica para interpretar el color detectado.
    lam = np.linspace(250, 700, 451)
    espectro = frank_tamm(lam, 1.0, indice_agua(lam))
    qe = rendimiento_cuantico(lam)
    guardar_csv([{"lambda_nm": float(l), "emision_fotones_cm_nm": float(y),
                  "QE": float(q)} for l, y, q in zip(lam, espectro, qe)],
                datos / "espectro_y_QE.csv")
    guardar_grafica_svg(figuras / "02_espectro_y_QE.svg",
                        "Espectro de emision y respuesta cuantica del sensor",
                        "Longitud de onda (nm)", "Escala relativa",
                        [{"etiqueta": "Frank-Tamm normalizado", "x": lam,
                          "y": espectro/np.max(espectro), "color": COLORES[0], "estilo": "linea"},
                         {"etiqueta": "QE bialcalina", "x": lam, "y": qe/0.26,
                          "color": COLORES[1], "estilo": "linea"}],
                        xlim=(250, 700), ylim=(0, 1.05))

    # CSDA: espectro integrado durante el frenado del electron en agua.
    energias_e = [0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 10, 20]
    filas_e = []
    for T0 in energias_e:
        N, camino = fotones_electron_CSDA(T0, lam_min, lam_max)
        filas_e.append({"T0_MeV": T0, "fotones": N, "fotones_por_MeV": N/T0,
                        "camino_sobre_umbral_cm": camino})
    guardar_csv(filas_e, datos / "electrones_agua_CSDA.csv")
    guardar_grafica_svg(figuras / "03_electrones_CSDA.svg",
                        "Luz producida por electrones que se frenan en agua",
                        "Energia inicial T0 (MeV)", "Fotones Cherenkov",
                        [{"etiqueta": "Calculo CSDA", "x": energias_e,
                          "y": [r["fotones"] for r in filas_e],
                          "color": COLORES[0], "estilo": "linea"}],
                        xlim=(0, 20), ylim=(0, 3300))

    # Muon de 4 GeV/c en un tanque de 120 cm; la coleccion geometrica se fija
    # en 10 % como aproximacion ilustrativa del informe.
    beta_mu = float(beta_momento(4.0, MASAS_MEV["muon"]/1000))
    N_cm = integrar_espectro(beta_mu, lam_min, lam_max, indice_agua)
    N_det_cm = rendimiento_detectado(beta_mu, lam_min, lam_max)
    alto_tanque, coleccion, n_muones = 120.0, 0.10, 20_000
    N_total = N_cm*alto_tanque
    pe_esperados = N_det_cm*alto_tanque*coleccion
    resumen["muon_tanque_agua"] = {
        "beta": beta_mu, "fotones_por_cm": N_cm, "fotones_total": N_total,
        "fotoelectrones_esperados": pe_esperados,
        "incertidumbre_poisson_aprox": math.sqrt(pe_esperados),
    }

    # La suma de Bernoulli de fotones con espectro 1/lambda^2 se puede simular
    # como una binomial con la probabilidad promedio QE*coleccion. Esto evita
    # crear cientos de millones de longitudes de onda y mantiene la misma ley.
    integral_espectro_simple = 1/lam_min - 1/lam_max
    p_qe_espectral = integral_gauss(
        lambda l: rendimiento_cuantico(l)/l**2, lam_min, lam_max, 128
    ) / integral_espectro_simple
    p_detectar = min(1.0, p_qe_espectral*coleccion)
    N_fotones_mu = rng.poisson(N_total, n_muones)
    pe_mu = rng.binomial(N_fotones_mu, p_detectar)
    guardar_csv([{"fotones": int(n), "fotoelectrones": int(pe)}
                 for n, pe in zip(N_fotones_mu, pe_mu)], datos / "muones_MC.csv")
    resumen["muon_MC"] = {
        "eventos": n_muones,
        "fotones_media": float(np.mean(N_fotones_mu)),
        "fotones_sd": float(np.std(N_fotones_mu)),
        "fotoelectrones_media": float(np.mean(pe_mu)),
        "fotoelectrones_sd": float(np.std(pe_mu)),
        "probabilidad_detectar_foton": p_detectar,
    }
    bins = np.arange(0, max(40, int(np.max(pe_mu))+2), 2)
    counts, edges = np.histogram(pe_mu, bins=bins)
    centros = (edges[:-1]+edges[1:])/2
    guardar_grafica_svg(figuras / "04_muones_fotoelectrones_MC.svg",
                        "Fotoelectrones simulados por muon", "Fotoelectrones por evento",
                        "Eventos por intervalo",
                        [{"etiqueta": "Monte Carlo", "x": centros, "y": counts,
                          "color": COLORES[1], "estilo": "linea"}],
                        xlim=(0, float(edges[-1])), ylim=(0, float(max(counts)*1.1)))

    # Muestras de longitud de onda detectada solo en los primeros 200 eventos,
    # como en el informe; para la estadistica total basta la probabilidad media.
    lambda_detectadas = []
    for numero in N_fotones_mu[:200]:
        l = muestrear_longitud_onda(int(numero), lam_min, lam_max, rng)
        acepta = rng.random(l.size) < rendimiento_cuantico(l)*coleccion
        lambda_detectadas.extend(l[acepta].tolist())
    guardar_csv([{"lambda_detectada_nm": float(l)} for l in lambda_detectadas],
                datos / "longitudes_detectadas_muestra.csv")

    # Monte Carlo de electrones: fluctua el numero de fotones y luego el de PE.
    n_e_mc = 20_000
    p_condicional = min(1.0, (N_pe_cm/N_agua)*coleccion)
    filas_mc_e = []
    for fila in filas_e:
        if fila["T0_MeV"] not in (1.0, 2.0, 5.0):
            continue
        n_gamma = rng.poisson(fila["fotones"], n_e_mc)
        n_pe = rng.binomial(n_gamma, p_condicional)
        filas_mc_e.extend({"T0_MeV": fila["T0_MeV"], "fotones": int(ng),
                           "fotoelectrones": int(np_), "evento": i}
                          for i, (ng, np_) in enumerate(zip(n_gamma, n_pe)))
    guardar_csv(filas_mc_e, datos / "electrones_fotoelectrones_MC.csv")

    series_beta = [
        {"etiqueta": "n constante", "x": betas, "y": Nconst,
         "color": COLORES[0], "estilo": "linea"},
        {"etiqueta": "Agua dispersiva", "x": betas, "y": Ndisp,
         "color": COLORES[1], "estilo": "linea"},
    ]
    guardar_grafica_svg(figuras / "05_fotones_vs_beta.svg",
                        "Fotones producidos por cm segun la velocidad", "beta = v/c",
                        "Fotones/cm (300-600 nm)", series_beta,
                        xlim=(0.74, 1.0), ylim=(0, max(Ndisp)*1.05))

    resumen["integracion"] = {
        "valor_analitico_n_constante": exacto,
        "valor_agua_dispersa": N_agua,
        "aumento_por_dispersion_porcentaje": 100*(N_agua/exacto-1),
        "fotoelectrones_cm_QE": N_pe_cm,
        "error_simpson_9_puntos": filas_conv[2]["error_simpson"],
        "error_gauss_9_puntos": filas_conv[2]["error_gauss"],
    }
    resumen["electrones_CSDA"] = filas_e
    guardar_json(resumen, salida / "resumen.json")
    return resumen

