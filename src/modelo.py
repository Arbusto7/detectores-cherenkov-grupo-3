"""Modelos físicos y métodos numéricos del estudio integrado Cherenkov.

Las funciones de este módulo contienen las relaciones físicas reutilizadas por
las simulaciones. Las magnitudes se documentan junto a cada función.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

try:
    from scipy.integrate import quad as scipy_quad
    from scipy.optimize import brentq as scipy_brentq
except ImportError:
    scipy_quad = None
    scipy_brentq = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARPETA_SALIDA = PROJECT_ROOT / "resultados" / "ejecucion"

ALPHA = 1.0 / 137.035999084  # Constante de estructura fina.

ME_MEV = 0.51099895          # Masa del electron en MeV/c^2.

RE_CM = 2.8179403262e-13     # Radio clasico del electron, en cm.

NA = 6.02214076e23           # Constante de Avogadro, por mol.

MASAS_MEV = {
    "electron": 0.51099895,
    "muon": 105.6583755,
    "pion": 139.57039,
    "kaon": 493.677,
    "proton": 938.27208816,
}

INDICES = {
    "Aire": 1.000293,
    "CO2": 1.00045,
    "Aerogel 1.01": 1.01,
    "Aerogel 1.03": 1.03,
    "Aerogel 1.05": 1.05,
    "Hielo": 1.31,
    "Agua": 1.333,
    "Acrilico": 1.49,
    "Vidrio de plomo": 1.65,
    "Diamante": 2.42,
}

COLORES = ["#147D92", "#E87546", "#27845C", "#775DA6", "#B64A5A",
           "#4B72B8", "#A27624", "#368F8A", "#5A6872", "#9B5E8A"]


def trapecio(y: np.ndarray, x: np.ndarray, eje: int = -1) -> np.ndarray:
    """Integra por trapecios, compatible con versiones viejas y nuevas de NumPy."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x=x, axis=eje)
    return np.trapz(y, x=x, axis=eje)


def beta_energia(T_MeV: Any, masa_MeV: float) -> np.ndarray:
    """Calcula beta=v/c desde energia cinetica usando gamma=1+T/(mc^2)."""
    T = np.asarray(T_MeV, dtype=float)
    gamma = 1.0 + T / masa_MeV
    return np.sqrt(np.maximum(1.0 - 1.0 / gamma**2, 0.0))


def beta_momento(p: Any, masa: float) -> np.ndarray:
    """Calcula beta desde momento p y masa expresados en unidades compatibles."""
    p = np.asarray(p, dtype=float)
    return p / np.sqrt(p**2 + masa**2)


def angulo_cherenkov(beta: Any, indice: Any) -> np.ndarray:
    """Devuelve theta_C en radianes; NaN representa una particula bajo umbral."""
    coseno = 1.0 / (np.asarray(beta, dtype=float) * np.asarray(indice, dtype=float))
    return np.where(coseno < 1.0, np.arccos(np.clip(coseno, -1.0, 1.0)), np.nan)


def parametros_umbral(masa_MeV: float, indice: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna energia total, energia cinetica y momento umbral relativistas."""
    n = np.asarray(indice, dtype=float)
    gamma = 1.0 / np.sqrt(1.0 - 1.0 / n**2)
    energia_total = gamma * masa_MeV
    energia_cinetica = energia_total - masa_MeV
    momento = masa_MeV / np.sqrt(n**2 - 1.0)
    return energia_total, energia_cinetica, momento


def indice_agua(lambda_nm: Any) -> np.ndarray:
    """Modelo de dispersion de Cauchy usado en los informes, con lambda en nm."""
    lam = np.asarray(lambda_nm, dtype=float)
    return 1.3240 + 3092.0 / lam**2


def rendimiento_cuantico(lambda_nm: Any) -> np.ndarray:
    """Interpolacion lineal de la QE bialcalina aproximada tipo R5912."""
    longitudes = np.array([270, 300, 330, 360, 390, 420, 450, 480,
                           510, 540, 570, 600, 630, 660, 700], dtype=float)
    qe = np.array([0, 0.12, 0.22, 0.25, 0.26, 0.25, 0.22, 0.18,
                   0.13, 0.09, 0.06, 0.035, 0.018, 0.008, 0], dtype=float)
    return np.interp(lambda_nm, longitudes, qe, left=0.0, right=0.0)


def muestrear_longitud_onda(n: int, lam_min: float, lam_max: float,
                            rng: np.random.Generator) -> np.ndarray:
    """Muestrea el espectro aproximado 1/lambda^2 por transformada inversa."""
    u = rng.random(n)
    return 1.0 / (1.0 / lam_min - u * (1.0 / lam_min - 1.0 / lam_max))


def media_fotoelectrones(p_GeV: Any, masa_GeV: Any, indice: float,
                         npe_beta_uno: float) -> np.ndarray:
    """Ley Npe proporcional a sin^2(theta), normalizada a beta=1."""
    beta = beta_momento(p_GeV, masa_GeV)
    sin2 = np.maximum(1.0 - 1.0 / (beta * indice)**2, 0.0)
    return npe_beta_uno * sin2 / (1.0 - 1.0 / indice**2)


def eficiencia_contador(p_GeV: Any, masa_GeV: Any, indice: float,
                        npe_beta_uno: float) -> np.ndarray:
    """Probabilidad Poisson de detectar uno o mas fotoelectrones."""
    return 1.0 - np.exp(-media_fotoelectrones(p_GeV, masa_GeV, indice, npe_beta_uno))


def borde_compton(E_gamma_MeV: Any) -> np.ndarray:
    """Energia cinetica maxima del electron Compton, para retrodispersion."""
    k = np.asarray(E_gamma_MeV, dtype=float) / ME_MEV
    return np.asarray(E_gamma_MeV) * 2.0 * k / (1.0 + 2.0 * k)


def muestrear_klein_nishina(energia_gamma: np.ndarray,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Muestrea energia del foton dispersado y coseno angular por rechazo.

    Implementa el algoritmo vectorizado del apendice comun/fotones.py; las
    muestras aceptadas siguen la distribucion diferencial de Klein-Nishina.
    """
    E = np.asarray(energia_gamma, dtype=float)
    k = E / ME_MEV
    eps0 = 1.0 / (1.0 + 2.0 * k)
    eps02 = eps0**2
    a1 = -np.log(eps0)
    a2 = a1 + 0.5 * (1.0 - eps02)
    eps = np.empty_like(E)
    cos_theta = np.empty_like(E)
    pendientes = np.arange(E.size)
    while pendientes.size:
        r1, r2, r3 = rng.random((3, pendientes.size))
        rama_log = a1[pendientes] > a2[pendientes] * r1
        candidato = np.where(
            rama_log,
            np.exp(-a1[pendientes] * r2),
            np.sqrt(eps02[pendientes] + (1.0 - eps02[pendientes]) * r2),
        )
        uno_menos_cos = (1.0 - candidato) / (candidato * k[pendientes])
        sin2 = uno_menos_cos * (2.0 - uno_menos_cos)
        aceptacion = 1.0 - candidato * sin2 / (1.0 + candidato**2)
        ok = aceptacion >= r3
        eps[pendientes[ok]] = candidato[ok]
        cos_theta[pendientes[ok]] = 1.0 - uno_menos_cos[ok]
        pendientes = pendientes[~ok]
    return E * eps, np.clip(cos_theta, -1.0, 1.0)


def raiz_biseccion(funcion: Callable[[float], float], a: float, b: float,
                   tol: float = 1e-12, max_iter: int = 200) -> float:
    """Busca una raiz con brentq si esta SciPy; si no, usa biseccion robusta."""
    if scipy_brentq is not None:
        return float(scipy_brentq(funcion, a, b, xtol=tol, maxiter=max_iter))
    fa, fb = funcion(a), funcion(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise ValueError("El intervalo no encierra una raiz.")
    for _ in range(max_iter):
        medio = 0.5 * (a + b)
        fm = funcion(medio)
        if abs(fm) <= tol or (b - a) / 2 <= tol:
            return medio
        if fa * fm <= 0:
            b, fb = medio, fm
        else:
            a, fa = medio, fm
    return 0.5 * (a + b)


def frank_tamm(lambda_nm: Any, beta: Any, indice: Any) -> np.ndarray:
    """Espectro d2N/(dx dlambda) en fotones/(cm nm)."""
    lam_cm = np.asarray(lambda_nm, dtype=float) * 1e-7
    factor = np.maximum(1.0 - 1.0/(np.asarray(beta)**2 * np.asarray(indice)**2), 0.0)
    return 2*np.pi*ALPHA / lam_cm**2 * factor * 1e-7


def integral_gauss(funcion: Callable[[np.ndarray], np.ndarray], a: float, b: float,
                   nodos: int) -> float:
    """Integra con cuadratura de Gauss-Legendre y nodos en [a,b]."""
    x, w = np.polynomial.legendre.leggauss(nodos)
    xx = 0.5*(b-a)*x + 0.5*(b+a)
    return float(0.5*(b-a)*np.sum(w*funcion(xx)))


def integrar_espectro(beta: float, lam_min: float, lam_max: float,
                      indice: Callable[[np.ndarray], np.ndarray],
                      metodo: str = "quad", puntos: int = 129) -> float:
    """Integra Frank-Tamm con quad, trapecio, Simpson o Gauss-Legendre."""
    funcion = lambda lam: frank_tamm(lam, beta, indice(lam))
    if metodo == "quad":
        if scipy_quad is not None:
            return float(scipy_quad(lambda x: float(funcion(np.array(x))),
                                    lam_min, lam_max, epsabs=0, epsrel=1e-12)[0])
        return integral_gauss(funcion, lam_min, lam_max, 512)
    x = np.linspace(lam_min, lam_max, puntos)
    y = funcion(x)
    if metodo == "trapecio":
        return float(trapecio(y, x))
    if metodo == "simpson":
        if puntos < 3 or puntos % 2 == 0:
            raise ValueError("Simpson compuesto requiere un numero impar de puntos >= 3.")
        h = (lam_max-lam_min)/(puntos-1)
        return float(h/3 * (y[0]+y[-1]+4*np.sum(y[1:-1:2])+2*np.sum(y[2:-1:2])))
    if metodo == "gauss":
        return integral_gauss(funcion, lam_min, lam_max, puntos)
    raise ValueError(f"Metodo no reconocido: {metodo}")


def n_analitico(beta: float, lam_min: float, lam_max: float, n: float) -> float:
    """Solucion cerrada cuando el indice no depende de lambda."""
    prefactor = 2*np.pi*ALPHA * (1/(lam_min*1e-7)-1/(lam_max*1e-7))
    return float(prefactor * max(1.0-1.0/(beta*n)**2, 0.0))


def rendimiento_detectado(beta: float, lam_min: float, lam_max: float,
                          nodos: int = 256) -> float:
    """Fotoelectrones/cm antes de aplicar la eficiencia geometrica de coleccion."""
    return integral_gauss(lambda lam: frank_tamm(lam, beta, indice_agua(lam))
                          * rendimiento_cuantico(lam), lam_min, lam_max, nodos)


def rendimiento_vector_beta(beta: np.ndarray, lam_min: float, lam_max: float,
                            nodos: int = 64) -> np.ndarray:
    """Integra en lambda para muchos beta de una vez; acelera el CSDA."""
    x, w = np.polynomial.legendre.leggauss(nodos)
    lam = 0.5*(lam_max-lam_min)*x + 0.5*(lam_max+lam_min)
    pesos = 0.5*(lam_max-lam_min)*w
    nlam = indice_agua(lam)[None, :]
    b = np.asarray(beta, dtype=float)[:, None]
    valores = frank_tamm(lam[None, :], b, nlam)
    return np.sum(valores*pesos[None, :], axis=1)


def delta_densidad_electron(beta_gamma: np.ndarray) -> np.ndarray:
    """Correccion de densidad de Sternheimer para agua del modulo de frenado."""
    C, x0, x1, a, k, d0 = 3.5017, 0.2400, 2.8004, 0.09116, 3.4773, 0.0
    x = np.log10(np.asarray(beta_gamma, dtype=float))
    return np.where(x >= x1, 2*np.log(10)*x-C,
                    np.where(x >= x0, 2*np.log(10)*x-C+a*(x1-x)**k,
                             d0*10**(2*(x-x0))))


def stopping_power_electron_water(T_MeV: Any) -> np.ndarray:
    """Frenado electronico en agua: colision Rohrlich-Carlson + radiacion simple."""
    T = np.asarray(T_MeV, dtype=float)
    gamma = 1.0 + T/ME_MEV
    beta2 = np.maximum(1.0-1.0/gamma**2, 1e-15)
    beta_gamma = np.sqrt(beta2)*gamma
    tau = T/ME_MEV
    I = 75e-6/ME_MEV  # Energia media de excitacion del agua, en unidades de m_e c^2.
    F = 1-beta2 + (tau**2/8-(2*tau+1)*np.log(2))/(tau+1)**2
    K = 0.307075
    ZA = 0.55508
    delta = delta_densidad_electron(beta_gamma)
    S_col = K/2*ZA/beta2 * (
        np.log(tau**2*(tau+2)/(2*I**2)) + F - delta)
    S_rad = S_col * 7.42*(T+ME_MEV)/800.0
    return S_col + S_rad  # Para agua, rho = 1 g/cm^3: MeV cm^2/g = MeV/cm.


def fotones_electron_CSDA(T0_MeV: float, lam_min: float = 300.0,
                          lam_max: float = 600.0, puntos_energia: int = 600
                          ) -> tuple[float, float]:
    """Fotones y recorrido sobre umbral mientras un electron se frena en agua.

    CSDA: integra dN/dx dividido por S(T), desde el umbral Cherenkov hasta T0.
    La cuadratura espectral vectorizada usa Gauss-Legendre de 64 nodos y la
    integral sobre energia se evalua por trapecios, igual que en el informe.
    """
    T_umbral = float(parametros_umbral(MASAS_MEV["electron"], 1.333)[1])
    if T0_MeV <= T_umbral:
        return 0.0, 0.0
    T = np.geomspace(T_umbral*1.0001, T0_MeV, puntos_energia)
    beta = beta_energia(T, MASAS_MEV["electron"])
    dNdx = rendimiento_vector_beta(beta, lam_min, lam_max)
    S = stopping_power_electron_water(T)
    camino = trapecio(1.0/S, T)
    fotones = trapecio(dNdx/S, T)
    return float(fotones), float(camino)
