"""Punto de entrada para regenerar datos y figuras del trabajo."""
from __future__ import annotations

from pathlib import Path

from graficas import crear_figuras_publicables
from modelo import CARPETA_SALIDA, PROJECT_ROOT, scipy_quad
from simulacion import (
    crear_carpetas,
    simular_cinematica_y_rich,
    simular_umbral_y_compton,
    simular_produccion_y_deteccion_fotonica,
)


def main() -> None:
    """Ejecuta la cadena física completa, de los umbrales a la señal óptica."""
    crear_carpetas()
    print("Simulación integrada: cinemática, anillos, umbrales y señal óptica")
    cinetica = simular_cinematica_y_rich()
    detector = simular_umbral_y_compton()
    fotones = simular_produccion_y_deteccion_fotonica()
    print(f"Muones que emiten en agua: {100*cinetica['muones_agua']['fraccion_emite']:.2f}%")
    print(f"Umbral gamma Compton en agua: {1000*detector['agua_compton']['E_gamma_min_MeV']:.1f} keV")
    print(f"Señal de muón en tanque: {fotones['muon_tanque_agua']['fotones_total']:.0f} fotones; "
          f"{fotones['muon_tanque_agua']['fotoelectrones_esperados']:.1f} fotoelectrones esperados")
    crear_figuras_publicables(CARPETA_SALIDA, PROJECT_ROOT / "figuras")
    print(f"Datos y SVG: {CARPETA_SALIDA}")
    print(f"Figuras PNG/PDF: {PROJECT_ROOT / 'figuras'}")
    if scipy_quad is None:
        print("SciPy no está instalado: se utilizaron las alternativas implementadas (Gauss-Legendre y bisección).")


if __name__ == "__main__":
    main()
