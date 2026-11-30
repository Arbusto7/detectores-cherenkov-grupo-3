# Entrega académica — Grupo 3

**Tema:** Radiación y detectores Cherenkov: de la condición de emisión a la señal óptica  
**Integrantes:** Juan Agurto, Esteban Pantoja y Nixon Benavides  
**Asesor:** Prof. Jaime A. Betancourt  
**Asignatura:** Herramientas Computacionales para la Física — Universidad de Nariño, 2026

Esta carpeta reúne la entrega solicitada por la rúbrica. El informe presenta los resultados en una sola secuencia física; el código separa sus funciones para que sea fácil de ejecutar y revisar.

## Requisitos de la rúbrica

| Elemento | Archivo o carpeta |
|---|---|
| Código funcional y modular: modelo, simulación, figuras y programa principal | `src/` |
| Parámetros de entrada separados del código | `datos/entrada/parametros_modelo.csv` |
| Datos y resultados en CSV/JSON | `resultados/referencia/` y `resultados/ejecucion/` |
| Figuras PNG y PDF vectorial, con ejes y unidades | `figuras/` |
| Instrucciones de ejecución | `README.md` y `requirements.txt` |
| Informe editable y versión PDF | `informe/informe.tex` y `informe/informe.pdf` |
| Póster académico final | `poster/poster_final.pdf` |
| Repositorio Git | historial local `.git/` incluido en el paquete ZIP |

## Archivos principales

- `src/modelo.py`: constantes, ecuaciones físicas, cuadraturas, umbrales y funciones de respuesta.
- `src/simulacion.py`: simulaciones de cinemática/RICH, umbrales/Compton y producción/detección de fotones.
- `src/graficas.py`: gráficas SVG y generación de 14 figuras PNG/PDF directamente desde CSV.
- `src/main.py`: punto único de entrada para regenerar los resultados.
- `datos/entrada/parametros_modelo.csv`: masas, índices de refracción, eficiencia ilustrativa y semillas aleatorias.
- `resultados/referencia/`: tablas y resúmenes de referencia conservados sin sobrescribir.
- `resultados/ejecucion/`: archivos creados al correr el código, organizados por tema.
- `resultados/registro_ejecucion.txt`: constancia de ejecución sin errores en esta computadora.
- `figuras/`: 14 gráficas en PNG y PDF vectorial, con escalas, leyendas y unidades.
- `informe/`: fuente LaTeX y PDF final compilado.
- `poster/`: PDF final del póster, con la identificación del Grupo 3 incorporada en el encabezado.
- `repositorio/README.md`: instrucciones para vincular el repositorio local con GitHub.

Los gráficos representan resultados de simulación, no mediciones tomadas con un detector construido. Los datos de referencia se guardan aparte; ejecutar el programa escribe los resultados nuevos en `resultados/ejecucion/`.

## Ejecutar el código

Se requiere Python 3.10 o posterior. Desde esta carpeta:

```powershell
python -m pip install -r requirements.txt
python src/main.py
```

SciPy es opcional. Cuando está instalado, se usa para integración adaptativa y búsqueda de raíces de Brent. Cuando no está, el código utiliza las alternativas implementadas de Gauss–Legendre y bisección. La ejecución crea CSV/JSON/SVG en `resultados/ejecucion/` y las figuras PNG/PDF en `figuras/`.

## Editar y compilar el informe

El informe puede editarse en Overleaf. Mantenga juntas las carpetas `informe/` y `figuras/`, cargue `informe/informe.tex` y selecciónelo como documento principal. El PDF compilado ya está en `informe/informe.pdf`.

## GitHub

El paquete incluye el historial Git local. Para publicarlo desde una cuenta autorizada del grupo, creen un repositorio vacío y, desde esta carpeta, enlácenlo y suban la rama:

```powershell
git remote add origin <URL-del-repositorio-del-grupo>
git branch -M main
git push -u origin main
```
