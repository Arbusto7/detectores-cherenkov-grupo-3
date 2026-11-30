"""Gráficas vectoriales SVG de las simulaciones y exportaciones de entrega."""
from __future__ import annotations

import csv
import html
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from reportlab.lib import colors
from reportlab.pdfgen import canvas
import pypdfium2 as pdfium

from modelo import COLORES

def _ticks_lineales(minimo: float, maximo: float, cantidad: int = 5) -> np.ndarray:
    """Crea divisiones uniformes para que las escalas sean faciles de leer."""
    if maximo <= minimo:
        maximo = minimo + 1.0
    return np.linspace(minimo, maximo, cantidad)

def _formato_tick(valor: float) -> str:
    """Reduce ceros innecesarios en las etiquetas de los ejes."""
    if valor != 0 and (abs(valor) >= 10000 or abs(valor) < 0.01):
        return f"{valor:.1e}"
    return f"{valor:.3g}"

def guardar_grafica_svg(
    ruta: Path,
    titulo: str,
    etiqueta_x: str,
    etiqueta_y: str,
    series: list[dict[str, Any]],
    *,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    xlog: bool = False,
    ylog: bool = False,
    igual: bool = False,
) -> None:
    """Dibuja curvas o puntos en SVG; cada serie lleva x, y, color y estilo."""
    ancho, alto = 1000, 590
    izquierda, arriba, abajo, derecha = 105, 70, 90, 270
    pw, ph = ancho - izquierda - derecha, alto - arriba - abajo
    if igual:
        lado = min(pw, ph)
        izquierda += (pw-lado)/2
        arriba += (ph-lado)/2
        pw = ph = lado
    validas: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    todos_x: list[float] = []
    todos_y: list[float] = []
    for serie in series:
        x = np.asarray(serie["x"], dtype=float).ravel()
        y = np.asarray(serie["y"], dtype=float).ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        if xlog:
            ok &= x > 0
        if ylog:
            ok &= y > 0
        x, y = x[ok], y[ok]
        if x.size:
            validas.append((serie, x, y))
            todos_x.extend(x.tolist())
            todos_y.extend(y.tolist())

    if not validas:
        return
    xmin, xmax = xlim or (min(todos_x), max(todos_x))
    ymin, ymax = ylim or (min(todos_y), max(todos_y))
    if xmin == xmax:
        xmax = xmin + 1.0
    if ymin == ymax:
        ymax = ymin + 1.0
    if not xlog and xlim is None:
        margen = 0.04 * (xmax - xmin)
        xmin, xmax = xmin - margen, xmax + margen
    if not ylog and ylim is None:
        margen = 0.07 * (ymax - ymin)
        ymin, ymax = min(0, ymin - margen), ymax + margen

    def tx(v: float) -> float:
        a = math.log10(v) if xlog else v
        lo = math.log10(xmin) if xlog else xmin
        hi = math.log10(xmax) if xlog else xmax
        return izquierda + (a - lo) / (hi - lo) * pw

    def ty(v: float) -> float:
        a = math.log10(v) if ylog else v
        lo = math.log10(ymin) if ylog else ymin
        hi = math.log10(ymax) if ylog else ymax
        return arriba + ph - (a - lo) / (hi - lo) * ph

    if xlog:
        xticks = 10.0 ** np.arange(math.ceil(math.log10(xmin)),
                                  math.floor(math.log10(xmax)) + 1)
    else:
        xticks = _ticks_lineales(xmin, xmax)
    if ylog:
        yticks = 10.0 ** np.arange(math.ceil(math.log10(ymin)),
                                  math.floor(math.log10(ymax)) + 1)
    else:
        yticks = _ticks_lineales(ymin, ymax)

    def txt(x: float, y: float, text: str, size: int = 15,
            anchor: str = "middle", extra: str = "") -> str:
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
                f'text-anchor="{anchor}" fill="#263746" {extra}>'
                f'{html.escape(text)}</text>')

    partes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" '
        f'viewBox="0 0 {ancho} {alto}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif}</style>',
        txt(ancho / 2, 38, titulo, 22, extra='font-weight="bold"'),
    ]
    for v in xticks:
        x = tx(float(v))
        partes.append(f'<line x1="{x:.1f}" y1="{arriba}" x2="{x:.1f}" '
                      f'y2="{arriba + ph}" stroke="#dce4e8"/>')
        partes.append(txt(x, arriba + ph + 24, _formato_tick(float(v)), 13))
    for v in yticks:
        y = ty(float(v))
        partes.append(f'<line x1="{izquierda}" y1="{y:.1f}" '
                      f'x2="{izquierda + pw}" y2="{y:.1f}" stroke="#dce4e8"/>')
        partes.append(txt(izquierda - 12, y + 5, _formato_tick(float(v)), 13, "end"))
    partes.extend([
        f'<line x1="{izquierda}" y1="{arriba + ph}" x2="{izquierda + pw}" '
        f'y2="{arriba + ph}" stroke="#334e5c" stroke-width="2"/>',
        f'<line x1="{izquierda}" y1="{arriba}" x2="{izquierda}" '
        f'y2="{arriba + ph}" stroke="#334e5c" stroke-width="2"/>',
        txt(izquierda + pw / 2, alto - 27, etiqueta_x, 16),
        txt(28, arriba + ph / 2, etiqueta_y, 16, extra='transform="rotate(-90 28 '
            f'{arriba + ph / 2:.1f})"'),
    ])

    for serie, x, y in validas:
        color = serie.get("color", "#147D92")
        estilo = serie.get("estilo", "linea")
        puntos = [(tx(float(a)), ty(float(b))) for a, b in zip(x, y)]
        if estilo in ("linea", "discontinua"):
            d = "M " + " L ".join(f"{a:.1f} {b:.1f}" for a, b in puntos)
            dash = ' stroke-dasharray="8,6"' if estilo == "discontinua" else ""
            partes.append(f'<path d="{d}" fill="none" stroke="{color}" '
                          f'stroke-width="3"{dash}/>')
        if estilo in ("puntos", "linea"):
            salto = max(1, len(puntos) // 250)
            for a, b in puntos[::salto]:
                partes.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.2" '
                              f'fill="{color}"/>')

    # Leyenda exterior: se conserva el area de los datos amplia y sin etiquetas cortadas.
    ley_x, ley_y = izquierda + pw + 24, arriba + 15
    for i, (serie, _, _) in enumerate(validas):
        y = ley_y + i * 27
        color = serie.get("color", "#147D92")
        partes.append(f'<line x1="{ley_x}" y1="{y - 5}" x2="{ley_x + 25}" '
                      f'y2="{y - 5}" stroke="{color}" stroke-width="3"/>')
        partes.append(txt(ley_x + 34, y, str(serie["etiqueta"]), 13, "start"))
    partes.append("</svg>")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(partes), encoding="utf-8")

# Exportación complementaria: figuras reproducibles en PNG y PDF vectorial.
# Los gráficos se reconstruyen directamente a partir de los CSV de cada corrida.

def _leer_csv(ruta: Path) -> list[dict[str, str]]:
    """Lee tablas CSV sin transformar sus valores originales."""
    with ruta.open('r', encoding='utf-8-sig', newline='') as archivo:
        return list(csv.DictReader(archivo))


def _numero(fila: dict[str, str], columna: str) -> float | None:
    """Devuelve un número finito, omitiendo NaN e infinitos de los CSV."""
    try:
        valor = float(fila[columna])
    except (KeyError, TypeError, ValueError):
        return None
    return valor if math.isfinite(valor) else None


def _color_reportlab(color: str):
    """Convierte un color hexadecimal a la representación de ReportLab."""
    return colors.HexColor(color)


def _ticks(minimo: float, maximo: float, log: bool) -> list[float]:
    """Calcula marcas regulares para que cada figura se lea con facilidad."""
    if log:
        inicio = math.ceil(math.log10(minimo))
        fin = math.floor(math.log10(maximo))
        valores = [10.0 ** k for k in range(inicio, fin + 1)]
        return valores if len(valores) >= 2 else [minimo, maximo]
    if math.isclose(minimo, maximo):
        return [minimo]
    paso = (maximo - minimo) / 5.0
    return [minimo + i * paso for i in range(6)]


def _texto_tick(valor: float, log: bool) -> str:
    if log and valor > 0:
        return f"10^{int(round(math.log10(valor)))}"
    if abs(valor) >= 1000 or (0 < abs(valor) < 0.01):
        return f"{valor:.1e}"
    return f"{valor:.3g}"


def _dibujar_figura(
    destino_pdf: Path,
    titulo: str,
    eje_x: str,
    eje_y: str,
    series: list[dict[str, Any]],
    *,
    x_log: bool = False,
    y_log: bool = False,
    puntos: bool = False,
) -> None:
    """Dibuja líneas o nubes de puntos en un PDF vectorial con ejes y unidades."""
    ancho, alto = 520.0, 360.0
    izq, der, abajo, arriba = 79.0, 505.0, 72.0, 285.0
    validas: list[dict[str, Any]] = []
    for serie in series:
        pares = []
        for x, y in serie['puntos']:
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                continue
            if (x_log and x <= 0) or (y_log and y <= 0):
                continue
            pares.append((float(x), float(y)))
        if pares:
            if not serie.get('preservar_orden'):
                pares.sort(key=lambda par: par[0])
            validas.append({**serie, 'puntos': pares})
    if not validas:
        raise ValueError(f"No hay datos finitos para la figura: {titulo}")

    xs = [x for s in validas for x, _ in s['puntos']]
    ys = [y for s in validas for _, y in s['puntos']]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    if not x_log:
        if xmin >= 0:
            xmin = 0.0
        margen_x = (xmax - xmin) * 0.04 or 1.0
        xmax += margen_x
        if xmin < 0:
            xmin -= margen_x
    else:
        if math.isclose(xmin, xmax):
            xmin, xmax = xmin / 1.2, xmax * 1.2
    if puntos:
        span = max(xmax - xmin, ymax - ymin)
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        xmin, xmax = cx - span / 2, cx + span / 2
        ymin, ymax = cy - span / 2, cy + span / 2
        centro = (izq + der) / 2
        semilado = (arriba - abajo) / 2
        izq, der = centro - semilado, centro + semilado
    if not y_log:
        if ymin >= 0:
            ymin = 0.0
        margen_y = (ymax - ymin) * 0.08 or 1.0
        ymax += margen_y
        if ymin < 0:
            ymin -= margen_y
    else:
        if math.isclose(ymin, ymax):
            ymin, ymax = ymin / 1.2, ymax * 1.2
        ymin = min(ymin, max(ymax / 1e5, 1e-16))
        ymax *= 1.15

    tx, ty = _ticks(xmin, xmax, x_log), _ticks(ymin, ymax, y_log)
    fxmin = math.log10(xmin) if x_log else xmin
    fxmax = math.log10(xmax) if x_log else xmax
    fymin = math.log10(ymin) if y_log else ymin
    fymax = math.log10(ymax) if y_log else ymax
    if math.isclose(fxmin, fxmax): fxmax = fxmin + 1.0
    if math.isclose(fymin, fymax): fymax = fymin + 1.0
    def px(v: float) -> float:
        u = math.log10(v) if x_log else v
        return izq + (u - fxmin) / (fxmax - fxmin) * (der - izq)
    def py(v: float) -> float:
        u = math.log10(v) if y_log else v
        return abajo + (u - fymin) / (fymax - fymin) * (arriba - abajo)

    c = canvas.Canvas(str(destino_pdf), pagesize=(ancho, alto), pageCompression=1)
    c.setTitle(titulo)
    c.setAuthor('Grupo 3 — simulaciones Cherenkov')
    c.setFillColor(colors.white)
    c.rect(0, 0, ancho, alto, stroke=0, fill=1)
    c.setFillColor(colors.HexColor('#12324A'))
    c.setFont('Helvetica-Bold', 14)
    c.drawCentredString(ancho / 2, 337, titulo)

    # Leyenda en dos columnas para que nunca tape las curvas.
    c.setFont('Helvetica', 8.5)
    for i, serie in enumerate(validas):
        columna, fila = i % 2, i // 2
        lx, ly = 82 + columna * 215, 317 - fila * 13
        color = _color_reportlab(serie['color'])
        c.setStrokeColor(color)
        c.setLineWidth(1.8)
        c.line(lx, ly + 2, lx + 17, ly + 2)
        if puntos or serie.get('puntos_marcadores'):
            c.setFillColor(color)
            c.circle(lx + 9, ly + 2, 2, stroke=0, fill=1)
        c.setFillColor(colors.HexColor('#233B4D'))
        c.drawString(lx + 22, ly - 1, serie['etiqueta'][:36])

    # Cuadrícula, marcas y nombres de escala.
    c.setFont('Helvetica', 7.5)
    for valor in ty:
        y = py(valor)
        c.setStrokeColor(colors.HexColor('#DCE5EA'))
        c.setLineWidth(0.45)
        c.line(izq, y, der, y)
        c.setFillColor(colors.HexColor('#526777'))
        c.drawRightString(izq - 7, y - 2.5, _texto_tick(valor, y_log))
    for valor in tx:
        x = px(valor)
        c.setStrokeColor(colors.HexColor('#E7EDF0'))
        c.setLineWidth(0.4)
        c.line(x, abajo, x, arriba)
        c.setFillColor(colors.HexColor('#526777'))
        c.drawCentredString(x, abajo - 14, _texto_tick(valor, x_log))
    c.setStrokeColor(colors.HexColor('#526777'))
    c.setLineWidth(0.85)
    c.line(izq, abajo, der, abajo)
    c.line(izq, abajo, izq, arriba)
    c.setFillColor(colors.HexColor('#233B4D'))
    c.setFont('Helvetica', 9)
    c.drawCentredString((izq + der) / 2, 31, eje_x)
    c.saveState()
    c.translate(22, (abajo + arriba) / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, eje_y)
    c.restoreState()

    # Curvas y puntos. Las series largas se deciman solo para el trazo, no en CSV.
    for serie in validas:
        color = _color_reportlab(serie['color'])
        pares = serie['puntos']
        c.setStrokeColor(color)
        c.setFillColor(color)
        c.setLineWidth(1.5)
        es_nube = serie.get('modo') == 'dispersion' or (puntos and serie.get('modo') != 'line')
        if not es_nube:
            paso = max(1, len(pares) // 1600)
            muestras = pares[::paso]
            for (x1, y1), (x2, y2) in zip(muestras, muestras[1:]):
                c.line(px(x1), py(y1), px(x2), py(y2))
            if len(muestras) == 1:
                c.circle(px(muestras[0][0]), py(muestras[0][1]), 2.2, stroke=0, fill=1)
            elif serie.get('puntos_marcadores'):
                for x, y in muestras[::max(1, len(muestras)//35)]:
                    c.circle(px(x), py(y), 2.0, stroke=0, fill=1)
        else:
            decimacion = max(1, len(pares) // 1800)
            radio = 1.2 if len(pares) > 300 else 2.0
            for x, y in pares[::decimacion]:
                c.circle(px(x), py(y), radio, stroke=0, fill=1)
    c.showPage()
    c.save()


def _pdf_a_png(ruta_pdf: Path, ruta_png: Path) -> None:
    """Rasteriza la página vectorial para obtener un PNG nítido de 150 dpi."""
    documento = pdfium.PdfDocument(str(ruta_pdf))
    pagina = documento[0]
    imagen = pagina.render(scale=2.1).to_pil()
    imagen.save(ruta_png, format='PNG', optimize=True)
    pagina.close()
    documento.close()


def _guardar_figura(
    carpeta: Path,
    nombre: str,
    titulo: str,
    eje_x: str,
    eje_y: str,
    series: list[dict[str, Any]],
    *, x_log: bool = False, y_log: bool = False, puntos: bool = False,
) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    pdf = carpeta / f'{nombre}.pdf'
    png = carpeta / f'{nombre}.png'
    _dibujar_figura(pdf, titulo, eje_x, eje_y, series, x_log=x_log, y_log=y_log, puntos=puntos)
    _pdf_a_png(pdf, png)


def _series_agrupadas(filas, xcol, ycol, gcol, nombres=None, seleccion=None):
    """Forma una lista de curvas a partir de una tabla larga agrupada."""
    grupos: dict[str, list[tuple[float, float]]] = {}
    for fila in filas:
        grupo = fila.get(gcol, 'serie')
        if seleccion and grupo not in seleccion:
            continue
        x, y = _numero(fila, xcol), _numero(fila, ycol)
        if x is not None and y is not None:
            grupos.setdefault(grupo, []).append((x, y))
    orden = seleccion or list(grupos)
    resultado = []
    for i, grupo in enumerate(orden):
        if grupo in grupos:
            resultado.append({
                'etiqueta': (nombres or {}).get(grupo, grupo),
                'puntos': grupos[grupo],
                'color': COLORES[i % len(COLORES)],
            })
    return resultado


def _histograma(valores, etiqueta, color, bins=45):
    datos = np.asarray([v for v in valores if math.isfinite(v)], dtype=float)
    if datos.size == 0:
        return {'etiqueta': etiqueta, 'puntos': [], 'color': color}
    frecuencias, bordes = np.histogram(datos, bins=bins)
    centros = (bordes[:-1] + bordes[1:]) / 2
    return {'etiqueta': etiqueta, 'puntos': list(zip(centros.tolist(), frecuencias.astype(float).tolist())), 'color': color, 'puntos_marcadores': True}


def crear_figuras_publicables(raiz_resultados: Path, carpeta_figuras: Path) -> None:
    """Crea las figuras del informe en PNG y PDF a partir de datos CSV.

    Las gráficas presentan resultados numéricos del modelo: no son mediciones
    experimentales. Los CSV originales se conservan por separado.
    """
    def tabla(etapa, archivo):
        return _leer_csv(raiz_resultados / etapa / 'datos' / archivo)

    s1 = 'cinetica_y_anillos_rich'
    s2 = 'umbrales_y_respuesta_compton'
    s3 = 'produccion_y_deteccion_fotonica'
    nombre_part = {'electron':'electrón', 'muon':'muón', 'pion':'pión', 'kaon':'kaón', 'proton':'protón'}

    filas = tabla(s1, 'angulo_vs_beta.csv')
    columnas = ['Aire', 'Aerogel 1.03', 'Agua', 'Diamante']
    series = []
    for i, col in enumerate(columnas):
        puntos_xy = []
        for fila in filas:
            x, y = _numero(fila, 'beta'), _numero(fila, col)
            if x is not None and y is not None: puntos_xy.append((x, y))
        series.append({'etiqueta': col, 'puntos': puntos_xy, 'color': COLORES[i]})
    _guardar_figura(carpeta_figuras, 'figura_01_angulo_beta', 'El ángulo crece al acercarse a la velocidad de la luz', 'beta = v/c', 'Ángulo Cherenkov (grados)', series)

    filas = tabla(s2, 'energia_umbral_vs_indice.csv')
    series = _series_agrupadas(filas, 'n', 'T_umbral_MeV', 'particula', nombres=nombre_part, seleccion=['electron','muon','pion','proton'])
    _guardar_figura(carpeta_figuras, 'figura_02_umbral_indice', 'El medio y la masa fijan la energía umbral', 'Índice de refracción n', 'Energía cinética umbral (MeV, escala log)', series, y_log=True)

    filas = tabla(s1, 'angulo_vs_energia_agua.csv')
    series = _series_agrupadas(filas, 'T_MeV', 'theta_grados', 'particula', nombres=nombre_part, seleccion=['electron','muon','pion','kaon','proton'])
    _guardar_figura(carpeta_figuras, 'figura_03_angulo_energia', 'El ángulo depende de la energía de cada especie', 'Energía cinética (MeV)', 'Ángulo Cherenkov (grados)', series, x_log=True)

    filas = tabla(s1, 'rich_anillo_primer_evento.csv')
    resumen_rich = tabla(s1, 'rich_eventos_resumen.csv')
    series = []
    for i, part in enumerate(['pion','kaon','proton']):
        radios = [_numero(r,'radio_medio_cm') for r in resumen_rich if r.get('particula') == part]
        radios = [r for r in radios if r is not None]
        radio_medio = float(np.mean(radios))
        phi = np.linspace(0, 2*np.pi, 361)
        anillo = list(zip((radio_medio*np.cos(phi)).tolist(), (radio_medio*np.sin(phi)).tolist()))
        series.append({'etiqueta': nombre_part[part]+' (radio medio)', 'puntos': anillo,
                       'color': COLORES[i], 'modo':'line', 'preservar_orden':True})
        hits = [(_numero(r,'x_cm'), _numero(r,'y_cm')) for r in filas if r.get('particula') == part]
        hits = [(x,y) for x,y in hits if x is not None and y is not None]
        series.append({'etiqueta': 'Impactos '+nombre_part[part], 'puntos': hits,
                       'color': COLORES[i], 'modo':'dispersion'})
    _guardar_figura(carpeta_figuras, 'figura_04_anillos_rich', 'Anillos RICH: radios medios y eventos simulados', 'Posición horizontal x (cm)', 'Posición vertical y (cm)', series, puntos=True)

    filas = tabla(s1, 'rich_separacion.csv')
    series = []
    for i, (col, label) in enumerate([('theta_pion_mrad','pión'),('theta_kaon_mrad','kaón'),('theta_proton_mrad','protón')]):
        pts = [(_numero(r,'p_GeV_c'), _numero(r,col)) for r in filas]
        pts = [(x,y) for x,y in pts if x is not None and y is not None]
        series.append({'etiqueta':label, 'puntos':pts, 'color':COLORES[i], 'puntos_marcadores':True})
    _guardar_figura(carpeta_figuras, 'figura_05_separacion_rich', 'Los ángulos de las especies convergen a alto momento', 'Momento (GeV/c)', 'Ángulo del anillo (mrad)', series)

    filas = tabla(s2, 'eficiencia_contador.csv')
    series = _series_agrupadas(filas, 'p_GeV_c', 'eficiencia', 'particula', nombres=nombre_part, seleccion=['pion','kaon','proton'])
    _guardar_figura(carpeta_figuras, 'figura_06_eficiencia', 'El contador responde al cruzar el umbral', 'Momento (GeV/c)', 'Probabilidad de disparo', series)

    filas = tabla(s2, 'agua_compton.csv')
    pts = [(_numero(r,'E_gamma_MeV'), 100*_numero(r,'fraccion_electron_sobre_umbral')) for r in filas if _numero(r,'fraccion_electron_sobre_umbral') is not None]
    series = [{'etiqueta':'Electrones por encima del umbral', 'puntos':pts, 'color':COLORES[1], 'puntos_marcadores':True}]
    _guardar_figura(carpeta_figuras, 'figura_07_compton', 'La señal gamma aparece mediante electrones Compton', 'Energía del gamma (MeV)', 'Electrones sobre umbral (%)', series)

    filas = tabla(s3, 'convergencia_integracion.csv')
    series = []
    for i,(col,label) in enumerate([('error_trapecio','Trapecio compuesto'),('error_simpson','Simpson compuesto'),('error_gauss','Gauss–Legendre')]):
        pts=[(_numero(r,'puntos'),_numero(r,col)) for r in filas]
        pts=[(x,y) for x,y in pts if x is not None and y is not None and y>0]
        series.append({'etiqueta':label,'puntos':pts,'color':COLORES[i],'puntos_marcadores':True})
    _guardar_figura(carpeta_figuras, 'figura_08_convergencia', 'La integral converge al aumentar la resolución', 'Número de puntos o nodos', 'Error relativo', series, y_log=True)

    filas = tabla(s3, 'electrones_agua_CSDA.csv')
    pts=[(_numero(r,'T0_MeV'),_numero(r,'fotones')) for r in filas]
    pts=[(x,y) for x,y in pts if x is not None and y is not None]
    _guardar_figura(carpeta_figuras, 'figura_09_electron_csda', 'Más energía inicial produce más luz en el frenado', 'Energía inicial del electrón (MeV)', 'Fotones Cherenkov estimados', [{'etiqueta':'Aproximación CSDA en agua','puntos':pts,'color':COLORES[0],'puntos_marcadores':True}])

    filas = tabla(s3, 'espectro_y_QE.csv')
    for fname, ycol, title, ylabel, color in [
        ('figura_10_espectro','emision_fotones_cm_nm','La emisión intrínseca favorece longitudes cortas','Emisión (fotones/cm/nm)',COLORES[1]),
        ('figura_11_respuesta_sensor','QE','La eficiencia cuántica selecciona los fotones detectados','Eficiencia cuántica QE',COLORES[2]),
    ]:
        pts=[(_numero(r,'lambda_nm'),_numero(r,ycol)) for r in filas]
        pts=[(x,y) for x,y in pts if x is not None and y is not None]
        _guardar_figura(carpeta_figuras, fname, title, 'Longitud de onda (nm)', ylabel, [{'etiqueta':ycol,'puntos':pts,'color':color}])

    filas = tabla(s3, 'fotones_vs_beta.csv')
    series=[]
    for i,(col,label) in enumerate([('N_constante','Índice constante'),('N_dispersivo','Dispersión del agua')]):
        pts=[(_numero(r,'beta'),_numero(r,col)) for r in filas]
        pts=[(x,y) for x,y in pts if x is not None and y is not None]
        series.append({'etiqueta':label,'puntos':pts,'color':COLORES[i]})
    _guardar_figura(carpeta_figuras, 'figura_12_fotones_beta', 'La producción aumenta por encima del umbral', 'beta = v/c', 'Fotones por cm (banda del modelo)', series)

    filas = tabla(s3, 'muones_MC.csv')
    fotones=[_numero(r,'fotones') for r in filas]
    fotoelectrones=[_numero(r,'fotoelectrones') for r in filas]
    _guardar_figura(carpeta_figuras, 'figura_13_distribucion_fotones', 'Distribución simulada de fotones por muón', 'Fotones por evento', 'Número de eventos', [_histograma([x for x in fotones if x is not None],'Simulación Monte Carlo',COLORES[0])])
    _guardar_figura(carpeta_figuras, 'figura_14_distribucion_fotoelectrones', 'El sensor registra una fracción de los fotones', 'Fotoelectrones por evento', 'Número de eventos', [_histograma([x for x in fotoelectrones if x is not None],'Distribución simulada',COLORES[1])])
