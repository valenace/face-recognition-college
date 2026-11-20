#!/usr/bin/env python
"""Tarea 3 — difuminado de rostros de personas NO inscritas.

Regla de privacidad (distinta y mas estricta que la del motor): un rostro queda
visible solo si su mejor similitud coseno contra los centroides es >= 0.40 y el
alias esta en el conjunto consentido. Todo lo demas (incluidos rostros de menos
de 40 px, que no se pueden verificar) se difumina con un gaussiano fuerte.

La deteccion combina la imagen completa con teselas ampliadas 2x: en capturas de
pagina (por ejemplo /en-vivo/, donde el video ocupa ~840 px de ancho) las caras
quedan en ~25 px y el detector de la imagen completa no las ve todas.

El script es idempotente: siempre parte de salida/originales/ (version intacta,
ignorada por git) y reescribe la version difuminada en salida/.

Uso:

    venv/bin/python experiments/unc/figuras_tesis/difuminar.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.utils_facial import embedding_facial  # noqa: E402
from scripts.asistencia_unificada_optimizada import MotorAsistencia  # noqa: E402

SALIDA_POR_DEFECTO = Path(__file__).resolve().parent / "salida"
VISIBLES = {
    "alexa", "bob", "carlos", "dani", "fran",
    "jesus", "jose", "kate", "kevin", "val",
}
SIMILITUD_PARA_VISIBLE = 0.40
ANCHO_MINIMO_IDENTIFICABLE = 40
CONFIANZA_DETECCION = 0.50
IMAGENES = [
    "01_cuadro_original.png",
    "02_deteccion.png",
    "10_directorio.png",
    "11_sesion_detalle.png",
    "11b_sesion_intrusos.png",
    "12_en_vivo.png",
]
# La figura 02 es el mismo cuadro que 01 con anotaciones: las decisiones de
# privacidad se toman sobre el original limpio para que sean identicas.
FUENTE_DETECCION = {"02_deteccion.png": "01_cuadro_original.png"}


def _iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def difuminar_region(imagen, caja):
    alto, ancho = imagen.shape[:2]
    x1, y1, x2, y2 = caja
    mx = (x2 - x1) * 0.12
    my = (y2 - y1) * 0.12
    x1 = max(0, int(x1 - mx))
    y1 = max(0, int(y1 - my))
    x2 = min(ancho, int(x2 + mx))
    y2 = min(alto, int(y2 + my))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = imagen[y1:y2, x1:x2]
    sigma = max(14.0, (x2 - x1) / 4.0)
    roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    imagen[y1:y2, x1:x2] = roi


def identificar(motor, frame, bbox, landmarks):
    """Devuelve (alias_top1, similitud) con la misma funcion del motor."""
    if (bbox[2] - bbox[0]) < ANCHO_MINIMO_IDENTIFICABLE:
        return None, None
    vector = embedding_facial(motor.recognizer, frame, landmarks)
    vector = np.asarray(vector, dtype="float32").reshape(1, -1)
    distancias, indices = motor.indice_faiss.search(
        vector, len(motor.nombres_lista)
    )
    return motor.nombres_lista[int(indices[0][0])], float(distancias[0][0])


def detectar(motor, imagen):
    """Imagen completa + teselas 2x2 ampliadas 2x, con solape del 12 %."""
    alto, ancho = imagen.shape[:2]
    detecciones = []

    def agregar(rostro, dx=0.0, dy=0.0, escala=1.0, origen="completa"):
        bbox = [
            float(rostro.bbox[0]) / escala + dx,
            float(rostro.bbox[1]) / escala + dy,
            float(rostro.bbox[2]) / escala + dx,
            float(rostro.bbox[3]) / escala + dy,
        ]
        detecciones.append(
            {
                "bbox": bbox,
                "confianza": float(rostro.confidence),
                "landmarks": np.asarray(rostro.landmarks, dtype=float) / escala
                + np.array([dx, dy]),
                "origen": origen,
            }
        )

    for rostro in motor.detector.detect(imagen):
        if float(rostro.confidence) >= CONFIANZA_DETECCION:
            agregar(rostro)

    # Ventana deslizante pequena (400x300 a 3x): las teselas grandes se reducen
    # dentro del detector y las caras pequenas (10-30 px en capturas de pagina)
    # se pierden.
    tw, th, paso, escala_tesela = 400, 300, 150, 3
    for y in range(0, alto, paso):
        for x in range(0, ancho, paso):
            x2 = min(x + tw, ancho)
            y2 = min(y + th, alto)
            if x2 - x < 120 or y2 - y < 100:
                continue
            recorte = imagen[y:y2, x:x2]
            grande = cv2.resize(
                recorte, None, fx=escala_tesela, fy=escala_tesela,
                interpolation=cv2.INTER_CUBIC,
            )
            for rostro in motor.detector.detect(grande):
                if float(rostro.confidence) < CONFIANZA_DETECCION:
                    continue
                agregar(
                    rostro, dx=x, dy=y, escala=escala_tesela, origen="tesela"
                )

    finales = []
    # Primero las detecciones de la imagen completa (son las que pueden quedar
    # visibles tras identificarse); las de tesela solo difuminan.
    for det in sorted(
        detecciones,
        key=lambda d: (d["origen"] == "completa", d["confianza"]),
        reverse=True,
    ):
        if all(_iou(det["bbox"], f["bbox"]) < 0.5 for f in finales):
            finales.append(det)
    return finales


def procesar(motor, nombre, salida, originales, manuales, visibles):
    ruta_final = salida / nombre
    original = originales / nombre
    if not original.exists():
        if not ruta_final.exists():
            print(f"[AVISO] Falta {ruta_final}")
            return None
        originales.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ruta_final, original)

    imagen = cv2.imread(str(original))
    if imagen is None:
        print(f"[AVISO] No se pudo leer {original}")
        return None

    fuente = FUENTE_DETECCION.get(nombre)
    if fuente and (originales / fuente).exists():
        imagen_deteccion = cv2.imread(str(originales / fuente))
    else:
        imagen_deteccion = imagen

    detecciones = detectar(motor, imagen_deteccion)
    decisiones = []
    for det in detecciones:
        ancho = det["bbox"][2] - det["bbox"][0]
        alias, sim = (None, None)
        if det["origen"] == "completa" and ancho >= ANCHO_MINIMO_IDENTIFICABLE:
            alias, sim = identificar(
                motor, imagen_deteccion, det["bbox"], det["landmarks"]
            )
        visible = bool(
            alias in visibles
            and sim is not None
            and sim >= SIMILITUD_PARA_VISIBLE
        )
        decisiones.append((det, alias, sim, visible))

    cajas_visibles = [det["bbox"] for det, _, _, vis in decisiones if vis]

    def dentro_de_visible(bbox):
        """Duplicado (tesela) de una cara que ya quedo visible: no se difumina."""
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        for b in cajas_visibles:
            mx = 0.15 * (b[2] - b[0])
            my = 0.15 * (b[3] - b[1])
            if b[0] - mx <= cx <= b[2] + mx and b[1] - my <= cy <= b[3] + my:
                return True
        return False

    detalle = []
    difuminados = 0
    for det, alias, sim, visible in decisiones:
        if not visible and not dentro_de_visible(det["bbox"]):
            difuminar_region(imagen, det["bbox"])
            difuminados += 1
        detalle.append(
            {
                "bbox": [round(float(v), 1) for v in det["bbox"]],
                "ancho_px": round(float(det["bbox"][2] - det["bbox"][0]), 1),
                "confianza_detector": round(det["confianza"], 4),
                "origen": det["origen"],
                "top1": alias,
                "similitud": None if sim is None else round(sim, 4),
                "visible": visible,
            }
        )

    for caja in manuales.get(nombre, []):
        difuminar_region(imagen, caja)
        detalle.append({"bbox": caja, "manual": True, "visible": False})
        difuminados += 1

    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(ruta_final, format="PNG", dpi=(300, 300))

    return {
        "archivo": nombre,
        "rostros_detectados": len(detecciones),
        "difuminados": difuminados,
        "rostros": detalle,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", default=str(SALIDA_POR_DEFECTO))
    parser.add_argument("--manuales", default=None, help="JSON con cajas manuales")
    parser.add_argument(
        "--excluir",
        default="",
        help="Alias separados por coma que NO deben quedar visibles (p. ej. val)",
    )
    args = parser.parse_args()

    salida = Path(args.salida)
    originales = salida / "originales"
    excluidos = {a.strip() for a in args.excluir.split(",") if a.strip()}
    visibles = VISIBLES - excluidos
    if excluidos:
        print(f"[INFO] Alias excluidos de los visibles: {sorted(excluidos)}")
    manuales = {}
    ruta_manuales = (
        Path(args.manuales)
        if args.manuales
        else salida.parent / "cajas_manuales.json"
    )
    if ruta_manuales.exists():
        manuales = json.loads(ruta_manuales.read_text(encoding="utf-8"))
        print(f"[INFO] Cajas manuales: {ruta_manuales}")

    motor = MotorAsistencia(registrar_csv=False)
    informe = []
    for nombre in IMAGENES:
        resultado = procesar(motor, nombre, salida, originales, manuales, visibles)
        if resultado:
            informe.append(resultado)
            print(
                f"[OK] {nombre}: {resultado['rostros_detectados']} rostros, "
                f"{resultado['difuminados']} difuminados"
            )

    (salida / "difuminado.json").write_text(
        json.dumps(
            {
                "regla": {
                    "visibles": sorted(visibles),
                    "excluidos": sorted(excluidos),
                    "similitud_minima_para_visible": SIMILITUD_PARA_VISIBLE,
                    "ancho_minimo_identificable_px": ANCHO_MINIMO_IDENTIFICABLE,
                    "confianza_deteccion": CONFIANZA_DETECCION,
                    "nota": "Filtro de privacidad mas estricto que la decision del motor. "
                    "Las detecciones por tesela solo se usan para difuminar (nunca para "
                    "dejar visible).",
                },
                "imagenes": informe,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("[OK] Informe:", salida / "difuminado.json")


if __name__ == "__main__":
    main()
