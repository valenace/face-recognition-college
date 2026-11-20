#!/usr/bin/env python
"""Dry-run de la inscripción biométrica (solo lectura sobre la base).

Reproduce el pipeline de producto (`RegistroBiometrico.enrolar_usuario_headless`,
el que usa «Nuevo Registro» / «Re-enrolar») sobre el video de inscripción de
carlos, SIN escribir nada: no guarda JPGs en el dataset, no llama a
`guardar_centroide` y no toca usuarios, estudiantes ni embeddings.

Genera en salida_inscripcion/:
    inscripcion.json           una fila por cuadro analizado + resumen
    01_giro_tira.png           recortes ordenados por yaw (sin texto)
    01_giro_tira.json          cuadro y yaw de cada recorte
    02_descartes/              un recorte por motivo real ocurrido
    03_aceptados_112/          rostros 112x112 tal como los recibe ArcFace
    04_cuadro_completo.png     cuadro con caja y 5 landmarks
    originales/                versiones sin difuminar (ignorada por git)

Uso:
    venv/bin/python experiments/unc/figuras_tesis/inscripcion_dryrun.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.utils_facial import alinear_rostro, aplicar_clahe  # noqa: E402
from scripts.registro_unificado import RegistroBiometrico  # noqa: E402
from uniface import create_head_pose_estimator, create_spoofer  # noqa: E402
from uniface.face_utils import face_alignment  # noqa: E402

VIDEO_POR_DEFECTO = "data/unc/stds/carlos/VID_20260907_103851.mp4"
ESTUDIANTE = "carlos"
SALIDA_POR_DEFECTO = Path(__file__).resolve().parent / "salida_inscripcion"
UMBRAL_BLUR = 60
UMBRAL_BRILLO = 20
UMBRAL_LIVENESS = 0.90
FACTOR_BLUR_MEDIO = 0.0246


# ── Imágenes y privacidad ────────────────────────────────────────────────────
def guardar_png(imagen, ruta, dpi=300):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(ruta, format="PNG", dpi=(dpi, dpi))


def blur_medio(imagen):
    """Difuminado MEDIO de carlos: un solo GaussianBlur, sigma = 0.0246 * lado mayor."""
    if imagen is None or imagen.size == 0:
        return imagen
    alto, ancho = imagen.shape[:2]
    sigma = FACTOR_BLUR_MEDIO * max(alto, ancho)
    return cv2.GaussianBlur(imagen, (0, 0), sigmaX=sigma, sigmaY=sigma)


def blur_fuerte_region(imagen, caja):
    """Mismo difuminado fuerte de difuminar.py, aplicado a una región."""
    alto, ancho = imagen.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in caja]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(ancho, x2), min(alto, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = imagen[y1:y2, x1:x2]
    sigma = max(14.0, (x2 - x1) / 4.0)
    roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    imagen[y1:y2, x1:x2] = roi


def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def yaw_estimado(frame, caja, estimador):
    """Yaw (grados) del modelo de pose de uniface sobre un recorte con margen.

    No forma parte del flujo de inscripción: se usa solo para ordenar la tira.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in caja]
    lado = max(x2 - x1, y2 - y1)
    margen = int(0.3 * lado)
    alto, ancho = frame.shape[:2]
    recorte = frame[
        max(0, y1 - margen):min(alto, y2 + margen),
        max(0, x1 - margen):min(ancho, x2 + margen),
    ]
    if recorte.size == 0:
        return None
    try:
        resultado = estimador.estimate(recorte)
        return {
            "yaw": round(float(resultado.yaw), 2),
            "pitch": round(float(resultado.pitch), 2),
            "roll": round(float(resultado.roll), 2),
        }
    except Exception:
        return None


def composicion_tira(recortes, separacion=10):
    if not recortes:
        return None
    alto = max(r.shape[0] for r in recortes)
    ancho = sum(r.shape[1] for r in recortes) + separacion * (len(recortes) - 1)
    lienzo = np.full((alto, ancho, 3), 255, dtype=np.uint8)
    x = 0
    for recorte in recortes:
        h, w = recorte.shape[:2]
        lienzo[0:h, x:x + w] = recorte
        x += w + separacion
    return lienzo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=VIDEO_POR_DEFECTO)
    parser.add_argument("--salida", default=str(SALIDA_POR_DEFECTO))
    parser.add_argument(
        "--json",
        default="inscripcion.json",
        help="Nombre del JSON de salida (p. ej. inscripcion_v2.json)",
    )
    parser.add_argument(
        "--sin-figuras",
        action="store_true",
        help="Escribe solo el JSON, sin regenerar las imagenes 01-04",
    )
    args = parser.parse_args()

    salida = Path(args.salida)
    originales = salida / "originales"
    salida.mkdir(parents=True, exist_ok=True)
    originales.mkdir(parents=True, exist_ok=True)

    reg = RegistroBiometrico()  # lee centroides de pgvector (solo lectura)
    spoofer = create_spoofer()
    reg.spoofer = spoofer  # misma instancia para la puerta de liveness
    pose = create_head_pose_estimator()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, min(8, total_frames // 100)) if total_frames > 0 else 5

    filas = []
    aceptados = []
    descartes_unicos = {}  # motivo -> dict (primer caso)
    mejor_cuadro = None
    vectores = []
    frames_procesados = 0

    while len(vectores) < reg.max_muestras:
        ok, frame = cap.read()
        if not ok:
            break
        frames_procesados += 1
        if frames_procesados % step != 0:
            continue

        rostros = reg.detector.detect(frame)
        fila = {
            "cuadro": frames_procesados,
            "segundo": round((frames_procesados - 1) / fps, 4),
            "n_rostros": len(rostros),
            "ancho_rostro_px": None,
            "nitidez": None,
            "umbral_nitidez": UMBRAL_BLUR,
            "brillo": None,
            "umbral_brillo": UMBRAL_BRILLO,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "liveness_score": None,
            "liveness_is_real": None,
            "umbral_liveness": UMBRAL_LIVENESS,
            "decision": "descartado",
            "motivo": None,
            "pose_similitud_max": None,
            "bbox": None,
        }

        if len(rostros) == 0:
            fila["motivo"] = "SIN ROSTROS"
            filas.append(fila)
            continue

        if len(rostros) > 1:
            fila["motivo"] = "MULTIPLES ROSTROS"
            fila["ancho_rostro_px"] = round(
                max(float(r.bbox[2] - r.bbox[0]) for r in rostros), 2
            )
            mayor = max(rostros, key=lambda r: r.bbox[2] - r.bbox[0])
            pose_multi = yaw_estimado(frame, mayor.bbox, pose)
            if pose_multi:
                fila.update({"yaw": pose_multi["yaw"], "pitch": pose_multi["pitch"],
                             "roll": pose_multi["roll"]})
            if "MULTIPLES ROSTROS" not in descartes_unicos:
                x1 = int(min(r.bbox[0] for r in rostros))
                y1 = int(min(r.bbox[1] for r in rostros))
                x2 = int(max(r.bbox[2] for r in rostros))
                y2 = int(max(r.bbox[3] for r in rostros))
                descartes_unicos["MULTIPLES ROSTROS"] = {
                    "cuadro": frames_procesados,
                    "segundo": fila["segundo"],
                    "caja": [x1, y1, x2, y2],
                    "frame": frame.copy(),
                }
            filas.append(fila)
            continue

        rostro = rostros[0]
        bbox = [float(v) for v in rostro.bbox]
        fila["bbox"] = [round(v, 2) for v in bbox]
        fila["ancho_rostro_px"] = round(bbox[2] - bbox[0], 2)
        landmarks = np.asarray(rostro.landmarks, dtype=float)
        alineado = alinear_rostro(frame, landmarks)
        if alineado is not None:
            gris = cv2.cvtColor(alineado, cv2.COLOR_BGR2GRAY)
            fila["nitidez"] = round(float(cv2.Laplacian(gris, cv2.CV_64F).var()), 2)
            fila["brillo"] = round(float(np.mean(gris)), 2)

        pose_uno = yaw_estimado(frame, bbox, pose)
        if pose_uno:
            fila.update({"yaw": pose_uno["yaw"], "pitch": pose_uno["pitch"],
                         "roll": pose_uno["roll"]})

        try:
            spoof = spoofer.predict(frame, bbox)
            fila["liveness_score"] = round(float(spoof.confidence), 4)
            fila["liveness_is_real"] = bool(spoof.is_real)
        except Exception:
            pass

        es_valido, motivo, _color, *extra = reg._evaluar_calidad(
            frame, rostro, check_liveness=True
        )
        if not es_valido:
            fila["motivo"] = motivo
            if motivo not in descartes_unicos:
                x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                margen = int(0.15 * max(x2 - x1, y2 - y1))
                alto, ancho = frame.shape[:2]
                descartes_unicos[motivo] = {
                    "cuadro": frames_procesados,
                    "segundo": fila["segundo"],
                    "caja": [x1, y1, x2, y2],
                    "recorte": frame[
                        max(0, y1 - margen):min(alto, y2 + margen),
                        max(0, x1 - margen):min(ancho, x2 + margen),
                    ].copy(),
                    "frame": frame.copy(),
                }
            filas.append(fila)
            continue

        rostro_alineado = extra[0]
        img_limpia = aplicar_clahe(rostro_alineado)
        rostros_crop = reg.detector.detect(img_limpia)
        if not rostros_crop:
            fila["motivo"] = "SIN CROP"
            filas.append(fila)
            continue

        vector = reg.recognizer.get_normalized_embedding(
            img_limpia, rostros_crop[0].landmarks
        )
        vector = np.asarray(vector, dtype="float32").reshape(-1)
        max_sim = 0.0
        for previo in vectores:
            max_sim = max(max_sim, float(np.dot(vector, previo)))
        fila["pose_similitud_max"] = round(max_sim, 6)

        if max_sim > 0.95:
            fila["motivo"] = f"POSE REPETIDA ({max_sim:.2f})"
            if "POSE REPETIDA" not in descartes_unicos:
                x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                margen = int(0.15 * max(x2 - x1, y2 - y1))
                alto, ancho = frame.shape[:2]
                descartes_unicos["POSE REPETIDA"] = {
                    "cuadro": frames_procesados,
                    "segundo": fila["segundo"],
                    "caja": [x1, y1, x2, y2],
                    "recorte": frame[
                        max(0, y1 - margen):min(alto, y2 + margen),
                        max(0, x1 - margen):min(ancho, x2 + margen),
                    ].copy(),
                    "frame": frame.copy(),
                }
            filas.append(fila)
            continue

        # Aceptado: mismas operaciones que el flujo real
        vectores.append(vector)
        fila["decision"] = "aceptado"
        fila["motivo"] = "OK"
        alineado_112 = face_alignment(
            img_limpia, rostros_crop[0].landmarks, image_size=112
        )[0]
        aceptados.append(
            {
                "orden": len(vectores),
                "cuadro": frames_procesados,
                "segundo": fila["segundo"],
                "yaw": fila["yaw"],
                "ancho_rostro_px": fila["ancho_rostro_px"],
                "vector": vector,
                "alineado_112": alineado_112,
                "alineado_224": rostro_alineado,
                "bbox": bbox,
                "landmarks": landmarks,
            }
        )
        if (
            mejor_cuadro is None
            or (
                abs(fila["yaw"] or 0.0),
                -fila["ancho_rostro_px"],
            )
            < (
                abs(mejor_cuadro["yaw"] or 0.0),
                -mejor_cuadro["ancho"],
            )
        ):
            mejor_cuadro = {
                "cuadro": frames_procesados,
                "segundo": fila["segundo"],
                "ancho": fila["ancho_rostro_px"],
                "yaw": fila["yaw"],
                "frame": frame.copy(),
                "bbox": bbox,
                "landmarks": landmarks.copy(),
            }
        filas.append(fila)

    cap.release()

    if not vectores:
        raise SystemExit("El dry-run no aceptó ningún cuadro; no se genera nada.")

    # ── Promedio y similitudes ───────────────────────────────────────────────
    promedio = np.mean(np.stack(vectores, axis=0), axis=0)
    norma_promedio = float(np.linalg.norm(promedio))
    promedio_norm = promedio / norma_promedio

    sims_individuales = [float(np.dot(v, promedio_norm)) for v in vectores]

    guardado = reg.db_embeddings.get(ESTUDIANTE)
    if guardado is None:
        raise SystemExit(f"No hay embedding guardado para {ESTUDIANTE}.")
    guardado = np.asarray(guardado, dtype="float32").reshape(-1)
    sim_guardado = float(np.dot(promedio_norm, guardado / np.linalg.norm(guardado)))

    if not args.sin_figuras:
        # ── 01. Tira ordenada por yaw ────────────────────────────────────────────
        ordenados = sorted(aceptados, key=lambda a: a["yaw"] if a["yaw"] is not None else 0.0)
        if len(ordenados) > 7:
            indices = np.linspace(0, len(ordenados) - 1, 7).round().astype(int).tolist()
            seleccion = [ordenados[i] for i in indices]
        else:
            seleccion = ordenados
        tira = composicion_tira([blur_medio(a["alineado_224"]) for a in seleccion])
        meta_tira = [
            {"posicion": i + 1, "cuadro": a["cuadro"], "segundo": a["segundo"],
             "yaw": a["yaw"]}
            for i, a in enumerate(seleccion)
        ]
        guardar_png(tira, salida / "01_giro_tira.png")
        guardar_png(composicion_tira([a["alineado_224"] for a in seleccion]),
                    originales / "01_giro_tira.png")
        (salida / "01_giro_tira.json").write_text(
            json.dumps(meta_tira, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # ── 02. Descartes (un recorte por motivo real) ──────────────────────────
        carpeta_descartes = salida / "02_descartes"
        carpeta_descartes.mkdir(parents=True, exist_ok=True)
        meta_descartes = []
        for i, (motivo, datos) in enumerate(sorted(descartes_unicos.items()), start=1):
            slug = (
                motivo.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace(".", "")
            )
            nombre = f"{i:02d}_{slug}_cuadro_{datos['cuadro']:04d}.png"
            recorte = datos.get("recorte")
            if recorte is None:
                continue
            # Carlos con difuminado medio; cualquier otra persona con el fuerte.
            recorte_final = recorte.copy()
            if motivo == "MULTIPLES ROSTROS":
                rostros = reg.detector.detect(recorte)
                if rostros:
                    mayor = max(rostros, key=lambda r: r.bbox[2] - r.bbox[0])
                    x1, y1, x2, y2 = [int(round(v)) for v in mayor.bbox]
                    lado = max(x2 - x1, y2 - y1)
                    sigma = FACTOR_BLUR_MEDIO * lado
                    roi = recorte_final[
                        max(0, y1):min(recorte_final.shape[0], y2),
                        max(0, x1):min(recorte_final.shape[1], x2),
                    ]
                    roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
                    recorte_final[
                        max(0, y1):min(recorte_final.shape[0], y2),
                        max(0, x1):min(recorte_final.shape[1], x2),
                    ] = roi
                    for rostro in rostros:
                        if rostro is mayor:
                            continue
                        blur_fuerte_region(recorte_final, [float(v) for v in rostro.bbox])
            else:
                recorte_final = blur_medio(recorte_final)
            guardar_png(recorte_final, carpeta_descartes / nombre)
            guardar_png(recorte, originales / "02_descartes" / nombre)
            meta_descartes.append(
                {"archivo": nombre, "motivo": motivo, "cuadro": datos["cuadro"],
                 "segundo": datos["segundo"], "caja": datos["caja"]}
            )
        (carpeta_descartes / "descripcion.json").write_text(
            json.dumps(meta_descartes, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # ── 03. Aceptados 112 (entrada de ArcFace) + 3 en 4x ───────────────────
        carpeta_112 = salida / "03_aceptados_112"
        carpeta_4x = carpeta_112 / "4x"
        for aceptado in aceptados:
            nombre = f"{aceptado['orden']:02d}_cuadro_{aceptado['cuadro']:04d}.png"
            guardar_png(blur_medio(aceptado["alineado_112"]), carpeta_112 / nombre)
            guardar_png(aceptado["alineado_112"], originales / "03_aceptados_112" / nombre)
        n = len(aceptados)
        for indice in sorted({0, n // 2, n - 1}):
            aceptado = aceptados[indice]
            grande = cv2.resize(
                aceptado["alineado_112"], None, fx=4, fy=4,
                interpolation=cv2.INTER_LANCZOS4,
            )
            nombre = f"{aceptado['orden']:02d}_cuadro_{aceptado['cuadro']:04d}_4x.png"
            guardar_png(blur_medio(grande), carpeta_4x / nombre)
            guardar_png(grande, originales / "03_aceptados_112" / "4x" / nombre)

        # ── 04. Cuadro completo con caja y 5 puntos ─────────────────────────────
        if mejor_cuadro:
            marcado = mejor_cuadro["frame"].copy()
            # Difuminado medio de carlos dentro de su caja
            x1, y1, x2, y2 = [int(round(v)) for v in mejor_cuadro["bbox"]]
            alto, ancho = marcado.shape[:2]
            lado = max(x2 - x1, y2 - y1)
            sigma = FACTOR_BLUR_MEDIO * lado
            roi = marcado[max(0, y1):min(alto, y2), max(0, x1):min(ancho, x2)]
            roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
            marcado[max(0, y1):min(alto, y2), max(0, x1):min(ancho, x2)] = roi
            # Cualquier otra persona: difuminado fuerte (de difuminar.py)
            for rostro in reg.detector.detect(mejor_cuadro["frame"]):
                if iou([float(v) for v in rostro.bbox], mejor_cuadro["bbox"]) >= 0.5:
                    continue
                blur_fuerte_region(marcado, [float(v) for v in rostro.bbox])
            # Caja y puntos por encima del difuminado
            cv2.rectangle(marcado, (x1, y1), (x2, y2), (0, 190, 0), 3)
            for px, py in np.asarray(mejor_cuadro["landmarks"], dtype=float).astype(int):
                cv2.circle(marcado, (int(px), int(py)), 6, (0, 0, 255), -1)
                cv2.circle(marcado, (int(px), int(py)), 6, (255, 255, 255), 1)
            guardar_png(marcado, salida / "04_cuadro_completo.png")
            guardar_png(mejor_cuadro["frame"], originales / "04_cuadro_completo.png")

    # ── JSON ─────────────────────────────────────────────────────────────────
    por_motivo = {}
    for fila in filas:
        if fila["decision"] == "descartado":
            clave = (fila["motivo"] or "DESCONOCIDO").split(" (")[0]
            por_motivo[clave] = por_motivo.get(clave, 0) + 1
    yaws = [a["yaw"] for a in aceptados if a["yaw"] is not None]
    datos = {
        "video": args.video,
        "estudiante": ESTUDIANTE,
        "pipeline": "web/headless (RegistroBiometrico.enrolar_usuario_headless)",
        "configuracion": {
            "max_muestras": reg.max_muestras,
            "step_value": step,
            "fps": round(fps, 4),
            "total_frames_video": total_frames,
            "umbral_blur_laplaciano": UMBRAL_BLUR,
            "umbral_brillo_medio": UMBRAL_BRILLO,
            "umbral_liveness": UMBRAL_LIVENESS,
            "liveness_activo": True,
            "tamano_minimo_rostro_px": 60,
            "umbral_pose_repetida": 0.95,
            "un_solo_rostro": True,
        },
        "resumen": {
            "cuadros_analizados": len(filas),
            "aceptados": len(aceptados),
            "descartados": len(filas) - len(aceptados),
            "descartes_por_motivo": por_motivo,
            "yaw_min": min(yaws) if yaws else None,
            "yaw_max": max(yaws) if yaws else None,
        },
        "cuadros": filas,
        "aceptados": [
            {
                "orden": a["orden"],
                "cuadro": a["cuadro"],
                "segundo": a["segundo"],
                "yaw": a["yaw"],
                "ancho_rostro_px": a["ancho_rostro_px"],
                "embedding_primeros_6": [round(float(v), 6) for v in a["vector"][:6]],
                "embedding_norma": round(float(np.linalg.norm(a["vector"])), 6),
                "similitud_con_promedio": round(s, 6),
            }
            for a, s in zip(aceptados, sims_individuales)
        ],
        "promedio": {
            "dim": int(promedio.shape[0]),
            "primeros_6": [round(float(v), 6) for v in promedio_norm[:6]],
            "norma_antes_de_normalizar": round(norma_promedio, 6),
            "norma_despues_de_normalizar": round(
                float(np.linalg.norm(promedio_norm)), 6
            ),
        },
        "comparacion_con_guardado": {
            "similitud_coseno": round(sim_guardado, 6),
            "norma_guardado": round(float(np.linalg.norm(guardado)), 6),
            "fuente_guardado": "IMPORTADO (pickle historico)",
            "n_muestras_guardado": 50,
        },
        "privacidad": {
            "carlos": "GaussianBlur medio, sigma = 0.0246 * lado mayor, una pasada",
            "otras_personas": "GaussianBlur fuerte de difuminar.py (sigma = max(14, ancho/4), dos pasadas)",
            "originales": "salida_inscripcion/originales/ (ignorada por git)",
        },
    }
    (salida / args.json).write_text(
        json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[OK] Cuadros analizados: {len(filas)} · aceptados: {len(aceptados)} · "
          f"descartados: {len(filas) - len(aceptados)}")
    print(f"[OK] Descartes: {por_motivo}")
    print(f"[OK] Yaw aceptados: {min(yaws):.1f}° a {max(yaws):.1f}°" if yaws else "")
    print(f"[OK] Coseno promedio vs guardado: {sim_guardado:.4f}")
    print(f"[OK] Archivos en {salida}")


if __name__ == "__main__":
    main()
