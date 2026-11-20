#!/usr/bin/env python
"""Tarea 1 — recorrido de un rostro por el motor real.

Procesa el video con `MotorAsistencia` tal como está calibrado (no se modifica
el motor, la configuración ni la base), elige un cuadro donde el estudiante
elegido está confirmado, de frente y con el rostro de 60 px o más, y exporta:

    01_cuadro_original.png   cuadro completo
    02_deteccion.png         cajas de RetinaFace (el elegido con nombre y landmarks)
    03_recorte.png           recorte del rostro tal como sale del detector
    04_alineado.png          rostro alineado 112x112 (antes de CLAHE)
    05_clahe.png             rostro alineado 112x112 (despues de CLAHE; entrada real de ArcFace)
    datos_recorrido.json     todos los numeros reales de la decision

Uso (desde la raiz del repositorio):

    venv/bin/python experiments/unc/figuras_tesis/recorrido_rostro.py --estudiante carlos

`--max-frames` existe solo para pruebas rapidas del script.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.utils_facial import aplicar_clahe, embedding_facial  # noqa: E402
from scripts.asistencia_unificada_optimizada import MotorAsistencia  # noqa: E402
from uniface.face_utils import face_alignment  # noqa: E402

VIDEO_POR_DEFECTO = "data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4"
VIDEO_ORIGEN = "data/unc/salon/VID_20260907_102851.mp4"
OFFSET_ORIGEN = 1080  # cuadros de la parte 1 (0-36 s); el corte de la parte 2 es exacto
UMBRAL_ANCHO_MINIMO = 60  # requisito de la figura (y del anti-spoofing)
SALIDA_POR_DEFECTO = Path(__file__).resolve().parent / "salida"


# ── Utilidades ────────────────────────────────────────────────────────────────
def _iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


class LectorVideo:
    """Lectura por numero de cuadro con verificacion de posicion."""

    def __init__(self, ruta):
        self.ruta = str(ruta)
        self.cap = cv2.VideoCapture(self.ruta)
        if not self.cap.isOpened():
            raise SystemExit(f"No se pudo abrir el video: {ruta}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def leer(self, indice0):
        """Devuelve el cuadro `indice0` (0-based) o None si no se pudo posicionar."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, indice0)
        ok, frame = self.cap.read()
        if ok and int(round(self.cap.get(cv2.CAP_PROP_POS_FRAMES))) == indice0 + 1:
            return frame
        # Respaldo: retroceder y leer en secuencia
        inicio = max(0, indice0 - 15)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
        siguiente = inicio
        while siguiente <= indice0:
            ok, frame = self.cap.read()
            if not ok:
                return None
            siguiente += 1
            if siguiente == indice0 + 1:
                return frame
        return None

    def cerrar(self):
        self.cap.release()


class MotorConVotos(MotorAsistencia):
    """Motor real + registro exacto de los votos de identidad del estudiante.

    Solo se instrumenta `_contar_voto` (se hereda el resto tal cual). Se guardan
    los votos que el propio motor conto para el alias objetivo, de modo que el
    JSON pueda citar los cuadros exactos de los 3 votos que confirmaron.
    """

    def __init__(self, objetivo, *args, **kwargs):
        self.objetivo = objetivo
        self.votos_observados = {}  # (track_id, frame_idx) -> {"conteo": n, "candidato": ...}
        super().__init__(*args, **kwargs)

    def _contar_voto(self, t_id, candidato):
        conteo = super()._contar_voto(t_id, candidato)
        if candidato == self.objetivo:
            self.votos_observados[(t_id, self.frame_idx)] = {
                "candidato": candidato,
                "conteo": conteo,
            }
        return conteo


def detectar_rostros(motor, frame):
    """Las mismas detecciones que procesa el motor (confianza y tamano reales)."""
    return [
        r
        for r in motor.detector.detect(frame)
        if (r.bbox[2] - r.bbox[0]) > motor.tamano_minimo_rostro
        and float(r.confidence) >= motor.confianza_minima_deteccion
    ]


def frontalidad(rostro):
    """Heuristica documentada: ojos separados respecto al ancho y mirada al frente."""
    lm = np.asarray(rostro.landmarks, dtype=float)
    ancho = float(rostro.bbox[2] - rostro.bbox[0])
    ojo_i, ojo_d, nariz = lm[0], lm[1], lm[2]
    dx = abs(float(ojo_d[0] - ojo_i[0]))
    dy = abs(float(ojo_d[1] - ojo_i[1]))
    ratio = dx / max(ancho, 1e-6)
    inclinacion = dy / max(dx, 1e-6)
    nariz_centrada = (
        min(ojo_i[0], ojo_d[0]) - 0.3 * dx
        <= nariz[0]
        <= max(ojo_i[0], ojo_d[0]) + 0.3 * dx
    )
    return {
        "ratio_ojos_ancho": round(ratio, 4),
        "inclinacion_ojos": round(inclinacion, 4),
        "nariz_centrada": bool(nariz_centrada),
        "frontal_valida": bool(ratio >= 0.15 and nariz_centrada),
        "score": round(ratio * (1.0 - min(1.0, inclinacion)), 4),
    }


def guardar_png(imagen_bgr, ruta, dpi=300):
    ruta = Path(ruta)
    rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(ruta, format="PNG", dpi=(dpi, dpi))


def agrandar(imagen, factor=4):
    return cv2.resize(
        imagen, None, fx=factor, fy=factor, interpolation=cv2.INTER_LANCZOS4
    )


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def dibujar_deteccion(frame, rostros, bbox_objetivo, nombre, similitud):
    salida = frame.copy()
    for rostro in rostros:
        x1, y1, x2, y2 = (int(round(v)) for v in rostro.bbox)
        es_objetivo = _iou(list(rostro.bbox), bbox_objetivo) >= 0.5
        color = (0, 190, 0) if es_objetivo else (170, 170, 170)
        cv2.rectangle(salida, (x1, y1), (x2, y2), color, 3 if es_objetivo else 2)
        if not es_objetivo:
            continue
        for px, py in np.asarray(rostro.landmarks, dtype=float).astype(int):
            cv2.circle(salida, (int(px), int(py)), 6, (0, 0, 255), -1)
            cv2.circle(salida, (int(px), int(py)), 6, (255, 255, 255), 1)
        texto = f"{nombre} {similitud:.3f}"
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        alto_img, ancho_img = salida.shape[:2]
        x_etiqueta = max(2, min(x1, ancho_img - tw - 16))
        y_texto = max(y1 - 12, th + 10)
        cv2.rectangle(
            salida,
            (x_etiqueta, y_texto - th - 10),
            (x_etiqueta + tw + 14, y_texto + 6),
            color,
            -1,
        )
        cv2.putText(
            salida,
            texto,
            (x_etiqueta + 7, y_texto - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return salida


# ── Pasada 1: recorrer el video con el motor ─────────────────────────────────
def recorrer(motor, lector, objetivo, max_frames=None):
    cap = cv2.VideoCapture(lector.ruta)
    eventos = {}  # track_id -> ultimo evento confirmado
    confirmaciones = []
    candidatos = {}
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        decisiones = motor.procesar_frame(frame)
        for d in decisiones:
            nombre = d.get("nombre")
            candidato = d.get("candidato")
            if nombre != objetivo and candidato != objetivo:
                continue
            tid = d["track_id"]
            estado = d["estado"]
            ancho = d["bbox"][2] - d["bbox"][0]

            if estado == "VERIFICANDO" and candidato == objetivo:
                registro = motor.votos_observados.get((tid, frame_idx))
                if registro is not None:
                    registro["similitud"] = d.get("similitud")

            if estado == "CONFIRMADO" and nombre == objetivo:
                votos = [
                    {"frame": fr, "conteo": v["conteo"], "similitud": v.get("similitud")}
                    for (t, fr), v in sorted(
                        motor.votos_observados.items(), key=lambda kv: kv[0][1]
                    )
                    if t == tid and fr <= frame_idx
                ][-3:]
                for voto in votos:
                    if voto["frame"] == frame_idx:
                        voto["similitud"] = d.get("similitud")
                evento = {
                    "evento": len(confirmaciones) + 1,
                    "track_id": tid,
                    "frames_votos": votos,
                    "frame_confirmacion": frame_idx,
                    "similitud_confirmacion": d.get("similitud"),
                }
                confirmaciones.append(evento)
                eventos[tid] = evento

            if (
                estado in ("CONFIRMADO", "ANCLADO")
                and nombre == objetivo
                and ancho >= UMBRAL_ANCHO_MINIMO
            ):
                candidatos[(frame_idx, tid)] = {
                    "frame": frame_idx,
                    "track_id": tid,
                    "estado": estado,
                    "similitud_decision": d.get("similitud"),
                    "revision": bool(d.get("revision")),
                    "ancho_track": ancho,
                    "bbox_track": list(d["bbox"]),
                    "evento": eventos[tid]["evento"] if tid in eventos else None,
                }

    cap.release()
    return frame_idx, confirmaciones, candidatos


# ── Pasada 2: evaluar candidatos y elegir el cuadro ──────────────────────────
def evaluar_candidatos(motor, lector, candidatos):
    resultados = []
    for _, cand in sorted(candidatos.items()):
        frame = lector.leer(cand["frame"] - 1)
        if frame is None:
            continue
        rostros = detectar_rostros(motor, frame)
        objetivo = None
        mejor_iou = 0.0
        for rostro in rostros:
            iou = _iou(list(rostro.bbox), cand["bbox_track"])
            if iou > mejor_iou:
                mejor_iou, objetivo = iou, rostro
        if objetivo is None or mejor_iou < 0.5:
            continue
        resultados.append(
            {
                **cand,
                "bbox_detector": [round(float(v), 2) for v in objetivo.bbox],
                "ancho_detector": round(float(objetivo.bbox[2] - objetivo.bbox[0]), 2),
                "cumple_60": bool(
                    float(objetivo.bbox[2] - objetivo.bbox[0]) >= UMBRAL_ANCHO_MINIMO
                ),
                "confianza_detector": round(float(objetivo.confidence), 4),
                "landmarks": np.asarray(objetivo.landmarks, dtype=float).tolist(),
                "frontalidad": frontalidad(objetivo),
                "iou_pista": round(mejor_iou, 4),
            }
        )
    return resultados


def elegir(resultados):
    """Exige 60 px reales del detector y prioriza rostro frontal valido.

    Entre los que cumplen el ancho, el score de frontalidad decide (con un leve
    bonus si el cuadro es CONFIRMADO, donde el motor sí evaluó el liveness).
    """
    if not resultados:
        return None
    return max(
        resultados,
        key=lambda r: (
            r["cumple_60"],
            r["frontalidad"]["frontal_valida"],
            r["frontalidad"]["score"]
            + (0.02 if r["estado"] == "CONFIRMADO" else 0.0),
            r["ancho_detector"],
        ),
    )


# ── Programa principal ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estudiante", default="carlos", help="Alias del motor")
    parser.add_argument("--video", default=VIDEO_POR_DEFECTO)
    parser.add_argument("--video-origen", default=VIDEO_ORIGEN)
    parser.add_argument("--offset-frames", type=int, default=OFFSET_ORIGEN)
    parser.add_argument("--salida", default=str(SALIDA_POR_DEFECTO))
    parser.add_argument(
        "--max-frames", type=int, default=None, help="Solo pruebas rapidas"
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="Cache del barrido (por defecto salida/_tmp_scan.json)",
    )
    parser.add_argument(
        "--reusar-scan",
        action="store_true",
        help="Reutiliza el barrido cacheado y solo reevalua/elege",
    )
    parser.add_argument(
        "--cuadro",
        type=int,
        default=None,
        help="Fuerza un cuadro candidato concreto (para elegir otro encuadre real)",
    )
    args = parser.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "nativo_112").mkdir(exist_ok=True)
    cache = Path(args.cache) if args.cache else salida / "_tmp_scan.json"

    motor = MotorConVotos(args.estudiante, registrar_csv=False)
    if args.estudiante not in motor.nombres_lista:
        raise SystemExit(
            f"'{args.estudiante}' no esta en los centroides: {motor.nombres_lista}"
        )

    lector = LectorVideo(args.video)
    print(
        f"[INFO] Video: {args.video} · {lector.total} cuadros · "
        f"{lector.fps:.3f} fps"
    )
    if args.reusar_scan and cache.exists():
        datos_cache = json.loads(cache.read_text(encoding="utf-8"))
        total_frames = datos_cache["cuadros_procesados"]
        confirmaciones = datos_cache["confirmaciones"]
        candidatos = {
            (int(c["frame"]), int(c["track_id"])): c
            for c in datos_cache["candidatos"]
        }
        print(f"[INFO] Barrido reutilizado desde {cache}")
    else:
        print("[INFO] Procesando con el motor real (esto tarda varios minutos)...")
        total_frames, confirmaciones, candidatos = recorrer(
            motor, lector, args.estudiante, args.max_frames
        )
        if not args.max_frames:
            cache.write_text(
                json.dumps(
                    {
                        "video": args.video,
                        "estudiante": args.estudiante,
                        "fps": lector.fps,
                        "cuadros_procesados": total_frames,
                        "confirmaciones": confirmaciones,
                        "candidatos": list(candidatos.values()),
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=_json_default,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"[INFO] Barrido guardado en {cache}")

    print(
        f"[INFO] Cuadros procesados: {total_frames} · "
        f"confirmaciones de {args.estudiante}: {len(confirmaciones)} · "
        f"cuadros candidatos (>= {UMBRAL_ANCHO_MINIMO} px): {len(candidatos)}"
    )
    if not candidatos:
        raise SystemExit(
            "No hay cuadros candidatos con el rostro de 60 px o mas y la "
            "identidad confirmada. No se genero nada."
        )

    resultados = evaluar_candidatos(motor, lector, candidatos)
    print(f"[INFO] Candidatos evaluados con landmarks: {len(resultados)}")
    for r in sorted(resultados, key=lambda x: x["frame"]):
        print(
            f"    cuadro {r['frame']:5d} pista {int(r['track_id']):<4} "
            f"{r['estado']:<9} {r['ancho_detector']:6.2f} px  "
            f"frontal={r['frontalidad']['score']:.3f} "
            f"{'valida' if r['frontalidad']['frontal_valida'] else 'no-valida'}"
        )
    if not resultados:
        raise SystemExit("Ningun candidato pudo reevaluarse con el detector.")

    mejor = elegir(resultados)
    if args.cuadro is not None:
        forzado = [r for r in resultados if int(r["frame"]) == args.cuadro]
        if not forzado:
            raise SystemExit(
                f"El cuadro {args.cuadro} no esta entre los candidatos reales: "
                + ", ".join(str(int(r["frame"])) for r in resultados)
            )
        mejor = forzado[0]
    frame_idx = int(mejor["frame"])
    track_id = int(mejor["track_id"])
    print(
        f"[INFO] Elegido: cuadro {frame_idx} "
        f"(s {(frame_idx - 1) / lector.fps:.2f} de la parte 2), "
        f"pista {track_id}, {mejor['estado']}, "
        f"{mejor['ancho_detector']} px, "
        f"frontalidad {mejor['frontalidad']}"
    )

    # ── Cuadro elegido: recalcular con las funciones reales del motor ────────
    frame = lector.leer(frame_idx - 1)
    if frame is None:
        raise SystemExit("No se pudo releer el cuadro elegido.")
    rostros = detectar_rostros(motor, frame)
    objetivo, mejor_iou = None, 0.0
    for rostro in rostros:
        iou = _iou(list(rostro.bbox), mejor["bbox_track"])
        if iou > mejor_iou:
            mejor_iou, objetivo = iou, rostro
    if objetivo is None or mejor_iou < 0.5:
        raise SystemExit("El detector no reproduce la cara del cuadro elegido.")

    bbox_det = [float(v) for v in objetivo.bbox]
    vector = embedding_facial(motor.recognizer, frame, objetivo.landmarks)
    vector = np.asarray(vector, dtype="float32").reshape(-1)
    k = len(motor.nombres_lista)
    distancias, indices = motor.indice_faiss.search(
        vector.reshape(1, -1).astype("float32"), k
    )
    similitudes = [
        {
            "nombre": motor.nombres_lista[int(i)],
            "similitud": round(float(d), 6),
        }
        for d, i in zip(distancias[0], indices[0])
    ]

    resultado_spoofer = motor.spoofer.predict(frame, bbox_det)
    decision_liveness = motor._evaluar_liveness(
        frame, bbox_det, objetivo.landmarks
    )

    # ── Figuras ─────────────────────────────────────────────────────────────
    guardar_png(frame, salida / "01_cuadro_original.png")
    anotado = dibujar_deteccion(
        frame, rostros, bbox_det, args.estudiante, similitudes[0]["similitud"]
    )
    guardar_png(anotado, salida / "02_deteccion.png")

    x1, y1, x2, y2 = (int(round(v)) for v in bbox_det)
    alto, ancho = frame.shape[:2]
    recorte = frame[max(0, y1):min(alto, y2), max(0, x1):min(ancho, x2)]
    guardar_png(recorte, salida / "03_recorte.png")

    alineado = face_alignment(frame, objetivo.landmarks, image_size=112)[0]
    alineado_clahe = face_alignment(
        aplicar_clahe(frame), objetivo.landmarks, image_size=112
    )[0]
    guardar_png(alineado, salida / "04_alineado.png")
    guardar_png(alineado_clahe, salida / "05_clahe.png")
    guardar_png(alineado, salida / "nativo_112" / "04_alineado_112.png")
    guardar_png(alineado_clahe, salida / "nativo_112" / "05_clahe_112.png")
    guardar_png(agrandar(alineado), salida / "04_alineado_4x.png")
    guardar_png(agrandar(alineado_clahe), salida / "05_clahe_4x.png")

    # ── JSON con los numeros reales ─────────────────────────────────────────
    evento = None
    if mejor["evento"] is not None and 0 < mejor["evento"] <= len(confirmaciones):
        evento = confirmaciones[mejor["evento"] - 1]
    votos = []
    if evento is not None:
        for voto in evento["frames_votos"]:
            votos.append(
                {
                    "cuadro": voto["frame"],
                    "segundo": round((voto["frame"] - 1) / lector.fps, 4),
                    "cuadro_video_completo_0based": args.offset_frames
                    + (voto["frame"] - 1),
                    "conteo": voto["conteo"],
                    "similitud": voto["similitud"],
                }
            )

    def configuracion():
        return {
            "umbral_similitud": motor.umbral_similitud,
            "umbral_revision": motor.umbral_revision,
            "umbral_liveness": motor.umbral_liveness,
            "confianza_minima_deteccion": motor.confianza_minima_deteccion,
            "tamano_minimo_rostro_px": motor.tamano_minimo_rostro,
            "tamano_minimo_liveness_px": motor.tamano_minimo_liveness,
            "votos_requeridos": motor.votos_requeridos,
            "ventana_votos": motor.ventana_votos,
            "revalidar_cada": motor.revalidar_cada,
            "margen_conflicto": motor.margen_conflicto,
            "frames_veto": motor.frames_veto,
        }

    datos = {
        "video": args.video,
        "video_origen": args.video_origen,
        "estudiante": args.estudiante,
        "fps": round(lector.fps, 6),
        "cuadro": frame_idx,
        "segundo": round((frame_idx - 1) / lector.fps, 4),
        "cuadro_video_completo_0based": args.offset_frames + (frame_idx - 1),
        "segundo_video_completo": round(
            (args.offset_frames + (frame_idx - 1)) / lector.fps, 4
        ),
        "track_id": track_id,
        "estado": mejor["estado"],
        "revision": mejor["revision"],
        "bbox_detector": [round(v, 2) for v in bbox_det],
        "ancho_rostro_px": round(bbox_det[2] - bbox_det[0], 2),
        "alto_rostro_px": round(bbox_det[3] - bbox_det[1], 2),
        "confianza_detector": round(float(objetivo.confidence), 4),
        "landmarks_5pt": [
            [round(float(x), 2), round(float(y), 2)]
            for x, y in np.asarray(objetivo.landmarks, dtype=float)
        ],
        "frontalidad": mejor["frontalidad"],
        "embedding": {
            "dim": int(vector.shape[0]),
            "norma": round(float(np.linalg.norm(vector)), 6),
            "primeros_6": [round(float(v), 6) for v in vector[:6]],
            "ultimos_2": [round(float(v), 6) for v in vector[-2:]],
        },
        "similitudes": similitudes,
        "top2": similitudes[1] if len(similitudes) > 1 else None,
        "margen_top1_top2": (
            round(similitudes[0]["similitud"] - similitudes[1]["similitud"], 6)
            if len(similitudes) > 1
            else None
        ),
        "umbral_similitud": motor.umbral_similitud,
        "umbral_revision": motor.umbral_revision,
        "decision": {
            "estado": mejor["estado"],
            "similitud_en_la_decision": (
                round(float(mejor["similitud_decision"]), 6)
                if mejor["similitud_decision"] is not None
                else None
            ),
            "similitud_recalculada_en_el_cuadro": similitudes[0]["similitud"],
            "nota": (
                "En un cuadro ANCLADO el motor reutiliza la identidad confirmada "
                "y no recalcula el embedding; la lista de similitudes se recalculó "
                "en ese mismo cuadro con la misma funcion del motor."
                if mejor["estado"] == "ANCLADO"
                else "En un cuadro CONFIRMADO el motor calcula el embedding y la "
                "similitud que aqui se repiten con la misma funcion."
            ),
        },
        "liveness": {
            "score": round(float(resultado_spoofer.confidence), 6),
            "is_real": bool(resultado_spoofer.is_real),
            "umbral": motor.umbral_liveness,
            "decision_motor": decision_liveness,
            "nota": (
                "El motor solo usa real/fraude/omitido; el score se guarda del "
                "mismo MiniFASNet en el mismo cuadro."
                if mejor["estado"] == "CONFIRMADO"
                else "El motor no evalua liveness en cuadros anclados; el score se "
                "calculo con el mismo MiniFASNet en este cuadro."
            ),
        },
        "votos": {
            "evento": evento["evento"] if evento else None,
            "cuadro_elegido_es_confirmacion": bool(
                evento and evento["frame_confirmacion"] == frame_idx
            ),
            "frames": votos,
        },
        "configuracion": configuracion(),
        "modelos": {
            "uniface": importlib.metadata.version("uniface"),
            "detector": type(motor.detector).__name__,
            "reconocedor": type(motor.recognizer).__name__,
            "antispoofing": type(motor.spoofer).__name__,
        },
        "n_rostros_detectados_en_cuadro": len(rostros),
    }

    ruta_json = salida / "datos_recorrido.json"
    ruta_json.write_text(
        json.dumps(datos, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )

    print("\n[OK] Archivos escritos en", salida)
    print(f"     Decisión: {mejor['estado']} · top1={similitudes[0]['nombre']} "
          f"{similitudes[0]['similitud']:.3f} · "
          f"margen={datos['margen_top1_top2']}")
    print(f"     Liveness: score={datos['liveness']['score']:.4f} "
          f"-> {decision_liveness}")
    if evento:
        print(
            "     Votos: "
            + ", ".join(
                f"cuadro {v['cuadro']} ({v['conteo']}/3)" for v in votos
            )
            + f" · confirmación en {evento['frame_confirmacion']}"
        )


if __name__ == "__main__":
    main()
