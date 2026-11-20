#!/usr/bin/env python
"""Tira de giro de cabeza de TODO el video de inscripción (ilustración).

Estima el yaw de los 144 cuadros con el mismo estimador de uniface que usó el
dry-run y elige 7 cuadros reales cercanos a -45, -30, -15, 0, +15, +30 y +45
grados (o los extremos reales si el video no llega). No modifica el flujo de
selección de muestras de la inscripción: es solo una ilustración del video.

Genera:
    05_giro_video_completo.png   7 recortes 224x224 alineados, sin texto
    05_giro_video_completo.json  posición, cuadro, segundo, yaw y estado
    originales/05_giro_video_completo.png (sin difuminar, ignorada por git)

Uso:
    venv/bin/python experiments/unc/figuras_tesis/giro_video_completo.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.utils_facial import alinear_rostro  # noqa: E402
from uniface import create_detector, create_head_pose_estimator  # noqa: E402

from inscripcion_dryrun import (  # noqa: E402
    blur_medio,
    composicion_tira,
    guardar_png,
    yaw_estimado,
)

VIDEO = "data/unc/stds/carlos/VID_20260907_103851.mp4"
SALIDA = Path(__file__).resolve().parent / "salida_inscripcion"
OBJETIVOS = [-45, -30, -15, 0, 15, 30, 45]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=VIDEO)
    parser.add_argument("--salida", default=str(SALIDA))
    parser.add_argument(
        "--inscripcion",
        default=None,
        help="JSON de la inscripción para marcar el estado (por defecto inscripcion_v2.json)",
    )
    args = parser.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    ruta_inscripcion = (
        Path(args.inscripcion)
        if args.inscripcion
        else salida / "inscripcion_v2.json"
    )
    estados = {}
    if ruta_inscripcion.exists():
        datos = json.loads(ruta_inscripcion.read_text(encoding="utf-8"))
        estados = {fila["cuadro"]: fila for fila in datos["cuadros"]}
    else:
        print(f"[AVISO] No existe {ruta_inscripcion}; todo quedara 'no analizado'.")

    detector = create_detector("retinaface")
    pose = create_head_pose_estimator()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    numero = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        numero += 1
        rostros = detector.detect(frame)
        if len(rostros) != 1:
            continue
        rostro = rostros[0]
        orientacion = yaw_estimado(frame, rostro.bbox, pose)
        if orientacion is None:
            continue
        alineado = alinear_rostro(frame, rostro.landmarks)
        if alineado is None:
            continue
        frames.append(
            {
                "cuadro": numero,
                "segundo": round((numero - 1) / fps, 4),
                "yaw": orientacion["yaw"],
                "alineado": alineado,
            }
        )
    cap.release()

    if not frames:
        raise SystemExit("No se pudo estimar el yaw en ningun cuadro.")

    # Elegir el cuadro no usado mas cercano a cada objetivo (extremos reales si
    # el video no llega a +-45).
    usados = set()
    seleccion = []
    for objetivo in OBJETIVOS:
        disponibles = [f for f in frames if f["cuadro"] not in usados]
        if not disponibles:
            break
        elegido = min(disponibles, key=lambda f: abs(f["yaw"] - objetivo))
        usados.add(elegido["cuadro"])
        seleccion.append((objetivo, elegido))
    seleccion.sort(key=lambda par: par[1]["yaw"])

    meta = []
    for posicion, (objetivo, elegido) in enumerate(seleccion, start=1):
        fila = estados.get(elegido["cuadro"])
        if fila is None:
            estado = "no analizado"
            motivo = None
        else:
            estado = fila["decision"]
            motivo = fila.get("motivo")
        meta.append(
            {
                "posicion": posicion,
                "objetivo_yaw": objetivo,
                "cuadro": elegido["cuadro"],
                "segundo": elegido["segundo"],
                "yaw": elegido["yaw"],
                "estado_inscripcion": estado,
                "motivo": motivo,
            }
        )

    tira = composicion_tira([blur_medio(p[1]["alineado"]) for p in seleccion])
    guardar_png(tira, salida / "05_giro_video_completo.png")
    guardar_png(
        composicion_tira([p[1]["alineado"] for p in seleccion]),
        salida / "originales" / "05_giro_video_completo.png",
    )
    (salida / "05_giro_video_completo.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[OK] Cuadros con un rostro y yaw valido: {len(frames)}")
    print(
        "[OK] Yaw del video: "
        f"{min(f['yaw'] for f in frames):.1f} a {max(f['yaw'] for f in frames):.1f}"
    )
    for fila in meta:
        print(
            f"  objetivo {fila['objetivo_yaw']:+d} -> cuadro {fila['cuadro']} "
            f"yaw {fila['yaw']:+.1f} ({fila['estado_inscripcion']})"
        )


if __name__ == "__main__":
    main()
