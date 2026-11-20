"""
Genera el video de demostración del motor con su panel lateral, con el diseño
de la vista "Control de Asistencia" del web (cabecera, badge, métricas y roster).

- Procesa el video del salón (por defecto la parte 2, 36 s–final).
- Panel derecho con los 9 estudiantes registrados de la sección.
- Al confirmar a cada uno: marca de verificación y similitud.
- Termina cuando todos están confirmados (o cuando acaba el video).

No escribe en la base: es una corrida de visualización.

Uso:
    venv/bin/python experiments/unc/grabar_demo_motor.py
    venv/bin/python experiments/unc/grabar_demo_motor.py --video <ruta> --desde 36
    venv/bin/python experiments/unc/grabar_demo_motor.py --salida <ruta>
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ))
sys.path.append(str(Path(__file__).resolve().parent))

from demo_util import (  # noqa: E402
    caja, check, crear_writer, formato_tiempo, franja, pill, rellenar,
    sin_acentos, texto,
)

from core.db_config import PREFIJO_ALIAS, conectar  # noqa: E402

VIDEO = RAIZ / "data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4"
SALIDA = RAIZ / "experiments/unc/demo_videos/demo_motor_parte2.mp4"

ANCHO, ALTO = 1280, 720
CABECERA = 56
ANCHO_VIDEO, ALTO_VIDEO = 960, 540
PANEL_X = ANCHO_VIDEO
ALTO_PANEL = ALTO - CABECERA

COLOR_FONDO = (28, 28, 30)
COLOR_PANEL = (36, 36, 40)
COLOR_LINEA = (70, 70, 76)
COLOR_TEXTO = (235, 235, 235)
COLOR_SUAVE = (150, 150, 156)
COLOR_OK = (80, 220, 120)
COLOR_REVISION = (11, 158, 245)  # ambar brand (BGR)
COLOR_DESCONOCIDO = (0, 0, 255)
COLOR_BLUE = (233, 165, 14)  # #0ea5e9 en BGR
COLOR_RED = (70, 70, 235)


def roster():
    """Estudiantes con vector facial, ordenados por nombre."""
    with conectar() as conexion:
        with conexion.cursor() as cur:
            cur.execute(
                """
                SELECT u.username, u.first_name, u.last_name
                FROM attendance_faceembedding e
                JOIN users_user u ON u.id = e.user_id
                WHERE u.role = 'STUDENT' AND u.username <> 'val'
                ORDER BY u.first_name, u.last_name
                """
            )
            filas = cur.fetchall()

    personas = []
    for username, nombre, apellido in filas:
        alias = username[len(PREFIJO_ALIAS):] if username.startswith(PREFIJO_ALIAS) else username
        personas.append({
            "alias": alias,
            "nombre": sin_acentos(f"{nombre} {apellido}".strip()),
            "confirmado": False,
            "sim": None,
        })
    return personas


def dibujar_decisiones(frame, decisiones, escala_x, escala_y):
    for d in decisiones:
        x1 = int(d["bbox"][0] * escala_x)
        y1 = int(d["bbox"][1] * escala_y)
        x2 = int(d["bbox"][2] * escala_x)
        y2 = int(d["bbox"][3] * escala_y)
        if d["estado"] == "DESCONOCIDO":
            color = COLOR_DESCONOCIDO
            caja(frame, x1, y1, x2 - x1, y2 - y1, color, 2)
            continue
        color = COLOR_REVISION if d.get("revision") else (0, 220, 60)
        if d["estado"] in ("FRAUDE", "ERROR"):
            color = COLOR_DESCONOCIDO
        caja(frame, x1, y1, x2 - x1, y2 - y1, color, 2)
        etiqueta = d["nombre"]
        if d.get("revision"):
            etiqueta = "posible " + etiqueta
        if d.get("similitud") is not None:
            etiqueta += f" {d['similitud']:.2f}"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        franja(frame, x1, max(0, y1 - th - 8), tw + 8, th + 10, color, 0.95)
        texto(frame, etiqueta, (x1 + 4, max(th, y1 - 3)), 0.55, (15, 15, 15), 2)


def dibujar_panel(panel, personas):
    rellenar(panel, 0, 0, panel.shape[1], panel.shape[0], COLOR_PANEL)

    texto(panel, "ESTUDIANTES", (18, 28), 0.65, COLOR_TEXTO, 2)
    texto(panel, f"{len(personas)} registrados", (18, 52), 0.45, COLOR_SUAVE, 1)

    y = 104
    alto_fila = 42
    for persona in personas:
        if persona["confirmado"]:
            franja(panel, 10, y - 26, panel.shape[1] - 20, alto_fila - 6, (30, 70, 45), 0.85)
            color = COLOR_OK
        else:
            color = COLOR_SUAVE

        caja(panel, 18, y - 18, 16, 16, color, 1)
        if persona["confirmado"]:
            check(panel, 17, y - 20, 18, COLOR_OK, 2)

        cadena = persona["nombre"][:22]
        if persona["sim"] is not None:
            cadena += f"   {persona['sim']:.2f}"
        texto(panel, cadena, (46, y), 0.55, color, 1)

        y += alto_fila

    # Resumen inferior
    y_resumen = y + 18
    caja(panel, 16, y_resumen - 14, panel.shape[1] - 32, 1, COLOR_LINEA, 1)
    return y_resumen + 18


def main():
    video = VIDEO
    salida_ruta = SALIDA
    desde = 0.0
    hasta = None
    sesion = "Demo parte 2 - 36 s al final"
    for arg in sys.argv[1:]:
        if arg.startswith("--video="):
            video = Path(arg.split("=", 1)[1])
        elif arg.startswith("--salida="):
            salida_ruta = Path(arg.split("=", 1)[1])
        elif arg.startswith("--desde="):
            desde = float(arg.split("=", 1)[1])
        elif arg.startswith("--hasta="):
            hasta = float(arg.split("=", 1)[1])
        elif arg.startswith("--sesion="):
            sesion = arg.split("=", 1)[1]

    if not video.exists():
        print(f"No existe el video: {video}")
        return

    personas = roster()
    print(f"Registrados en el panel: {len(personas)}")
    for p in personas:
        print(f"  {p['nombre']}")

    from scripts.asistencia_unificada_optimizada import MotorAsistencia

    motor = MotorAsistencia(csv_path="/tmp/opencode/demo_motor_asistencia.csv")
    motor.tamano_minimo_rostro = 20

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"No se pudo abrir {video}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if desde:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(desde * fps))
    duracion_total = (total_frames / fps - desde) if total_frames else 0.0
    if hasta:
        duracion_total = min(duracion_total, hasta - desde)
    limite = int((hasta - desde) * fps) if hasta else None

    salida = crear_writer(salida_ruta, fps, ANCHO, ALTO)
    ancho_original = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    alto_original = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    escala_x = ANCHO_VIDEO / ancho_original
    escala_y = ALTO_VIDEO / alto_original
    frames_escritos = 0
    confirmados = 0
    inicio = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if limite is not None and frames_escritos >= limite:
                break
            segundo = desde + frames_escritos / fps
            decisiones = motor.procesar_frame(frame)

            for d in decisiones:
                if d["estado"] not in ("CONFIRMADO", "ANCLADO"):
                    continue
                for persona in personas:
                    if persona["alias"] == d["nombre"]:
                        persona["confirmado"] = True
                        if d["similitud"] is not None:
                            persona["sim"] = max(persona["sim"] or 0.0, d["similitud"])
                        break
            confirmados = sum(1 for p in personas if p["confirmado"])
            fps_proc = (frames_escritos + 1) / max(1e-6, time.time() - inicio)

            # Lienzo: cabecera + video + métricas + panel
            lienzo = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
            lienzo[:] = COLOR_FONDO
            rellenar(lienzo, 0, 0, ANCHO, CABECERA, (20, 20, 22))
            texto(lienzo, "Control de Asistencia", (20, 31), 0.62, COLOR_TEXTO, 2)
            texto(lienzo, "En Vivo", (252, 31), 0.62, COLOR_RED, 2)
            texto(lienzo, f"Sesion: {sesion}", (20, 50), 0.34, COLOR_SUAVE, 1)
            pill(lienzo, ANCHO - 230, 12, 210, 32, COLOR_BLUE)
            texto(lienzo, "Capturando", (ANCHO - 205, 34), 0.50, (255, 255, 255), 1)

            vista = cv2.resize(frame, (ANCHO_VIDEO, ALTO_VIDEO), interpolation=cv2.INTER_AREA)
            dibujar_decisiones(vista, decisiones, escala_x, escala_y)
            lienzo[CABECERA:CABECERA + ALTO_VIDEO, 0:ANCHO_VIDEO] = vista

            # Tarjetas de métricas debajo del video
            metricas = [
                ("FRAMES", str(frames_escritos + 1)),
                ("FPS", f"{fps_proc:.1f}"),
                ("CARAS", str(len(decisiones))),
                ("CONFIRMADOS", f"{confirmados} / {len(personas)}"),
            ]
            ancho_tarjeta = 225
            hueco = 12
            y_tarjeta = CABECERA + ALTO_VIDEO + 12
            alto_tarjeta = ALTO - y_tarjeta - 12
            for indice, (etiqueta, valor) in enumerate(metricas):
                x = hueco + indice * (ancho_tarjeta + hueco)
                rellenar(lienzo, x, y_tarjeta, ancho_tarjeta, alto_tarjeta, COLOR_PANEL)
                caja(lienzo, x, y_tarjeta, ancho_tarjeta, alto_tarjeta, COLOR_LINEA, 1)
                texto(lienzo, etiqueta, (x + 14, y_tarjeta + 26), 0.40, COLOR_SUAVE, 1)
                texto(lienzo, valor, (x + 14, y_tarjeta + 72), 0.90, COLOR_TEXTO, 2)

            panel = lienzo[CABECERA:, PANEL_X:]
            y_resumen = dibujar_panel(panel, personas)
            texto(panel, f"Confirmados  {confirmados} / {len(personas)}",
                  (18, y_resumen), 0.55, COLOR_TEXTO, 1)
            barra_y = y_resumen + 16
            ancho_barra = panel.shape[1] - 36
            rellenar(panel, 18, barra_y, ancho_barra, 8, (55, 55, 60))
            if personas:
                avance = int(ancho_barra * confirmados / len(personas))
                rellenar(panel, 18, barra_y, avance, 8, COLOR_OK)
            texto(panel, f"{formato_tiempo(segundo - desde)} / {formato_tiempo(duracion_total)}",
                  (18, barra_y + 30), 0.40, COLOR_SUAVE, 1)

            salida.write(lienzo)
            frames_escritos += 1

    finally:
        cap.release()
        salida.release()

    print(f"\nVideo: {salida_ruta}")
    print(f"Frames: {frames_escritos} | duración: {frames_escritos / fps:.1f} s")
    print(f"Confirmados: {confirmados}/{len(personas)}")
    faltan = [p["nombre"] for p in personas if not p["confirmado"]]
    print(f"Sin confirmar: {faltan or 'ninguno'}")


if __name__ == "__main__":
    main()
