#!/usr/bin/env python
"""Procesa un video con el flujo en vivo y escribe la sesión en la base.

Es el mismo servicio que usa /en-vivo/ (``core.servicio_en_vivo``), sin navegador
ni ventana. Genera las tres capturas de evidencia de la sesión.

Uso:

    venv/bin/python experiments/unc/figuras_tesis/procesar_sesion_vivo.py \
        --sesion 107 --fuente data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "cv_college.settings")

import django

django.setup()

from apps.attendance.models import CapturaSesion, RegistroAsistencia, SesionClase
from core.servicio_en_vivo import servicio_en_vivo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", type=int, required=True)
    parser.add_argument(
        "--fuente",
        default="data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4",
    )
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()

    fuente = args.fuente
    if not str(fuente).isdigit():
        fuente = str(Path(fuente).resolve())
        if not Path(fuente).exists():
            raise SystemExit(f"No existe la fuente: {fuente}")

    sesion = SesionClase.objects.get(id=args.sesion)
    print(
        f"[INFO] Sesión {sesion.id} · "
        f"{sesion.asignacion_clase.asignatura.nombre}",
        flush=True,
    )

    ok, mensaje = servicio_en_vivo.iniciar(fuente, args.sesion)
    print(f"[INFO] iniciar: {ok} · {mensaje}", flush=True)
    if not ok:
        raise SystemExit(1)

    limite = time.time() + args.timeout
    ultimo_frames = -1
    while time.time() < limite:
        estado = servicio_en_vivo.estado()
        if estado["frames"] != ultimo_frames and estado["frames"] % 150 < 5:
            print(
                f"[INFO] frames={estado['frames']} fps={estado['fps']:.1f} "
                f"caras={estado['caras']} "
                f"confirmados={len(estado['confirmados'])}",
                flush=True,
            )
            ultimo_frames = estado["frames"]
        if not estado["activo"]:
            print(f"[INFO] fin: {estado}", flush=True)
            break
        time.sleep(3)
    else:
        servicio_en_vivo.detener()
        raise SystemExit("[ERROR] tiempo agotado")

    print("[INFO] capturas:", flush=True)
    for captura in sesion.capturas.order_by("motivo"):
        print(
            f"  {captura.motivo:<10} {captura.tomada_en:%H:%M:%S} "
            f"caras={captura.n_caras} conf={captura.n_confirmados} "
            f"ventana={captura.ventana} archivo={captura.imagen.name}",
            flush=True,
        )
    registros = RegistroAsistencia.objects.filter(sesion=sesion)
    print(
        "[INFO] registros:",
        dict(Counter(registros.values_list("tipo_evento", flat=True))),
        flush=True,
    )


if __name__ == "__main__":
    main()
