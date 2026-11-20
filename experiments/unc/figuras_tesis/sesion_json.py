#!/usr/bin/env python
"""Exporta los números de una sesión para la documentación de la tesis.

Uso:

    venv/bin/python experiments/unc/figuras_tesis/sesion_json.py --sesion 107
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "cv_college.settings")

import django

django.setup()

from django.utils import timezone

from apps.attendance.models import RegistroAsistencia, SesionClase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", type=int, required=True)
    parser.add_argument(
        "--salida",
        default=str(
            Path(__file__).resolve().parent / "salida_pantallas" / "sesion.json"
        ),
    )
    args = parser.parse_args()

    sesion = SesionClase.objects.select_related(
        "asignacion_clase__asignatura",
        "asignacion_clase__seccion",
        "asignacion_clase__salon",
    ).get(id=args.sesion)
    registros = list(
        sesion.asistencias.select_related("estudiante__user").order_by("id")
    )
    normales = {
        r.estudiante_id: r
        for r in registros
        if r.tipo_evento == RegistroAsistencia.TipoEvento.ASISTENCIA_NORMAL
        and r.estudiante_id
    }
    presentes = list(normales.values())
    inscritos = list(
        sesion.asignacion_clase.inscripciones_clase.select_related("estudiante")
    )
    ausentes = [
        inscripcion.estudiante
        for inscripcion in inscritos
        if inscripcion.estudiante_id not in normales
    ]
    revision = [r for r in presentes if r.en_revision]

    capturas = {c.motivo: c for c in sesion.capturas.all()}
    capturas_json = []
    for motivo in ("PLENA", "ALEATORIA", "CIERRE"):
        captura = capturas.get(motivo)
        if captura is None:
            continue
        capturas_json.append({
            "motivo": motivo,
            "hora": timezone.localtime(captura.tomada_en).strftime("%H:%M"),
            "tomada_en": timezone.localtime(captura.tomada_en).isoformat(),
            "n_caras": captura.n_caras,
            "n_confirmados": captura.n_confirmados,
            "ventana": captura.ventana,
            "semilla": captura.semilla,
            "imagen": captura.imagen.name,
        })

    datos = {
        "sesion_id": sesion.id,
        "fecha": sesion.fecha.isoformat(),
        "estado": sesion.estado,
        "asignatura": sesion.asignacion_clase.asignatura.nombre,
        "codigo_asignatura": sesion.asignacion_clase.asignatura.codigo,
        "seccion": sesion.asignacion_clase.seccion.codigo,
        "aula": sesion.asignacion_clase.salon.nombre,
        "docente": sesion.asignacion_clase.profesor.get_full_name(),
        "video": "data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4",
        "total_inscritos": len(inscritos),
        "confirmados": len(presentes),
        "ausentes": len(ausentes),
        "por_revisar": len(revision),
        "no_reconocidos": sum(
            1
            for r in registros
            if r.tipo_evento == RegistroAsistencia.TipoEvento.INTRUSO
        ),
        "suplantaciones": sum(
            1
            for r in registros
            if r.tipo_evento == RegistroAsistencia.TipoEvento.SPOOFING
        ),
        "recortes": sum(1 for r in registros if r.captura_fraude),
        "capturas": capturas_json,
        "simulado": False,
        "origen": "Ejecución real del flujo en vivo sobre el video parte 2",
    }

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[OK] {salida}")
    print(json.dumps(datos, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
