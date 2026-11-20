#!/usr/bin/env python
"""Crea la asignación de la prueba de concepto y una sesión nueva con los 9 unc_*.

- Asignatura: "Prueba de concepto – Aula 6" (codigo POC-AULA-6)
- Sección: POC-A6 · Salón: Aula 6
- Docente: "Docente de prueba" (usuario docente_prueba, sin contraseña usable)
- Inscribe SOLO a los 9 estudiantes unc_* (nada de val ni de otros usuarios)

Imprime el id de la sesión nueva. No toca las sesiones existentes.

Uso:
    venv/bin/python experiments/unc/figuras_tesis/crear_sesion_poc.py
"""

from __future__ import annotations

import sys
from datetime import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.sesion_demo import configurar_django  # noqa: E402

configurar_django()

from django.contrib.auth import get_user_model  # noqa: E402

from apps.academic.models import (  # noqa: E402
    AsignacionClase,
    Asignatura,
    Estudiante,
    Inscripcion,
    Salon,
    Seccion,
)
from apps.attendance.models import SesionClase  # noqa: E402

ALIAS = ["alexa", "bob", "carlos", "dani", "fran", "jesus", "jose", "kate", "kevin"]


def main():
    User = get_user_model()
    docente, _ = User.objects.get_or_create(
        username="docente_prueba",
        defaults={
            "first_name": "Docente",
            "last_name": "de prueba",
            "role": User.Role.PROFESSOR,
        },
    )
    if docente.role != User.Role.PROFESSOR:
        raise SystemExit("docente_prueba existe pero no tiene rol PROFESSOR.")
    if docente.has_usable_password():
        docente.set_unusable_password()
        docente.save(update_fields=["password"])

    asignatura, _ = Asignatura.objects.get_or_create(
        codigo="POC-AULA-6",
        defaults={"nombre": "Prueba de concepto – Aula 6"},
    )
    seccion, _ = Seccion.objects.get_or_create(codigo="POC-A6")
    salon, _ = Salon.objects.get_or_create(
        nombre="Aula 6", defaults={"capacidad": 30}
    )
    asignacion, _ = AsignacionClase.objects.get_or_create(
        profesor=docente,
        asignatura=asignatura,
        seccion=seccion,
        salon=salon,
        defaults={
            "dia_semana": AsignacionClase.DiaSemana.LUNES,
            "horario_inicio": time(8, 0),
            "horario_fin": time(10, 0),
        },
    )

    estudiantes = list(
        Estudiante.objects.filter(
            user__username__in=[f"unc_{alias}" for alias in ALIAS]
        ).select_related("user")
    )
    if len(estudiantes) != 9:
        raise SystemExit(
            "Se esperaban 9 estudiantes unc_* y se encontraron "
            f"{len(estudiantes)}: {[e.user.username for e in estudiantes]}"
        )
    for estudiante in estudiantes:
        Inscripcion.objects.get_or_create(
            estudiante=estudiante, asignacion_clase=asignacion
        )

    inscritos = asignacion.inscripciones_clase.count()
    if inscritos != 9:
        raise SystemExit(f"La asignación tiene {inscritos} inscritos (se esperaban 9).")

    sesion = SesionClase.objects.create(
        asignacion_clase=asignacion, estado=SesionClase.Estado.EN_CURSO
    )
    print(f"[OK] Sesión nueva: id={sesion.id}")
    print(f"     Asignatura: {asignatura.nombre} ({asignatura.codigo})")
    print(f"     Sección: {seccion.codigo} · Salón: {salon.nombre}")
    print(f"     Docente: {docente.get_full_name()} · Inscritos: {inscritos}")
    print(f"     Asignación: {asignacion.id} · Sesión: {sesion.id}")


if __name__ == "__main__":
    main()
