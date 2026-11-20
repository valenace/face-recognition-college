#!/usr/bin/env python
"""Tarea 1 — modelo de datos real (introspección de solo lectura).

Recorre los modelos Django de las apps propias (users, academic, attendance),
incluye el campo vectorial de pgvector y las tablas del sistema, y escribe
salida_complementos/modelo_datos.json. No escribe en la base.

Uso:
    venv/bin/python experiments/unc/figuras_tesis/modelo_datos.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.sesion_demo import configurar_django  # noqa: E402

configurar_django()

from django.apps import apps as django_apps  # noqa: E402
from django.db import models  # noqa: E402
from django.db.models.fields import NOT_PROVIDED  # noqa: E402

from core.db_config import CONEXION  # noqa: E402

SALIDA = Path(__file__).resolve().parent / "salida_complementos" / "modelo_datos.json"
APPS = ["users", "academic", "attendance"]


def _tipo_db(conexion):
    """Mapea (tabla, columna) -> tipo real en PostgreSQL."""
    tipos = {}
    with conexion.cursor() as cur:
        cur.execute(
            """
            SELECT table_name, column_name,
                   data_type, udt_name, character_maximum_length,
                   is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
            """
        )
        for tabla, columna, data_type, udt_name, max_len, nullable, default in cur.fetchall():
            tipos[(tabla, columna)] = {
                "data_type": data_type,
                "udt_name": udt_name,
                "max_length": max_len,
                "nullable": nullable == "YES",
                "default": default,
            }
    return tipos


def _default(valor):
    if valor is NOT_PROVIDED:
        return None
    if callable(valor):
        return f"<callable:{getattr(valor, '__name__', type(valor).__name__)}>"
    if hasattr(valor, "isoformat"):
        return valor.isoformat()
    return valor


def _choices(campo):
    if not getattr(campo, "choices", None):
        return None
    return [list(choice) for choice in campo.choices]


def _campo(campo, tipos):
    tabla = campo.model._meta.db_table
    columna = campo.column
    tipo_db = tipos.get((tabla, columna), {})
    datos = {
        "nombre": campo.name,
        "columna_db": columna,
        "tipo_django": campo.get_internal_type(),
        "tipo_db": tipo_db,
        "nulo": bool(campo.null),
        "unico": bool(campo.unique),
        "default": _default(campo.default),
        "choices": _choices(campo),
        "max_length": getattr(campo, "max_length", None),
        "primary_key": bool(campo.primary_key),
        "editable": bool(campo.editable),
        "es_relacion": bool(campo.is_relation),
    }
    if isinstance(campo, models.ManyToManyField):
        datos["relacion"] = {
            "tipo": "ManyToMany",
            "modelo_destino": campo.remote_field.model._meta.label,
            "tabla_intermedia": campo.remote_field.through._meta.db_table
            if campo.remote_field.through
            else None,
            "related_name": campo.remote_field.related_name,
            "on_delete": None,
        }
    elif isinstance(campo, models.ForeignKey):
        es_o2o = bool(campo.remote_field.one_to_one)
        datos["relacion"] = {
            "tipo": "OneToOne" if es_o2o else "ForeignKey",
            "modelo_destino": campo.remote_field.model._meta.label,
            "columna_db": campo.column,
            "related_name": campo.remote_field.related_name,
            "on_delete": getattr(campo.remote_field.on_delete, "__name__", str(campo.remote_field.on_delete)),
            "nulo": bool(campo.null),
        }
    else:
        datos["relacion"] = None
    return datos


def main():
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    conexion = psycopg2.connect(**CONEXION)
    tipos = _tipo_db(conexion)

    modelos = []
    tablas_django = set()
    for etiqueta in APPS:
        app = django_apps.get_app_config(etiqueta)
        for modelo in app.get_models():
            meta = modelo._meta
            tablas_django.add(meta.db_table)
            modelos.append(
                {
                    "app": etiqueta,
                    "modelo": modelo.__name__,
                    "etiqueta": meta.label,
                    "tabla": meta.db_table,
                    "verbose_name": str(meta.verbose_name),
                    "verbose_name_plural": str(meta.verbose_name_plural),
                    "abstracto": bool(meta.abstract),
                    "proxy": bool(meta.proxy),
                    "unique_together": [list(u) for u in meta.unique_together] if meta.unique_together else [],
                    "ordering": list(meta.ordering) if meta.ordering else [],
                    "campos": [_campo(c, tipos) for c in meta.get_fields() if hasattr(c, "column") or isinstance(c, models.ManyToManyField)],
                    "relaciones_inversas": [
                        {
                            "desde": r.related_model._meta.label,
                            "campo": r.field.name,
                            "related_name": r.get_accessor_name(),
                            "tipo": "OneToOne" if r.one_to_one else ("ManyToMany" if r.many_to_many else "ForeignKey"),
                        }
                        for r in meta.related_objects
                    ],
                }
            )

    with conexion.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT extname, extversion FROM pg_extension ORDER BY extname")
        extensiones = [dict(f) for f in cur.fetchall()]

        cur.execute(
            """
            SELECT indexname, indexdef FROM pg_indexes
            WHERE schemaname = 'public' AND tablename = 'attendance_faceembedding'
            ORDER BY indexname
            """
        )
        indices = [dict(f) for f in cur.fetchall()]

        cur.execute(
            """
            SELECT a.attname AS columna,
                   format_type(a.atttypid, a.atttypmod) AS tipo,
                   a.atttypmod AS typmod
            FROM pg_attribute a
            WHERE a.attrelid = 'attendance_faceembedding'::regclass
              AND a.attname = 'embedding'
            """
        )
        vector = dict(cur.fetchone()) if cur.rowcount else None

        cur.execute(
            """
            SELECT table_name, table_type
            FROM information_schema.tables
            WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        )
        tablas_bd = [dict(f) for f in cur.fetchall()]

    conexion.close()

    extras = [t for t in tablas_bd if t["table_name"] not in tablas_django]

    datos = {
        "generado_por": "experiments/unc/figuras_tesis/modelo_datos.py",
        "apps": APPS,
        "modelos": modelos,
        "pgvector": {
            "extensiones": extensiones,
            "columna": vector,
            "dimension": 512 if vector and vector.get("tipo") == "vector(512)" else None,
            "indices": indices,
            "nota": "VectorField(dimensions=512) de pgvector; el indice HNSW usa "
                    "vector_cosine_ops. La columna se guarda en claro (no hay cifrado).",
        },
        "tablas_fuera_de_los_modelos_propios": extras,
    }
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[OK] {SALIDA}")
    print(f"     Modelos: {len(modelos)} · tablas propias: {len(tablas_django)} · extras: {len(extras)}")
    if vector:
        print(f"     pgvector: {vector['tipo']} · indices: {len(indices)}")


if __name__ == "__main__":
    main()
