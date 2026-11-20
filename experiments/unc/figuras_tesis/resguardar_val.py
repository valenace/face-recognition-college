#!/usr/bin/env python
"""Respaldo, exclusion temporal y restauracion exacta del usuario `val`.

Modos:
    --respaldar   guarda en respaldo_val/ las filas exactas (usuario, embedding
                  con vector, estudiante e inscripciones) en JSON y SQL
    --excluir     borra `val` por ORM (cascada limpia) y verifica que el motor
                  quede con 9 centroides unc_*
    --restaurar   reinserta las filas con sus ids originales y compara el vector
                  y todos los campos contra el respaldo
    --estado      imprime el estado actual sin tocar nada

La carpeta respaldo_val/ esta ignorada por git.

Uso:
    venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --respaldar
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from core.db_config import CONEXION  # noqa: E402

RESPALDO = Path(__file__).resolve().parent / "respaldo_val"
USUARIO = "val"
CAMPOS_FECHA = {
    "last_login",
    "date_joined",
    "fecha",
    "created_at",
    "updated_at",
    "fecha_inscripcion",
    "action_time",
}
CONSULTAS = {
    "usuario": """
        SELECT id, password, last_login, is_superuser, username, first_name,
               last_name, email, is_staff, is_active, date_joined, role, avatar
        FROM users_user WHERE username = %s ORDER BY id
    """,
    "embedding": """
        SELECT e.id, e.user_id, e.embedding::text AS embedding, e.modelo,
               e.n_muestras, e.fuente, e.fecha, e.created_at, e.updated_at
        FROM attendance_faceembedding e
        JOIN users_user u ON u.id = e.user_id
        WHERE u.username = %s ORDER BY e.id
    """,
    "estudiante": """
        SELECT e.id, e.user_id, e.matricula, e.activo
        FROM academic_estudiante e
        JOIN users_user u ON u.id = e.user_id
        WHERE u.username = %s ORDER BY e.id
    """,
    "inscripciones": """
        SELECT i.id, i.estudiante_id, i.asignacion_clase_id, i.fecha_inscripcion
        FROM academic_inscripcion i
        JOIN academic_estudiante e ON e.id = i.estudiante_id
        JOIN users_user u ON u.id = e.user_id
        WHERE u.username = %s ORDER BY i.id
    """,
    "grupos": """
        SELECT g.id, g.user_id, g.group_id FROM users_user_groups g
        WHERE g.user_id = (SELECT id FROM users_user WHERE username = %s)
        ORDER BY g.id
    """,
    "permisos": """
        SELECT p.id, p.user_id, p.permission_id
        FROM users_user_user_permissions p
        WHERE p.user_id = (SELECT id FROM users_user WHERE username = %s)
        ORDER BY p.id
    """,
    "admin_log": """
        SELECT a.id, a.action_time, a.user_id, a.content_type_id, a.object_id,
               a.object_repr, a.action_flag, a.change_message
        FROM django_admin_log a
        WHERE a.user_id = (SELECT id FROM users_user WHERE username = %s)
        ORDER BY a.id
    """,
}


def _conectar():
    return psycopg2.connect(**CONEXION)


def _leer(conexion):
    datos = {}
    with conexion.cursor(cursor_factory=RealDictCursor) as cur:
        for nombre, consulta in CONSULTAS.items():
            cur.execute(consulta, (USUARIO,))
            datos[nombre] = [dict(fila) for fila in cur.fetchall()]
    return datos


def _normalizar(fila):
    normalizada = {}
    for clave, valor in fila.items():
        if isinstance(valor, (datetime, date)):
            normalizada[clave] = valor.isoformat()
        else:
            normalizada[clave] = valor
    return normalizada


def _normalizar_todo(datos):
    return {tabla: [_normalizar(f) for f in filas] for tabla, filas in datos.items()}


def _estado_texto(datos):
    lineas = []
    for tabla, filas in datos.items():
        lineas.append(f"{tabla}: {len(filas)} fila(s)")
        for fila in filas:
            if tabla == "embedding":
                vector = fila["embedding"]
                lineas.append(
                    f"  id={fila['id']} user_id={fila['user_id']} "
                    f"n_muestras={fila['n_muestras']} modelo={fila['modelo']} "
                    f"fuente={fila['fuente']} fecha={fila['fecha']}"
                )
                lineas.append(f"  embedding={vector}")
            else:
                lineas.append(f"  {dict(fila)}")
    return "\n".join(lineas)


# ── Respaldar ────────────────────────────────────────────────────────────────
def respaldar():
    RESPALDO.mkdir(parents=True, exist_ok=True)
    conexion = _conectar()
    try:
        datos = _leer(conexion)
        if not datos["usuario"]:
            raise SystemExit(f"No existe el usuario '{USUARIO}'.")
        if len(datos["embedding"]) != 1:
            raise SystemExit(
                f"Se esperaba 1 embedding de {USUARIO}, hay {len(datos['embedding'])}."
            )
        if len(datos["estudiante"]) != 1:
            raise SystemExit(
                f"Se esperaba 1 estudiante de {USUARIO}, hay {len(datos['estudiante'])}."
            )

        (RESPALDO / "val.json").write_text(
            json.dumps(_normalizar_todo(datos), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (RESPALDO / "estado_previo.txt").write_text(
            _estado_texto(_normalizar_todo(datos)) + "\n", encoding="utf-8"
        )

        sentencias = []
        with conexion.cursor() as cur:
            for fila in datos["usuario"]:
                columnas = ", ".join(fila.keys())
                valores = cur.mogrify(
                    "(" + ", ".join(["%s"] * len(fila)) + ")", tuple(fila.values())
                ).decode()
                sentencias.append(
                    f"INSERT INTO users_user ({columnas}) VALUES {valores};"
                )
            for fila in datos["embedding"]:
                columnas = ", ".join(fila.keys())
                valores = cur.mogrify(
                    "(%s, %s, %s::vector, %s, %s, %s, %s, %s, %s)",
                    (
                        fila["id"],
                        fila["user_id"],
                        fila["embedding"],
                        fila["modelo"],
                        fila["n_muestras"],
                        fila["fuente"],
                        fila["fecha"],
                        fila["created_at"],
                        fila["updated_at"],
                    ),
                ).decode()
                sentencias.append(
                    f"INSERT INTO attendance_faceembedding ({columnas}) "
                    f"VALUES {valores};"
                )
            for fila in datos["estudiante"]:
                columnas = ", ".join(fila.keys())
                valores = cur.mogrify(
                    "(" + ", ".join(["%s"] * len(fila)) + ")", tuple(fila.values())
                ).decode()
                sentencias.append(
                    f"INSERT INTO academic_estudiante ({columnas}) VALUES {valores};"
                )
            for fila in datos["inscripciones"]:
                columnas = ", ".join(fila.keys())
                valores = cur.mogrify(
                    "(%s, %s, %s, %s::date)", tuple(fila.values())
                ).decode()
                sentencias.append(
                    f"INSERT INTO academic_inscripcion ({columnas}) VALUES {valores};"
                )
            for tabla in ("users_user", "attendance_faceembedding",
                          "academic_estudiante", "academic_inscripcion"):
                sentencias.append(
                    f"SELECT setval(pg_get_serial_sequence('{tabla}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {tabla}), 1));"
                )

        (RESPALDO / "val.sql").write_text(
            "BEGIN;\n" + "\n".join(sentencias) + "\nCOMMIT;\n", encoding="utf-8"
        )
    finally:
        conexion.close()

    print(f"[OK] Respaldo en {RESPALDO}")
    print(f"     usuario id={datos['usuario'][0]['id']} · "
          f"estudiante id={datos['estudiante'][0]['id']} · "
          f"inscripciones={len(datos['inscripciones'])} · "
          f"embedding id={datos['embedding'][0]['id']}")


# ── Excluir ──────────────────────────────────────────────────────────────────
def excluir():
    from core.sesion_demo import configurar_django

    configurar_django()
    from django.contrib.auth import get_user_model

    from core.db_config import cargar_centroides

    if not (RESPALDO / "val.json").exists():
        raise SystemExit(
            f"No existe el respaldo en {RESPALDO}. Ejecuta --respaldar primero."
        )
    respaldo = json.loads((RESPALDO / "val.json").read_text(encoding="utf-8"))
    if not respaldo["usuario"] or not respaldo["embedding"]:
        raise SystemExit("El respaldo esta incompleto; no se excluye nada.")

    User = get_user_model()
    usuario = User.objects.filter(username=USUARIO).first()
    if usuario is None:
        print("[AVISO] El usuario ya estaba excluido.")
    else:
        if usuario.id != respaldo["usuario"][0]["id"]:
            raise SystemExit(
                f"El id de {USUARIO} no coincide con el respaldo "
                f"({usuario.id} != {respaldo['usuario'][0]['id']})."
            )
        borrados = usuario.delete()
        print(f"[OK] Usuario '{USUARIO}' borrado por ORM. Filas: "
              + ", ".join(f"{modelo}:{n}" for modelo, n in borrados[1].items()))

    centroides = cargar_centroides()
    esperados = {"alexa", "bob", "carlos", "dani", "fran",
                 "jesus", "jose", "kate", "kevin"}
    if set(centroides) != esperados:
        raise SystemExit(
            f"Verificacion fallida: centroides={sorted(centroides)}. "
            "Restaura con --restaurar antes de seguir."
        )
    estudiantes = User.objects.filter(role=User.Role.STUDENT).count()
    if estudiantes != 9:
        raise SystemExit(
            f"Verificacion fallida: {estudiantes} usuarios STUDENT (se esperaban 9). "
            "Restaura con --restaurar antes de seguir."
        )
    print(f"[OK] Motor con {len(centroides)} centroides: {sorted(centroides)}")
    print(f"[OK] Usuarios STUDENT en el Directorio: {estudiantes}")


# ── Restaurar ────────────────────────────────────────────────────────────────
def _insertar(cur, tabla, columnas, valores, cast=None):
    lista = ", ".join(columnas)
    marcadores = ", ".join(
        [f"%s::{cast[i]}" if cast and cast[i] else "%s" for i in range(len(columnas))]
    )
    cur.execute(
        f"INSERT INTO {tabla} ({lista}) VALUES ({marcadores})", valores
    )


def restaurar():
    ruta = RESPALDO / "val.json"
    if not ruta.exists():
        raise SystemExit(f"No existe el respaldo en {ruta}.")
    respaldo = json.loads(ruta.read_text(encoding="utf-8"))

    conexion = _conectar()
    try:
        with conexion.cursor() as cur:
            cur.execute("SELECT 1 FROM users_user WHERE username = %s", (USUARIO,))
            if cur.fetchone():
                raise SystemExit(
                    f"El usuario '{USUARIO}' ya existe; no se restaura para no duplicar."
                )
            for fila in respaldo["usuario"]:
                columnas = list(fila.keys())
                casts = [None] * len(columnas)
                for i, columna in enumerate(columnas):
                    if columna in ("last_login", "date_joined"):
                        casts[i] = "timestamptz"
                _insertar(cur, "users_user", columnas,
                          [fila[c] for c in columnas], casts)

            for fila in respaldo["embedding"]:
                columnas = list(fila.keys())
                casts = [None] * len(columnas)
                for i, columna in enumerate(columnas):
                    if columna == "embedding":
                        casts[i] = "vector"
                    elif columna in ("fecha", "created_at", "updated_at"):
                        casts[i] = "timestamptz"
                _insertar(cur, "attendance_faceembedding", columnas,
                          [fila[c] for c in columnas], casts)

            for fila in respaldo["estudiante"]:
                columnas = list(fila.keys())
                _insertar(cur, "academic_estudiante", columnas,
                          [fila[c] for c in columnas])

            for fila in respaldo["inscripciones"]:
                columnas = list(fila.keys())
                casts = ["date" if c == "fecha_inscripcion" else None
                         for c in columnas]
                _insertar(cur, "academic_inscripcion", columnas,
                          [fila[c] for c in columnas], casts)

            for tabla in ("users_user", "attendance_faceembedding",
                          "academic_estudiante", "academic_inscripcion"):
                cur.execute(
                    f"SELECT setval(pg_get_serial_sequence('{tabla}', 'id'), "
                    f"COALESCE((SELECT MAX(id) FROM {tabla}), 1))"
                )
        conexion.commit()
    finally:
        conexion.close()

    # Verificacion exacta contra el respaldo
    conexion = _conectar()
    try:
        actual = _leer(conexion)
    finally:
        conexion.close()

    actual_norm = _normalizar_todo(actual)
    fallos = []
    for tabla in ("usuario", "embedding", "estudiante", "inscripciones"):
        esperado = respaldo[tabla]
        obtenido = actual_norm[tabla]
        if tabla == "embedding":
            if [f["embedding"] for f in esperado] != [f["embedding"] for f in obtenido]:
                fallos.append("embedding (vector) distinto")
            if [f["id"] for f in esperado] != [f["id"] for f in obtenido]:
                fallos.append("embedding id distinto")
        if esperado != obtenido:
            fallos.append(f"{tabla} no coincide")

    from core.sesion_demo import configurar_django

    configurar_django()
    from core.db_config import cargar_centroides

    centroides = cargar_centroides()
    if len(centroides) != 10 or USUARIO not in centroides:
        fallos.append(f"el motor carga {len(centroides)} centroides y no incluye {USUARIO}")

    if fallos:
        print("[FALLO] La restauracion no coincide con el respaldo:")
        for fallo in fallos:
            print("  -", fallo)
        raise SystemExit(1)

    print(f"[OK] '{USUARIO}' restaurado con ids originales y vector identico.")
    print(f"     Centroides cargados: {len(centroides)} ({', '.join(sorted(centroides))})")
    print(f"     Filas: usuario={len(actual['usuario'])} "
          f"embedding={len(actual['embedding'])} "
          f"estudiante={len(actual['estudiante'])} "
          f"inscripciones={len(actual['inscripciones'])}")


# ── Estado ───────────────────────────────────────────────────────────────────
def estado():
    conexion = _conectar()
    try:
        datos = _normalizar_todo(_leer(conexion))
    finally:
        conexion.close()
    print(_estado_texto(datos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--respaldar", action="store_true")
    grupo.add_argument("--excluir", action="store_true")
    grupo.add_argument("--restaurar", action="store_true")
    grupo.add_argument("--estado", action="store_true")
    args = parser.parse_args()
    if args.respaldar:
        respaldar()
    elif args.excluir:
        excluir()
    elif args.restaurar:
        restaurar()
    else:
        estado()


if __name__ == "__main__":
    main()
