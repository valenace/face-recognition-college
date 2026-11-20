# Complementos para la tesis — modelo de datos y estructura del sistema

Entrega de las **Tareas 1, 2 y 4** (por instrucción explícita). Las Tareas 0
(estado de liveness/cifrado) y 3 (capturas del manual) **no forman parte de esta
entrega**; por eso la Tarea 4 no tiene imágenes nuevas que difuminar (ver §3).

Fecha: 2026-11-17. Todo en `experiments/unc/figuras_tesis/salida_complementos/`.
No se modificó el código del sistema, ni la configuración, ni la base de datos, y
no se hizo commit ni push.

## 1. Tarea 1 — Modelo de datos real (`modelo_datos.json`)

Generado por introspección de solo lectura con
`experiments/unc/figuras_tesis/modelo_datos.py` (registry de Django + catálogo de
PostgreSQL). **No se instalaron paquetes nuevos** y no existe `django-extensions`
en el proyecto, así que **no se entrega `.dot`/`.png`**: solo el JSON (como
permite la tarea).

Contenido:

- **10 modelos** de las apps propias (`users`, `academic`, `attendance`), cada uno
  con: app, clase, etiqueta, tabla, verbose names, `unique_together`, `ordering`,
  campos y relaciones inversas.
- Por cada campo: nombre, columna, tipo Django, tipo real en PostgreSQL
  (`data_type`/`udt_name`, longitud, nulabilidad y default de la base), `null`,
  `unique`, `default`, `choices`, `max_length`, `primary_key`, `editable` y si es
  relación.
- Por cada relación FK/OneToOne/M2M: modelo destino, `on_delete`, `related_name`,
  columna y tabla intermedia (M2M).
- **pgvector**: columna `attendance_faceembedding.embedding` de tipo
  **`vector(512)`** (extensión `vector` 0.6.0), con el índice HNSW
  `faceembedding_hnsw` (`vector_cosine_ops`) y los otros índices de la tabla.
- **Tablas del sistema** fuera de los modelos propios (9): `auth_group`,
  `auth_group_permissions`, `auth_permission`, `django_admin_log`,
  `django_content_type`, `django_migrations`, `django_session`,
  `users_user_groups`, `users_user_user_permissions`.

Inventario:

| Modelo | Tabla | Campos |
|---|---|---|
| `users.User` | `users_user` | 15 |
| `academic.Asignatura` | `academic_asignatura` | 4 |
| `academic.Salon` | `academic_salon` | 4 |
| `academic.Seccion` | `academic_seccion` | 2 |
| `academic.Estudiante` | `academic_estudiante` | 4 |
| `academic.AsignacionClase` | `academic_asignacionclase` | 8 |
| `academic.Inscripcion` | `academic_inscripcion` | 4 |
| `attendance.FaceEmbedding` | `attendance_faceembedding` | 9 |
| `attendance.SesionClase` | `attendance_sesionclase` | 5 |
| `attendance.RegistroAsistencia` | `attendance_registroasistencia` | 13 |

## 2. Tarea 2 — Estructura del sistema (`estructura.json`)

Estructura real tomada de `cv_college/urls.py`, `apps/*/urls.py`, las vistas, los
mixins de rol y las plantillas. Contiene:

- **Menú** (el de `templates/base.html`): Directorio, Sesiones y Control de
  Asistencia, con vista, URL, método, roles y plantilla.
- **Funciones por sección**: Nuevo Registro, Re-enrolar, Revocar, crear sesión,
  detalle, Aceptar/Rechazar, Marcar presente, Descartar, Ver captura, eliminar
  sesión(es), e iniciar/detener/estado/frame/stream de la captura en vivo.
- **Secciones fuera del menú** que siguen disponibles por URL: académicas
  (profesor, coordinador, director), gestión de profesores y perfil, login/logout,
  admin y la redirección de la raíz.
- **Endpoints de API** (12) con método, vista y roles.
- **Módulos del motor de visión** agrupados en captura, procesamiento,
  identificación, prueba de vida y registro, cada uno con su archivo y
  funciones/clases.
- **Roles**: se documentan los `allowed_roles` de cada vista; además, superusuario
  y `DEVELOPER` tienen acceso completo (`RoleRequiredMixin`/`role_required`), y
  las acciones de gestión de una sesión exigen ser el profesor dueño o un
  directivo (`_puede_gestionar`).

## 3. Tarea 4 — Privacidad

**No hay imágenes nuevas en esta entrega** porque la Tarea 3 (capturas del manual)
no se realizó. Por tanto no hay rostros que difuminar y la carpeta
`salida_complementos/originales/` queda creada y vacía (ignorada por git).

Se deja constancia del criterio para cualquier captura futura:

- **Carlos (`unc_carlos`)**: difuminado **medio**, un solo `GaussianBlur` con
  `sigma = 0.0246 × lado mayor del recorte` (p. ej. ≈ 11 para 448 px, ≈ 2.8 para
  112 px).
- **Cualquier otra persona**: difuminado **fuerte** con el de `difuminar.py`
  (`sigma = max(14, ancho/4)`, dos pasadas).
- Las versiones sin difuminar irían **solo** a
  `salida_complementos/originales/` (añadida a `.gitignore`).

## 4. Comandos exactos

```bash
# Tarea 1: genera modelo_datos.json (solo lectura)
venv/bin/python experiments/unc/figuras_tesis/modelo_datos.py
```

`estructura.json` se redactó a mano a partir del código (no hay generador
instalado y no se añadieron paquetes). Las fuentes están listadas en el campo
`fuentes` del propio JSON.

## 5. Archivos entregados

```
experiments/unc/figuras_tesis/
├── modelo_datos.py                      # introspección (Tarea 1)
└── salida_complementos/
    ├── modelo_datos.json                # 10 modelos + pgvector + tablas del sistema
    ├── estructura.json                  # menú, funciones, roles, API y motor
    ├── originales/                      # vacía: no hubo capturas (ignorada por git)
    └── README.md                        # este archivo
```

## 6. Notas y límites

- No se escribió en la base: la introspección solo consulta el catálogo de
  PostgreSQL y el registry de Django.
- No hay diagrama `.dot`/`.png`: `django-extensions`/`graph_models` no está
  instalado y no se instaló nada nuevo.
- La Tarea 4 queda documentada pero sin objetos que difuminar, tal como se
  explicó arriba.
