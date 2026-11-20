# Figuras de tesis v2 — prueba de concepto con 9 estudiantes

Material generado con **datos reales del sistema** para la versión de la tesis que
describe la prueba de concepto con **9 estudiantes inscritos**. No se modificó el
motor, la configuración ni los registros existentes. La única escritura en la base
fue: (a) la exclusión temporal y reversible de `val`, y (b) la creación de la
sesión **#106** con su asignación de prueba. Al final todo quedó restaurado
(ver §2) y las sesiones 103, 104 y 105 intactas.

Fecha de generación: 2026-11-11. Todo vive en `experiments/unc/figuras_tesis/salida_v2/`
(no se sobrescribió `salida/`).

## 1. Fuente de datos

- **Video:** `data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4`
  (1920×1080, 29.997 fps, 2123 cuadros, 70.791 s; segmento 36 s → fin del video
  principal etiquetado). El cuadro `N` (1-based) de la parte 2 equivale al
  `1080 + N − 1` (0-based) del video completo.
- **Estudiante de ejemplo:** `carlos` (`unc_carlos`, Carlos Mendoza).
- **Inscritos visibles:** los 9 `unc_*` (alexa, bob, carlos, dani, fran, jesus,
  jose, kate, kevin). `val` quedó **excluida durante la generación** y restaurada
  al final.

## 2. Exclusión temporal y restauración de `val`

**Respaldo** (`experiments/unc/figuras_tesis/respaldo_val/`, ignorada por git):

- `val.sql` — `INSERT` con los ids originales de `users_user`, `attendance_faceembedding`
  (vector como `embedding::text`, sin pérdida), `academic_estudiante` y
  `academic_inscripcion`, más `setval` de las secuencias.
- `val.json` — las mismas 4 filas para comparación exacta.
- `estado_previo.txt` — conteos y vector completo antes de tocar nada.

Script: `experiments/unc/figuras_tesis/resguardar_val.py`.

**Método elegido: borrado por ORM de Django y restauración con los ids originales.**

```bash
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --respaldar
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --excluir
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --restaurar
```

Por qué este método y no otros:

- `is_active=False` no sirve: la vista del Directorio lista
  `User.objects.filter(role=STUDENT)` sin filtrar por activo.
- Cambiar el rol no sirve: `cargar_centroides()` lee **todas** las filas de
  `attendance_faceembedding`, sin mirar el rol.
- Borrar solo el `FaceEmbedding` deja a `val` en el Directorio como
  «Sin biometría 1» (Total 10).
- Borrar por `psql` directo falla: las FK a `users_user` son `NO ACTION` a nivel
  SQL (Django hace la cascada en Python).

`--excluir` verifica antes de borrar que el respaldo exista y que los ids
coincidan; después del `delete()` comprueba que `cargar_centroides()` devuelva
exactamente los 9 `unc_*` y que haya 9 usuarios `STUDENT`. Si algo falla, se
detiene.

**Verificación de la restauración** (salida real del comando):

```
[OK] 'val' restaurado con ids originales y vector identico.
     Centroides cargados: 10 (alexa, bob, carlos, dani, fran, jesus, jose, kate, kevin, val)
     Filas: usuario=1 embedding=1 estudiante=1 inscripciones=1
```

El script compara fila por fila contra `val.json` (incluido `embedding::text`
completo) y además comprueba que el motor vuelva a cargar 10 centroides. Consulta
independiente posterior: usuario 40, estudiante 20 (`VAL-2026-001`), embedding 17
(15 muestras, arcface/VIDEO, fecha 2026-11-10 09:02:22), 1 inscripción, y 10
embeddings en total.

Efecto lateral (temporal, ya revertido): mientras `val` estuvo excluida, las
sesiones 103/104/105 mostraban 0 ausentes porque su inscripción a la asignación
demo desaparecía. Al restaurarla volvieron a mostrar su ausente.

## 3. Comandos exactos ejecutados

```bash
# Respaldo, exclusión y (al final) restauración de val
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --respaldar
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --excluir

# Recorrido del rostro con 9 centroides (barrido completo, ~5 min)
venv/bin/python experiments/unc/figuras_tesis/recorrido_rostro.py \
  --estudiante carlos --salida experiments/unc/figuras_tesis/salida_v2

# Sesión de la prueba de concepto (nombres presentables, solo los 9)
venv/bin/python experiments/unc/figuras_tesis/crear_sesion_poc.py
venv/bin/python manage.py ver_flujo \
  --video data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4 \
  --desde 0 --hasta 70.8 --sesion 106

# Servidor y capturas (device_scale_factor=2, capturas por elemento)
venv/bin/python manage.py runserver 127.0.0.1:8000 --noreload
venv/bin/python experiments/unc/figuras_tesis/capturas_web.py \
  --sesion 106 --dsf 2 --elementos --ocultar-eliminar --sin-vivo \
  --salida experiments/unc/figuras_tesis/salida_v2
# (la captura 12 se tomó en una pasada previa CON --sesion-vivo 106 --confirmados-min 1)

# Privacidad (sin val entre los consentidos)
venv/bin/python experiments/unc/figuras_tesis/difuminar.py \
  --salida experiments/unc/figuras_tesis/salida_v2 --excluir val

# Restauración final de val
venv/bin/python experiments/unc/figuras_tesis/resguardar_val.py --restaurar
```

## 4. Tarea 1 — recorrido con 9 centroides

El resultado es **idéntico** al de `salida/`: con 9 centroides el motor elige el
mismo cuadro y los mismos votos. Solo desaparece `val` de la lista de similitudes.

- Cuadros procesados: 2123 · 17 confirmaciones de carlos · 6 candidatos ≥ 60 px.
- **Cuadro 2089** (s 69.61 de la parte 2; cuadro 0-based 3168 del video completo,
  s 105.61) — el tercer voto de la confirmación.
- Votos: **2087** (1/3, 0.5489), **2088** (2/3, 0.5583), **2089** (3/3, 0.5897).
- Pista 179, `CONFIRMADO`, 60.40 × 71.22 px, confianza del detector 0.9865,
  frontalidad válida (ratio ojos/ancho 0.4379, inclinación 0.0302).
- Similitudes (FAISS, 9 centroides): carlos **0.5897**, kate 0.1620, bob 0.1389,
  dani 0.0735, alexa 0.0223, jesus −0.0188, fran −0.0198, kevin −0.0278,
  jose −0.0455. Margen top1−top2 = 0.427687.
- Liveness: score 0.9927, `is_real=true`, decisión `real` (umbral 0.90).
- `datos_recorrido.json` trae embedding (norma 1.0, 6 primeros + 2 últimos),
  landmarks, configuración completa y los modelos.

## 5. Sesión #106 — «Prueba de concepto – Aula 6»

Creada por `crear_sesion_poc.py` (sin tocar 104 ni 105):

- Asignatura `POC-AULA-6` — «Prueba de concepto – Aula 6» · Sección `POC-A6` ·
  Salón «Aula 6».
- Docente: usuario `docente_prueba`, «Docente de prueba» (rol PROFESSOR, contraseña
  inutilizable; no es una persona real).
- Inscritos: **solo los 9 `unc_*`**. Asistencia escrita con `ver_flujo` sobre la
  parte 2 completa.
- Resultado: **9 `ASISTENCIA_NORMAL` · 0 ausentes · 1 «por revisar» · 17 `INTRUSO`
  · 0 `SPOOFING`** (dato real: el motor no marcó spoofing en este video).
- Similitudes: jose 0.751, carlos 0.674, dani 0.626, bob 0.600, kevin 0.590,
  fran 0.571, kate 0.501, alexa 0.472, jesus 0.396 (este último cae en la banda
  0.30–0.40 y aparece en «Asistencias por revisar»).
- Los 17 intrusos son desconocidos reales del video; la nota de cada fila guarda
  la mejor coincidencia (0.05–0.21).

## 6. Tarea 4 — capturas (device_scale_factor = 2)

| Archivo | Contenido | Tamaño (px) |
|---|---|---|
| `10_directorio.png` | Directorio completo: **Total 9 · Con biometría 9 · Sin biometría 0** | 3840×2160 |
| `10r_directorio_tabla.png` | Por elemento: tarjetas de totales + tabla de estudiantes | 2344×1554 |
| `11_sesion_detalle.png` | Página completa de `/sesiones/106/` | 3840×4926 |
| `11r_tarjetas.png` | Fila Confirmados 9 · Ausentes 0 · Por revisar 1 · Intrusos 17 · Spoofing 0 · Otra sección 0 | 2600×228 |
| `11r_revision.png` | Tabla «Asistencias por revisar» (Jesús Herrera, 0.396) | 2600×438 |
| `11r_registros.png` | Tabla de registros: 9 confirmados con similitudes + primeros intrusos | 2600×1698 |
| `12_en_vivo.png` | En vivo con la sesión **#106** seleccionada | 3840×2160 |

- Antes de cada captura se ocultan por CSS el indicador de usuario (barra lateral y
  superior) y el botón «Eliminar sesión» (el formulario cuya acción contiene
  `/eliminar/`). El campo «Fuente» se vacía antes de la captura 12, así que no se
  ve ninguna ruta. Tampoco aparece la contraseña (el login no se captura).
- `12_en_vivo.png`: 302 cuadros, 8.8 fps, 5 caras, **Confirmados 1** (chip `carlos`),
  «Ver asistencia de la sesión» apuntando a #106. En el cuadro se ven cajas rojas
  («Desconocido») y una amarilla («posible carlos 0.35»); el contador confirma que
  carlos ya había alcanzado los 3 votos en ese run.

**Secuencia real de las capturas** (importante para leerlas):

1. `ver_flujo` llenó la sesión 106 (9 + 17).
2. La captura 12 se tomó con un run en vivo sobre la 106. Ese run **no añadió filas
   INTRUSO**, pero sí actualizó `ultima_vez_visto` y la similitud guardada de
   carlos y alexa (0.674→0.364 y 0.472→0.388), dejando «Por revisar» en 3.
3. Para que la sesión refleje el resultado del **video completo**, se volvió a
   ejecutar `ver_flujo` sobre la 106 (borra y reescribe sus filas): 9 + 17 y
   «Por revisar» 1.
4. Las capturas 10/10r/11/11r se tomaron **después** de esa reejecución, así que
   coinciden con el estado final de la sesión. La 12 es del run en vivo del paso 2
   (sus filas ya no están, pero la captura es real y el README lo dice).

## 7. Tarea 5 — privacidad

- Regla: visible solo si la mejor similitud es **≥ 0.40** y el alias está en el
  conjunto consentido. Con `--excluir val` el conjunto queda en los **9 `unc_*`**.
- Detección: RetinaFace a confianza ≥ 0.50 sobre la imagen completa + ventana
  deslizante 400×300 ampliada 3× (paso 150). Difuminado gaussiano σ = máx(14, ancho/4),
  dos pasadas, 12 % de margen.
- Resultado: **20 de 24** rostros difuminados en `01`/`02` (quedan visibles dani
  0.602, jose 0.749 y carlos 0.590) y **13 de 13** en `12_en_vivo.png` (las caras de
  la página miden 10–30 px y no son verificables). Cero rostros en las capturas del
  panel. Detalle en `difuminado.json`.
- Versiones sin difuminar en `salida_v2/originales/` (ignorada por git).

## 8. Archivos entregados

```
experiments/unc/figuras_tesis/salida_v2/
├── 01_cuadro_original.png      # cuadro completo 1920×1080 (con difuminado)
├── 02_deteccion.png            # cajas del motor; carlos con nombre, similitud y landmarks
├── 03_recorte.png              # recorte del detector (60×71 px)
├── 04_alineado.png             # 112×112 alineado, antes de CLAHE
├── 05_clahe.png                # 112×112 alineado tras CLAHE (entrada real de ArcFace)
├── 04_alineado_4x.png          # 448×448 para impresión
├── 05_clahe_4x.png             # 448×448 para impresión
├── nativo_112/                 # copias nativas 112×112
├── datos_recorrido.json        # números reales (9 centroides)
├── 10_directorio.png           # 3840×2160 (página completa)
├── 10r_directorio_tabla.png    # por elemento
├── 11_sesion_detalle.png       # 3840×4926 (página completa)
├── 11r_tarjetas.png            # por elemento
├── 11r_revision.png            # por elemento
├── 11r_registros.png           # por elemento
├── 12_en_vivo.png              # 3840×2160
├── difuminado.json             # informe de privacidad
├── _tmp_scan.json              # caché del barrido (permite regenerar sin inferencia)
├── originales/                 # sin difuminar (ignorada por git)
└── README.md                   # este archivo
```

## 9. Diferencias respecto a `salida/`

- **9 centroides** (se excluyó `val`): las listas de similitudes tienen 9 filas y el
  Directorio muestra 9. El cuadro, los votos, las similitudes de los 9 y el liveness
  son **idénticos** a la v1.
- **Sesión #106** con nombres presentables («Prueba de concepto – Aula 6», «Docente
  de prueba») y **0 ausentes**, frente a la #105 de demo («Demo de flujo», val como
  ausente).
- **Capturas a device_scale_factor 2** (3840 px de ancho) y **capturas por elemento**
  (`10r`, `11r_*`), que en `salida/` no existían.
- La v2 no incluye `11b_sesion_intrusos.png` (no se pidió; los intrusos ya se ven en
  `11_sesion_detalle.png` y `11r_registros.png`).
- `12_en_vivo.png` ahora tiene la sesión #106 seleccionada y **Confirmados 1**; en
  `salida/` iba sin sesión (Confirmados 0).
- El conjunto de rostros visibles es el mismo (dani, jose, carlos); el difuminado se
  aplicó con la lista sin `val`.

## 10. Limitaciones y cosas que no se pudieron con datos reales

- **Sin caja verde en el cuadro de la 12.** En el instante de la captura (cuadro 302)
  carlos aparece como «posible» (amarillo, 0.35) y el resto como desconocido; el
  contador «Confirmados 1» sí refleja que alcanzó los 3 votos antes. No se forzó un
  cuadro distinto ni se simuló una caja verde.
- **0 spoofing** en la sesión: el motor no marcó ningún evento en este video; la
  tarjeta se muestra en 0 porque es el dato real.
- **17 intrusos**: son las detecciones de desconocidos reales del video (incluidos
  falsos positivos de la regla de intrusos documentada); no se limpiaron.
- **`jesus` en 0.396**: cae en la banda de revisión y aparece en «Asistencias por
  revisar»; es su similitud real con el video completo, no un error de la figura.
- **El Directorio de la aplicación hoy vuelve a mostrar 10** porque `val` fue
  restaurada; las capturas muestran 9 porque se tomaron durante la exclusión, que es
  justo el estado que describe la tesis.
- **Sin commits:** por el acuerdo del proyecto no se hizo `commit` ni `push`; los
  archivos quedan listos para versionar y `originales/` + `respaldo_val/` están en
  `.gitignore`.
