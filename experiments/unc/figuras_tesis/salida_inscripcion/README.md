# Recorrido de la inscripción biométrica — carlos

Material generado con **datos reales** para la figura «Recorrido de la inscripción
biométrica». **No se escribió nada en la base de datos**: el dry-run solo lee. No se
tocó el código del sistema ni la configuración, y no se hizo commit ni push.

Fecha: 2026-11-16. Carpeta: `experiments/unc/figuras_tesis/salida_inscripcion/`.

## 1. Cómo está implementada la inscripción (rutas y valores reales)

Hay dos pipelines; el de producto (web) y el de consola.

| | **Web** «Nuevo Registro» / «Re-enrolar» | **Consola** por video |
|---|---|---|
| Vista / API | `apps/attendance/api.py::RegistroBiometricoView` (POST `/api/enrolar/`) | `scripts/registro_video.py::registrar_desde_video` |
| Motor | `scripts/registro_unificado.py::RegistroBiometrico.enrolar_usuario_headless` | `scripts/registro_video.py` |
| Muestras | `max_muestras=15` (sin mínimo explícito; acepta lo que consiga) | `MAX_FOTOS=50`, `MIN_FOTOS=15` |
| Muestreo | `step = max(1, min(8, total_frames // 100))` | `step = max(1, total_frames // 300)` |
| Nitidez | `umbral_blur = 60` (varianza del Laplaciano sobre el rostro alineado) | `UMBRAL_CALIDAD_BLUR = 60` |
| Iluminación | `umbral_brillo = 20` (media del gris del rostro alineado) | `UMBRAL_BRILLO_MIN = 20` |
| Un solo rostro | exactamente 1 detección; con >1 «MULTIPLES ROSTROS» | `len(rostros) != 1` → descarte |
| Tamaño mínimo | **60×60 px** («MUY LEJOS») | sin mínimo explícito (la alineación exige ojos ≥ 10 px) |
| Giro de cabeza | **no mide yaw**: diversidad de poses por coseno entre embeddings > **0.95** → «POSE REPETIDA» | `UMBRAL_POSE_REPETIDA = 0.95` |
| Liveness | MiniFASNet: `is_real` **y** confianza ≥ **0.90** (la reproducción de la figura la activa con `check_liveness=True`, §10) | igual, con `--liveness` para activarla |
| Vector | `mean(embeddings)` y luego normalización **L2** (`centroide / ||centroide||`) | igual |
| Persistencia | `User` + `Estudiante` + `FaceEmbedding` (fuente `WEB`) | `guardar_centroide(...)` (fuente `VIDEO`) |
| Video / imágenes | El video subido se guarda en `media/tmp/` y se **borra en el `finally`**; **no** se guardan JPGs | Guarda JPGs alineados en `data/dataset_cv/frames/<nombre>/`; no borra el video |
| Cifrado | **No hay** (ver §2) | **No hay** |

Umbrales y reglas tomados del código, sin cambios:
`umbral_blur=60`, `umbral_brillo=20`, `umbral_liveness=0.90`,
`tamaño mínimo 60 px`, `pose > 0.95`, `un solo rostro`, `15 muestras`, `step=1`.

## 2. Cifrado: no existe en el sistema

Se buscó `Fernet`, `cryptography`, `AES`, `encrypt/decrypt`, `nacl` y similares en
`scripts/`, `core/`, `apps/` y `cv_college/`: **no hay cifrado**. Los vectores se
guardan en claro en `attendance_faceembedding.embedding` (pgvector) mediante
`core/db_config.py::guardar_centroide`. Por eso **no hay nada que descifrar**: la
comparación del §4 lee el vector directamente. No se imprimen claves ni vectores
completos (solo los 6 primeros valores, la norma y el coseno, como pide la tarea).

## 3. Video usado

- `data/unc/stds/carlos/VID_20260907_103851.mp4` — 144 cuadros, 30 fps, 4.8 s,
  decodificado en **1080×1920** (vertical), con giros de cabeza (se ve en los
  previews `data/unc/_preview/carlos_v*.jpg`).
- El video original que se subió por la web **ya no existe**: la API lo guarda en
  `media/tmp/` y lo borra en el `finally` (y no conserva los JPGs del registro).
  El de `data/unc/stds/carlos/` es el video de inscripción equivalente que
  sobrevive en `data/unc/`, del mismo estudiante. Se usa ese.

## 4. Dry-run de la inscripción (solo lectura)

Script: `experiments/unc/figuras_tesis/inscripcion_dryrun.py`.
Reutiliza `RegistroBiometrico._evaluar_calidad`, `alinear_rostro`, `aplicar_clahe`,
`get_normalized_embedding` y replica el bucle headless **sin persistir**: no escribe
JPGs en el dataset, no llama a `guardar_centroide` y no toca usuarios, estudiantes ni
embeddings.

```bash
venv/bin/python experiments/unc/figuras_tesis/inscripcion_dryrun.py
```

Resultado real:

| Métrica | Valor |
|---|---|
| Cuadros analizados | **45** (el flujo se detiene al completar 15 muestras; el video tiene 144) |
| Aceptados | **15** |
| Descartados | **30**, todos por **POSE REPETIDA** (coseno con algún vector previo > 0.95) |
| Borrosos / oscuros / múltiples rostros / liveness | **0** (no ocurrieron; no se simularon) |
| Yaw de los aceptados | **−35.94° a +1.03°** |
| Coseno promedio calculado vs vector guardado | **0.9170** |

- El vector guardado de `unc_carlos` es `fuente=IMPORTADO` (viene del pickle
  histórico) y `n_muestras=50` es el valor por defecto de `importar_centroides`, no
  un conteo real. Por eso el coseno con el promedio recalculado es 0.917 y no 1.0:
  se reporta el valor medido, sin ajustar nada.
- **Liveness activa en la v2** (§10). En la corrida v1 los scores eran
  informativos; la v2 usa la puerta real y no descartó ningún cuadro. Las filas
  incluyen el score de MiniFASNet (p. ej. 0.9995 en el cuadro 1).
- **Yaw**: el flujo de inscripción no mide giro; para la tira se usó el estimador de
  pose de `uniface` (`create_head_pose_estimator`, ResNet18, 42.6 MB descargados en
  el primer uso) sobre un recorte con 30 % de margen. Es una herramienta de
  visualización, no del enrolamiento. Como contexto: en todo el video el yaw va de
  **−46.4° a +45.8°**, pero la inscripción terminó en el cuadro 45, así que el
  conjunto aceptado solo cubre el giro hacia un lado (perfil izquierdo → frontal).

`inscripcion.json` trae una fila por cuadro analizado con: cuadro, segundo, nº de
rostros, ancho del rostro, nitidez y umbral, brillo y umbral, yaw/pitch/roll, score
de liveness y umbral, decisión, motivo y similitud de pose. Para los aceptados:
6 primeros valores y norma de cada embedding, coseno de cada uno con el promedio,
6 primeros valores y norma del promedio normalizado, y el coseno con el guardado.

## 5. Imágenes

| Archivo | Contenido |
|---|---|
| `01_giro_tira.png` | 7 recortes alineados de 224×224 ordenados por yaw (−35.94° → +1.03°), sin texto dibujado; cuadro y yaw en `01_giro_tira.json`. |
| `02_descartes/01_pose_repetida_cuadro_0002.png` | Único motivo de descarte que ocurrió (POSE REPETIDA, cuadro 2). Metadatos en `02_descartes/descripcion.json`. |
| `03_aceptados_112/01..15_*.png` | Los 15 rostros 112×112 que entraron al promedio, tal como los recibe ArcFace (alineados desde el rostro con CLAHE). |
| `03_aceptados_112/4x/` | Versión 448×448 de 3 de ellos (cuadros 1, 24 y 45). |
| `04_cuadro_completo.png` | Cuadro 8 (aceptado, el más frontal, yaw −0.22°) con la caja del detector y los 5 landmarks. |

## 6. Privacidad

- **Carlos**: difuminado MEDIO, un solo `GaussianBlur` con
  `sigma = 0.0246 × lado mayor del recorte`, aplicado a cada recorte por separado
  (sigma ≈ 5.5 en 224, ≈ 2.8 en 112, ≈ 11 en 448) y al rostro dentro de la caja de
  `04` (la caja y los 5 puntos se dibujan después, por encima del difuminado).
- **Otras personas**: no aparecieron en los cuadros analizados (el video es una
  selfie de carlos; no hubo descartes por «MULTIPLES ROSTROS»). El script, por si
  acaso, aplica el difuminado fuerte de `difuminar.py` a cualquier otra detección en
  `04` y en los recortes de descarte.
- Versiones **sin difuminar**: solo en `salida_inscripcion/originales/`, ignorada
  por git (`.gitignore`).

## 7. Verificación de que no se escribió en la base

Antes y después del dry-run: **10** embeddings, **13** usuarios, **10** estudiantes.
`unc_carlos` conserva `updated_at = 2026-10-21 09:33:31` y `fuente=IMPORTADO`.
El script no llama a `guardar_centroide` ni crea usuarios/estudiantes.

## 8. Limitaciones y cosas que no se pudieron con datos reales

1. **No hubo descartes por borroso, oscuro, múltiples rostros ni liveness**: el
   video es una selfie nítida, bien iluminada, con una sola persona y sin ataques.
   No se simularon; `02_descartes/` solo contiene «POSE REPETIDA».
2. **La tira no va «de un lado al otro» completo**: la inscripción se detuvo al
   completar 15 muestras (cuadro 45 de 144), cuando el giro aún estaba en el lado
   izquierdo. El video completo sí llega a +45.8°, pero esos cuadros no forman parte
   del conjunto aceptado. Se muestra el rango real aceptado (−35.94° → +1.03°).
3. **El yaw es una estimación de uniface**, no una medida del sistema (el flujo no
   mide yaw; usa diversidad de poses).
4. **La v1 se generó sin la puerta de liveness**; la v2 la activa y no descartó
   ningún cuadro (§10). Los scores de MiniFASNet quedan en el JSON.
5. **Coseno 0.9170**: el vector guardado es `IMPORTADO` del pickle histórico, con
   un pipeline/muestras que no se pueden reconstruir exactamente. No se forzó el
   promedio para acercarlo.
6. **Sin cifrado**: no hay mecanismo que descifrar; los vectores están en claro en
   pgvector.
7. **Sin commits**: por el acuerdo del proyecto, los archivos quedan listos para
   versionar.

## 9. Comandos exactos

```bash
venv/bin/python experiments/unc/figuras_tesis/inscripcion_dryrun.py
```

## 10. Actualización (2026-11-16): liveness activa, dry-run v2 y tira del video completo

### Tarea 1 — prueba de vida en la inscripción

- La prueba de vida se ejecuta con `check_liveness=True` en
  `experiments/unc/figuras_tesis/inscripcion_dryrun.py:256`.
- La puerta que la aplica está en `scripts/registro_unificado.py:93-101`:
  MiniFASNet debe devolver `is_real=True` y confianza ≥ umbral; si no, el cuadro
  se descarta como `SPOOF (<score>)`; un fallo del modelo da `ERROR LIVENESS`.
- Umbral: `scripts/registro_unificado.py:21` → `self.umbral_liveness = 0.90`.

### Tarea 2 — dry-run v2 con liveness

```bash
venv/bin/python experiments/unc/figuras_tesis/inscripcion_dryrun.py \
  --json inscripcion_v2.json --sin-figuras
```

| Métrica | v1 | v2 (liveness activa) |
|---|---|---|
| Cuadros analizados | 45 | 45 |
| Aceptados | 15 | 15 |
| Descartados | 30 | 30 |
| Motivos de descarte | POSE REPETIDA 30 | POSE REPETIDA 30 · **SPOOF 0** |
| Yaw de los aceptados | −35.94° a +1.03° | −35.94° a +1.03° |
| Coseno promedio vs guardado | 0.9170 | 0.9170 |

- **El resultado es idéntico al de v1**: mismos 45 cuadros, mismos 15 aceptados,
  mismos 30 descartes por pose repetida y mismas similitudes.
- La liveness no descartó ningún cuadro: los 45 scores están entre **0.9945 y
  0.9999** y todos con `is_real=True`.
- `inscripcion_v2.json` se generó con `--sin-figuras`: no se regeneraron ni
  sobrescribieron `01`–`04` ni `inscripcion.json`.

### Tarea 3 — tira del giro en todo el video

```bash
venv/bin/python experiments/unc/figuras_tesis/giro_video_completo.py
```

- 144 cuadros con un solo rostro y yaw válido; el video va de **−46.4° a +45.7°**.
- 7 cuadros reales, sin texto sobre la imagen, ordenados por yaw y con blur medio
  por recorte. Metadatos en `05_giro_video_completo.json`:

| Objetivo | Cuadro | Segundo | Yaw | Estado en la inscripción |
|---|---|---|---|---|
| −45° | 106 | 3.50 | −45.5° | no analizado |
| −30° | 110 | 3.63 | −30.1° | no analizado |
| −15° | 57 | 1.87 | −15.1° | no analizado |
| 0° | 5 | 0.13 | +0.0° | descartado (POSE REPETIDA) |
| +15° | 62 | 2.03 | +16.1° | no analizado |
| +30° | 65 | 2.13 | +30.5° | no analizado |
| +45° | 71 | 2.33 | +44.4° | no analizado |

- Solo el cuadro 5 fue analizado (descartado por pose repetida); el resto es
  «no analizado» porque la inscripción se detuvo al completar las 15 muestras en
  el cuadro 45. La tira ilustra el video completo y **no cambia el flujo de
  selección de muestras**.
- Privacidad: blur medio de carlos por recorte; la versión sin difuminar está en
  `originales/05_giro_video_completo.png`.

### Verificación

- Base sin cambios: **10 embeddings, 13 usuarios, 10 estudiantes**.
- Archivos nuevos: `inscripcion_v2.json`, `05_giro_video_completo.png` (1628×224,
  300 ppp), `05_giro_video_completo.json` y `giro_video_completo.py`.

