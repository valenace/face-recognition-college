# Figuras de tesis — recorrido de un rostro y capturas del panel

Material generado para la tesis con **datos reales del sistema**. No se modificó el
motor (`scripts/`), ni `core/`, ni `apps/`, ni la configuración, ni los registros
existentes de la base. La única escritura en la base fue la creación de una sesión
de demo nueva (**#105**, aprobada de antemano), que se conserva.

Fecha de generación: 2026-11-11.

## 1. Fuente de datos

- **Video de trabajo:** `data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4`
  - 1920×1080, 29.997 fps, **2123 cuadros**, 70.791 s.
  - Es el segmento **36 s → fin** del video principal etiquetado
    `data/unc/salon/VID_20260907_102851.mp4` (3203 cuadros, 106.809 s).
  - El corte es exacto: `VID_20260907_102851_parte1_00-36s.mp4` tiene 1080 cuadros
    (36.004 s). Por eso un cuadro `N` (1-based, como lo cuenta el motor) de la parte 2
    corresponde al cuadro `1080 + N − 1` (0-based) del video completo:
    `segundo_video_completo = 36 + (N − 1)/30`.
- **Estudiante de ejemplo:** `carlos` (`unc_carlos`, Carlos Mendoza).
- **Base vectorial:** PostgreSQL 16 + pgvector 0.6.0. Hoy tiene **10 centroides**:
  los 9 `unc_*` (50 muestras cada uno) **y `val`** (Valentina, 15 muestras). El motor
  compara contra los 10, así que `datos_recorrido.json` lista las 10 similitudes
  (la tarea mencionaba 9; se conserva el comportamiento real del sistema).
- **Consentimiento:** `val` se considera inscrita con consentimiento, así que puede
  quedar visible (decisión del usuario del proyecto).

## 2. Configuración usada (la del motor, sin cambios)

| Parámetro | Valor |
|---|---|
| Umbral de similitud (coseno) | 0.30 |
| Banda de revisión ("posible …") | 0.30 – 0.40 |
| Umbral de anti-spoofing | 0.90 |
| Confianza mínima del detector | 0.75 |
| Tamaño mínimo de rostro (motor de consola) | > 40 px de ancho |
| Tamaño mínimo de rostro (flujos con sesión / web) | > 20 px de ancho |
| Anti-spoofing omitido por debajo de | 60 px de ancho |
| Votos para confirmar | 3 (ventana de 5 cuadros) |
| Revalidación del ancla | cada 30 cuadros |
| Margen de conflicto / veto | 0.05 / 90 cuadros |

- **Modelos:** `uniface` 3.3.0 — **RetinaFace** (detección + 5 landmarks),
  **ArcFace** (embedding 512 d, normalizado L2), **MiniFASNet** (anti-spoofing).
- **Cómputo:** CPU (`onnxruntime` CPU, `faiss-cpu`), como el resto del proyecto.

## 3. Comandos exactos ejecutados

Desde la raíz del repositorio:

```bash
# 0) Playwright en el venv (aislado y gitignored; usa el Chrome del sistema,
#    no se descargaron binarios de navegador)
venv/bin/python -m pip install playwright

# 1) Tarea 1: barrido del video con el motor real (~5 min) y figuras 01-05
venv/bin/python experiments/unc/figuras_tesis/recorrido_rostro.py --estudiante carlos

#    (reejecución solo de la elección/figuras usando el barrido cacheado, tras
#     corregir la posición de la etiqueta de carlos en 02)
venv/bin/python experiments/unc/figuras_tesis/recorrido_rostro.py --estudiante carlos --reusar-scan

# 2) Sesión real del video (se conserva; imprime el id) — ~5 min
venv/bin/python manage.py ver_flujo \
  --video data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4 \
  --desde 0 --hasta 70.8 --crear-sesion

# 3) Servidor de desarrollo
venv/bin/python manage.py runserver 127.0.0.1:8000 --noreload

# 4) Tarea 2: capturas 1920×1080 (login admin, oculta el indicador de usuario)
venv/bin/python experiments/unc/figuras_tesis/capturas_web.py --sesion 105

# 5) Tarea 3: difuminado + versiones intactas en salida/originales/
venv/bin/python experiments/unc/figuras_tesis/difuminar.py
```

`recorrido_rostro.py` acepta además `--max-frames` (pruebas rápidas), `--cache`
(ruta del barrido) y `--cuadro` (forzar un cuadro candidato concreto). El barrido
completo quedó cacheado en `salida/_tmp_scan.json`, así que las figuras se pueden
regenerar sin repetir los 2123 cuadros de inferencia.

## 4. Tarea 1: recorrido de un rostro (carlos)

- Cuadros procesados: 2123 · **17 confirmaciones** de carlos a lo largo del video.
- Cuadros candidatos con identidad confirmada y rostro ≥ 60 px: **6**.

| Cuadro | Estado | Ancho detector | Frontalidad (score) |
|---|---|---|---|
| 1729 | CONFIRMADO | 59.84 px | 0.274 |
| 1797 | ANCLADO | 59.85 px | 0.397 |
| **2089** | **CONFIRMADO** | **60.40 px** | **0.425** |
| 2090 | ANCLADO | 60.08 px | 0.439 |
| 2105 | ANCLADO | 59.22 px | 0.451 |
| 2106 | ANCLADO | 60.59 px | 0.440 |

**Cuadro elegido: 2089** (segundo 69.61 de la parte 2; cuadro 0-based 3168 del video
completo, segundo 105.61). Es exactamente el **tercer voto** de la confirmación:

- Votos: cuadro **2087** (1/3, sim 0.5489), **2088** (2/3, sim 0.5583) y **2089**
  (3/3, sim 0.5897) — los tres del mismo `track_id` 179.
- Pista 179, estado **CONFIRMADO**, sin banda de revisión (`revision=false`).
- BBox del detector: `[1823.68, 516.69, 1884.08, 587.92]` → **60.40 × 71.22 px**,
  confianza del detector **0.9865**.
- Frontalidad: distancia interocular/ancho = 0.4379, inclinación de ojos = 0.0302,
  nariz centrada y dentro del rango que exige el motor.
- Similitudes (FAISS, las 10): carlos **0.5897**, kate 0.1620, bob 0.1389,
  val 0.1201, dani 0.0735, alexa 0.0223, jesus −0.0188, fran −0.0198,
  kevin −0.0278, jose −0.0455. Margen top1−top2 = **0.4277**.
- Liveness (MiniFASNet, mismo cuadro): score **0.9927**, `is_real=true`,
  decisión del motor **`real`** (umbral 0.90).
- `datos_recorrido.json` incluye además el embedding (norma 1.0, primeros 6 y
  últimos 2 valores), los 5 landmarks, la configuración completa y los modelos.

> Nota: el rostro de carlos es pequeño en este video (cámara lejana). El cuadro
> elegido es el de mayor calidad que cumple el requisito de ≥ 60 px **y** está
> confirmado en el instante exacto del tercer voto. En el encuadre queda en el borde
> derecho, por eso la etiqueta de `02_deteccion.png` se dibuja desplazada para no
> cortarse.

## 5. Tarea 2: capturas del panel (1920×1080)

| Archivo | Contenido |
|---|---|
| `10_directorio.png` | `/directorio/`: los 10 registros biométricos (9 `unc_*` + `val`), todos con biometría activa. |
| `11_sesion_detalle.png` | `/sesiones/105/` (zoom CSS 0.75): tarjetas Confirmados 9 · Ausentes 1 · Por revisar 1 · Intrusos 15 · Spoofing 0 · Otra sección 0, la tabla de revisión (Jesús Herrera 0.396) y los 9 confirmados con sus similitudes. |
| `11b_sesion_intrusos.png` | La misma sesión desplazada a los intrusos: 15 filas `INTRUSO` con su similitud y la mejor coincidencia que guardó la nota. |
| `12_en_vivo.png` | `/en-vivo/` con el servicio en marcha sobre la parte 2: cuadro anotado (verde confirmado, amarillo posible, rojo desconocido), 709 cuadros, 6.2 fps, 9 caras. |

- **Sesión 105** (creada por `ver_flujo --crear-sesion`, asignación `DEMO-FLUJO`,
  profesor `prof_flujo`): **9 `ASISTENCIA_NORMAL`** (jose 0.751, carlos 0.674,
  dani 0.626, bob 0.600, kevin 0.590, fran 0.571, kate 0.501, alexa 0.472,
  jesus 0.396) y **15 `INTRUSO`** (similitud de la mejor coincidencia entre 0.051 y
  0.203). **0 `SPOOFING`**: en esta corrida el motor no marcó ningún evento de
  spoofing; la tarjeta se muestra en 0 porque es el dato real, no se simuló.
- La captura `12_en_vivo.png` usa el modo **"Sin sesión (solo visualizar)"**: el
  cuadro anotado es real, pero la métrica «Confirmados» queda en 0 porque no hay
  sesión donde escribir. Así la captura no altera la base.
- En ninguna captura aparece el usuario ni la contraseña: el indicador de perfil
  de la barra lateral y el de la barra superior se ocultan antes de disparar la
  foto (el login no se captura). El directorio solo muestra los datos de los
  estudiantes inscritos.

## 6. Tarea 3: privacidad

- **Regla aplicada** (más estricta que la decisión del motor): un rostro queda
  visible solo si su mejor similitud coseno es **≥ 0.40** y el alias pertenece al
  conjunto consentido (`alexa, bob, carlos, dani, fran, jesus, jose, kate, kevin,
  val`). Todo lo demás se difumina, **incluidos los rostros de menos de 40 px**, que
  no se pueden verificar.
- **Detección:** RetinaFace a confianza ≥ 0.50 sobre la imagen completa **y** sobre
  una ventana deslizante de 400×300 px ampliada 3× (paso 150 px). Las detecciones
  de la ventana solo se usan para difuminar, nunca para dejar visible.
- **Difuminado:** `cv2.GaussianBlur` con σ = máx(14, ancho/4), **dos pasadas**, con
  un 12 % de margen alrededor de la caja.
- Resultado: **20 de 24** rostros difuminados en `01`/`02` (quedan visibles dani
  0.602, jose 0.749 y carlos 0.590 — los tres inscritos), **16 de 16** en
  `12_en_vivo.png` (las caras de la página se ven a ~10–33 px y no son verificables),
  y **0** en las capturas del panel. El detalle rostro a rostro está en
  `difuminado.json`. Las detecciones duplicadas de una cara que ya quedó visible no
  se vuelven a difuminar (evita manchas sobre jose en `02`).
- Las versiones **sin difuminar** están en `salida/originales/` (ignorada por git:
  `.gitignore` incluye `experiments/unc/figuras_tesis/salida/originales/`). El
  resto de `figuras_tesis/` sí queda versionado (se añadieron reglas de negación
  porque `/experiments/` estaba ignorado por completo).

## 7. Archivos entregados

```
experiments/unc/figuras_tesis/
├── recorrido_rostro.py          # Tarea 1 (motor real, sin modificarlo)
├── capturas_web.py              # Tarea 2 (Playwright + Chrome del sistema)
├── difuminar.py                 # Tarea 3 (idempotente, parte de originales/)
└── salida/
    ├── 01_cuadro_original.png   # cuadro completo, 1920×1080, 300 ppp (con difuminado)
    ├── 02_deteccion.png         # las 10 detecciones que procesa el motor (conf ≥ 0.75 y > 40 px);
    │                            #   carlos con nombre, similitud y 5 landmarks, el resto solo con caja
    ├── 03_recorte.png           # recorte del bbox del detector, tal cual (60×71 px)
    ├── 04_alineado.png          # alineado 112×112 con la plantilla ArcFace, antes de CLAHE
    ├── 05_clahe.png             # alineado 112×112 del cuadro con CLAHE = entrada real de ArcFace
    ├── 04_alineado_4x.png       # el mismo 04 ampliado 4× (Lanczos) para impresión
    ├── 05_clahe_4x.png          # el mismo 05 ampliado 4× (Lanczos) para impresión
    ├── nativo_112/              # copias nativas 112×112 de 04 y 05
    ├── datos_recorrido.json     # todos los números reales de la decisión
    ├── 10_directorio.png        # captura 1920×1080
    ├── 11_sesion_detalle.png    # captura 1920×1080 (sesión 105)
    ├── 11b_sesion_intrusos.png  # detalle de intrusos de la misma sesión
    ├── 12_en_vivo.png           # captura 1920×1080 con cuadro anotado
    ├── difuminado.json          # informe del filtro de privacidad
    ├── _tmp_scan.json           # caché del barrido (permite regenerar sin inferencia)
    └── originales/              # versiones SIN difuminar (ignorada por git)
```

- **«Original»** en `01_cuadro_original.png` significa *sin anotaciones* (el cuadro
  tal como lo lee el motor); la versión **sin difuminar** está en `originales/`.
- `03`, `04` y `05` no se difuminan: contienen solo el rostro de carlos (inscrito).
- `04_alineado.png`/`05_clahe.png` son el tamaño nativo 112×112; a 300 ppp eso mide
  ~0.95 cm. Para impresión se entregan las versiones `_4x` (448×448).
- El orden real del preprocesado es **CLAHE sobre el cuadro completo → alineación a
  112×112 → ArcFace**, así que `05_clahe.png` es literalmente la imagen que entra a
  la red (se usa la misma función `uniface.face_utils.face_alignment` que el
  reconocedor).

## 8. Problemas, diferencias y decisiones

1. **10 centroides, no 9.** La base tiene además `val` (Valentina, 15 muestras,
   registrada el 10-nov). El motor compara contra los 10 y así se reporta.
2. **Sesión del video.** La sesión 104 (10-nov) era de otra corrida y **no se tocó**.
   Se creó una sesión nueva (105) con la parte 2 y se conserva, como se acordó.
3. **Spoofing en 0.** La sesión 105 no tiene eventos `SPOOFING`; la tarjeta de la
   captura muestra 0. Es un dato real, no simulado.
4. **En vivo sin sesión.** Para no escribir en la base, `12_en_vivo.png` se tomó en
   modo «Sin sesión (solo visualizar)»; por eso «Confirmados» queda en 0 aunque el
   cuadro anotado muestra identidades confirmadas.
5. **`11` y `11b`.** La página completa mide ~1960 px de alto; a 1920×1080 con zoom
   1 se perdían los intrusos. Se entregan dos vistas a zoom 0.75: resumen +
   confirmados (`11`) y detalle de intrusos (`11b`).
6. **Rostro del borde derecho.** En `01`/`02` una mujer con gafas aparece cortada
   por el borde derecho; RetinaFace no detecta su rostro completo, pero la ventana
   deslizante sí encontró la parte visible (55.9 px) y quedó difuminada.
7. **Cara cortada en el borde izquierdo.** La persona de gorra del borde izquierdo
   está de espaldas/de perfil; no se le ve el rostro, así que no se difuminó.
8. **`02` y `01` comparten decisiones.** La figura anotada cambia ligeramente los
   píxeles y la identificación de carlos bajaba de 0.590 a ~0.38 (se habría
   difuminado). Por eso `02` usa las detecciones y decisiones tomadas sobre
   `01` limpio: el conjunto de rostros visibles es idéntico en ambas.
9. **Conteo de cuadros de OpenCV.** `CAP_PROP_FRAME_COUNT` informa 2153 para la
   parte 2, pero el archivo tiene 2123 cuadros reales (ffprobe). El bucle se detiene
   en el fin real del archivo; no afecta los resultados.
10. **Etiqueta de carlos.** En la primera pasada la etiqueta se cortaba en el borde
    derecho; se corrigió la posición y se regeneraron las figuras con la caché
    (`--reusar-scan`), sin repetir la inferencia.
11. **`val` como ausente en la sesión 105.** La sesión demo inscribe a todos los
    `Estudiante` de la base, incluida `val`, que no aparece en el video; por eso
    figura como ausente y el resumen dice «Ausentes 1».
12. **Sin commits.** Por el acuerdo del proyecto no se hizo `commit` ni `push`; los
    archivos quedan en el árbol de trabajo listos para versionar, y `originales/`
    queda excluida por `.gitignore`.
