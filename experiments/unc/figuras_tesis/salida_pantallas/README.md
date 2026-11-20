# Capturas del prototipo — evidencia de una sesión

**Estado:** listo para entrega. Las capturas de pantalla, los recortes y el
`sesion.json` corresponden a una ejecución real del flujo en vivo sobre el video
de la clase.

---

## Sesión documentada

| Dato | Valor |
|---|---|
| Sesión | **107** (`POC-AULA-6`, sección `POC-A6`, Aula 6) |
| Fecha | 2026-11-20 |
| Video | `data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4` |
| Inscritos | 9 |
| Confirmados | **9** |
| Ausentes | **0** |
| Por revisar (0.30–0.40) | **1** |
| No reconocidos | **15** |
| Suplantaciones | **0** |
| Recortes de eventos | **15** |
| Capturas de la clase | **3** (plena, aleatoria y cierre) |

Las tres capturas de la clase:

| Captura | Hora | Caras | Confirmados | Ventana |
|---|---|---|---|---|
| Plena (momento con más identidades) | 14:07 | 18 | 8 | — |
| Aleatoria (sorteo 25–75 %) | 14:01 | 14 | 4 | 25–75 |
| Cierre (sorteo 80–100 %) | 14:07 | 18 | 5 | 80–100 |

Los números completos están en `sesion.json`.

---

## Figuras entregadas

| Archivo | Contenido |
|---|---|
| `11_sesion_detalle.png` | Página completa del detalle de la sesión: resumen, las 3 capturas de la clase, presentes, ausentes, suplantación y rostros desconocidos. |
| `11r_capturas.png` | Recorte de la sección «Capturas del salón» con las 3 capturas. |
| `11r_presentes.png` | Recorte de la tabla de presentes (nombres y matrículas difuminados). |
| `11r_ausentes.png` | Recorte de la sección de ausentes. |
| `11r_suplantacion.png` | Recorte de la sección de suplantación. |
| `11r_desconocidos.png` | Recorte de los 15 rostros no reconocidos, con sus coincidencias y horas. |
| `20_nuevo_registro.png` | Formulario «Registrar rostro» del Directorio, abierto y vacío, sin enviar. |
| `sesion.json` | Números de la sesión y momento de cada captura. |

Las versiones sin difuminar están en `originales/`, que no se versiona.

---

## Comandos usados

```bash
# 1. Servidor de desarrollo (necesario para las capturas de pantalla)
venv/bin/python manage.py runserver

# 2. Sesión de la prueba de concepto (imprime el id; esta entrega usó el 107)
venv/bin/python experiments/unc/figuras_tesis/crear_sesion_poc.py

# 3. Procesar el video con el flujo en vivo: escribe asistencia y las 3 capturas
venv/bin/python experiments/unc/figuras_tesis/procesar_sesion_vivo.py \
  --sesion 107 \
  --fuente data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4

# 4. Capturas de pantalla (Playwright + Chrome, deviceScaleFactor=2)
venv/bin/python experiments/unc/figuras_tesis/captura_pantallas.py \
  --sesion 107 --dsf 2 \
  --salida experiments/unc/figuras_tesis/salida_pantallas

# 5. Números de la sesión
venv/bin/python experiments/unc/figuras_tesis/sesion_json.py --sesion 107
```

Si se repite la corrida, `crear_sesion_poc.py` crea una sesión nueva e imprime su
id; los comandos siguientes deben usar ese id.

---

## Cómo funciona la evidencia de la sesión

- `core/capturas_sesion.py:52` — `ProgramadorCapturas` decide los tres momentos:
  el frame con más identidades confirmadas (`PLENA`), un instante sorteado en la
  ventana 25–75 % (`ALEATORIA`) y otro en la ventana 80–100 % (`CIERRE`). La
  semilla y la ventana quedan guardadas en la fila.
- `core/capturas_sesion.py:137` — `_persistir` guarda la imagen en
  `CapturaSesion` con `n_caras`, `n_confirmados`, `tomada_en`, `semilla` y
  `ventana`.
- `core/servicio_en_vivo.py:174` — el flujo en vivo (`/en-vivo/`) usa el
  programador en cada frame; al terminar garantiza las tres capturas.
- `scripts/asistencia_unificada_optimizada.py:541` — la consola con `--sesion`
  usa el mismo programador.
- `apps/attendance/models.py:245` — modelo `CapturaSesion` (`PLENA`,
  `ALEATORIA`, `CIERRE`, `EVENTO`).
- `apps/attendance/views.py:245` y
  `apps/attendance/templates/attendance/sesion_detalle.html:113` — el detalle de
  la sesión arma y muestra las tres capturas.
- La presencia del docente se registra en `SesionClase.notas_profesor`
  (`apps/attendance/models.py:72`, escrita desde
  `core/registro_asistencia.py:164`).
- Las decisiones del docente sobre una anomalía quedan auditadas en
  `alerta_revisada` y `notas_auditoria` (`apps/attendance/models.py:112`), y se
  resuelven desde el detalle de la sesión (`apps/attendance/views.py:406`).

---

## Privacidad de las imágenes

- La barra superior no muestra el usuario, la contraseña ni el nombre de la
  cuenta.
- Los nombres y las matrículas de las tablas se difuminan con un gaussiano de
  **sigma 11** sobre el texto.
- En las capturas de la clase, Carlos (`unc_carlos`) lleva un difuminado medio
  con `sigma = 0.0246 × lado mayor del recorte`; el resto de las personas lleva
  el difuminado fuerte de `difuminar.py` (`sigma = max(14, ancho/4)`, dos
  pasadas). La implementación está en `core/utils_facial.py:91`.
- Los recortes de rostros no reconocidos ya se guardan difuminados desde
  `core/registro_asistencia.py:40`.

---

## Elementos del prototipo incluidos en las figuras

- Detalle de sesión con resumen, nómina completa y banda de revisión 0.30–0.40.
- Tres capturas de la clase por sesión, con sus horas, número de caras y
  confirmados.
- Recortes de rostros no reconocidos y sección de prueba de vida.
- Gestión de la sesión: aceptar/rechazar una asistencia límite, marcar presente
  a un ausente, finalizar y descartar alertas.
- Registro facial desde el Directorio con archivo o cámara, sin conservar el
  video.
