"""Capturas de evidencia de una sesión de clase.

Genera tres imágenes por sesión mientras se procesa el video o la cámara:

- ``PLENA``: el frame con más identidades confirmadas. Se reemplaza cada vez
  que aparece un máximo nuevo.
- ``ALEATORIA``: un instante sorteado en la ventana 25–75 % de la duración.
- ``CIERRE``: un instante sorteado en la ventana 80–100 % de la duración.

Todas se guardan con los rostros difuminados: Carlos con un gaussiano medio
(``sigma = 0.0246 * lado mayor``), el resto con el desenfoque fuerte de la tesis
(``sigma = max(14, ancho/4)``, dos pasadas). La lógica de selección es pura para
poder probarla con ``pytest -m unit``; la persistencia importa Django dentro de
``_persistir``.
"""

from __future__ import annotations

import random
import time
import uuid
from datetime import datetime

import cv2

MOTIVOS = ("PLENA", "ALEATORIA", "CIERRE")
VENTANA_ALEATORIA = (0.25, 0.75)
VENTANA_CIERRE = (0.80, 1.00)
ESTADOS_CONFIRMADOS = ("CONFIRMADO", "ANCLADO")


def _segundos_de_horario(sesion):
    """Duración esperada a partir del horario de la asignación."""
    try:
        asignacion = sesion.asignacion_clase
        inicio = asignacion.horario_inicio
        fin = asignacion.horario_fin
        if isinstance(inicio, str):
            inicio = datetime.strptime(inicio, "%H:%M:%S").time()
        if isinstance(fin, str):
            fin = datetime.strptime(fin, "%H:%M:%S").time()
        inicio = datetime.combine(datetime.today(), inicio)
        fin = datetime.combine(datetime.today(), fin)
        segundos = (fin - inicio).total_seconds()
        if segundos > 0:
            return segundos
    except Exception:
        pass
    return 3600.0


class ProgramadorCapturas:
    """Decide cuándo tomar cada captura y delega el guardado.

    ``duracion_segundos`` es la duración esperada (video o clase). Si no se
    conoce, se usa el horario de la asignación. ``semilla`` fija el sorteo para
    que una corrida sea reproducible.
    """

    def __init__(self, sesion, duracion_segundos=None, semilla=None, ahora=None):
        self.sesion = sesion
        self.semilla = semilla or uuid.uuid4().hex[:8]
        self.rnd = random.Random(self.semilla)
        if duracion_segundos and duracion_segundos > 0:
            self.duracion = float(duracion_segundos)
        else:
            self.duracion = float(_segundos_de_horario(sesion))
        self.inicio = ahora if ahora is not None else time.time()
        self.ventanas = {
            "ALEATORIA": ("25-75", self.rnd.uniform(*VENTANA_ALEATORIA)),
            "CIERRE": ("80-100", self.rnd.uniform(*VENTANA_CIERRE)),
        }
        self._mejor_plena = -1
        self._guardadas = set()
        self._ultimo_frame = None
        self._ultimas_decisiones = []

    # ── Selección ──────────────────────────────────────────────
    @staticmethod
    def _n_confirmados(decisiones):
        return len({
            d.get("nombre")
            for d in decisiones
            if d.get("estado") in ESTADOS_CONFIRMADOS
            and d.get("nombre")
            and d.get("nombre") != "Desconocido"
        })

    def evaluar(self, frame, decisiones, progreso, guardar=None):
        """Procesa un frame y devuelve los motivos guardados en este paso.

        ``progreso`` son los segundos transcurridos de la sesión (para un video,
        ``frame_idx / fps`` para no depender de la velocidad de cómputo).
        """
        self._ultimo_frame = frame
        self._ultimas_decisiones = decisiones
        eventos = []

        confirmados = self._n_confirmados(decisiones)
        if confirmados > self._mejor_plena:
            self._mejor_plena = confirmados
            eventos.append("PLENA")

        for motivo, (ventana, fraccion) in self.ventanas.items():
            if motivo not in self._guardadas and progreso >= self.duracion * fraccion:
                eventos.append(motivo)

        for motivo in eventos:
            try:
                self._guardar(motivo, frame, decisiones, guardar)
            except Exception as exc:
                print(f"[AVISO] No se pudo guardar la captura {motivo}: {exc}")

        return eventos

    def finalizar(self, frame=None, decisiones=None, guardar=None):
        """Garantiza las tres capturas aunque el video termine antes del sorteo."""
        frame = self._ultimo_frame if frame is None else frame
        decisiones = self._ultimas_decisiones if decisiones is None else decisiones
        if frame is None:
            return []

        eventos = []
        for motivo in MOTIVOS:
            if motivo not in self._guardadas:
                eventos.append(motivo)
        for motivo in eventos:
            self._guardar(motivo, frame, decisiones, guardar)
        return eventos

    def _guardar(self, motivo, frame, decisiones, guardar):
        ventana = self.ventanas.get(motivo, ("", 0.0))[0]
        if guardar is not None:
            guardar(motivo, frame, decisiones, ventana, self.semilla)
        else:
            self._persistir(motivo, frame, decisiones, ventana, self.semilla)
        self._guardadas.add(motivo)

    # ── Persistencia ───────────────────────────────────────────
    def _persistir(self, motivo, frame, decisiones, ventana, semilla):
        from django.core.files.base import ContentFile
        from django.utils import timezone

        from apps.attendance.models import CapturaSesion
        from core.utils_facial import difuminar_region

        imagen = frame.copy()
        for decision in decisiones:
            bbox = decision.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox[:4])
            ancho, alto = x2 - x1, y2 - y1
            if ancho <= 0 or alto <= 0:
                continue
            es_carlos = (
                decision.get("nombre") == "carlos"
                and decision.get("estado") in ESTADOS_CONFIRMADOS
            )
            if es_carlos:
                # Regla de la tesis: Carlos queda con un desenfoque medio.
                sigma = 0.0246 * max(ancho, alto)
                imagen = difuminar_region(imagen, bbox, sigma=sigma, pasadas=1)
            else:
                # Regla fuerte para cualquier otra persona.
                imagen = difuminar_region(imagen, bbox, pasadas=2)

        ok, buffer = cv2.imencode(
            ".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        if not ok:
            return None

        n_caras = len(decisiones)
        n_confirmados = self._n_confirmados(decisiones)
        registro = (
            CapturaSesion.objects.filter(sesion=self.sesion, motivo=motivo)
            .order_by("-id")
            .first()
        )
        nombre = f"captura_{motivo.lower()}_{uuid.uuid4().hex[:8]}.jpg"
        archivo = ContentFile(buffer.tobytes(), name=nombre)

        if registro is None:
            return CapturaSesion.objects.create(
                sesion=self.sesion,
                motivo=motivo,
                imagen=archivo,
                tomada_en=timezone.now(),
                n_caras=n_caras,
                n_confirmados=n_confirmados,
                semilla=semilla if motivo != "PLENA" else "",
                ventana=ventana,
            )

        if registro.imagen:
            registro.imagen.delete(save=False)
        registro.imagen.save(nombre, archivo, save=False)
        registro.tomada_en = timezone.now()
        registro.n_caras = n_caras
        registro.n_confirmados = n_confirmados
        registro.semilla = semilla if motivo != "PLENA" else ""
        registro.ventana = ventana
        registro.save()
        return registro
