"""Datos de demostracion para las pantallas de sesion y directorio.

Se activa solo con ``?demo=1`` y un usuario DEVELOPER o superusuario. No toca
la base de datos y no usa rostros reales: las imagenes se generan con PIL a
partir de siluetas de aula, con las caras difuminadas, para poder tomar
capturas de pantalla o presentar la interfaz sin exponer biometria.

Nada de esto se muestra como "demo" en pantalla: las plantillas reciben los
mismos campos que con datos reales.
"""

import random
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

from django.conf import settings
from django.utils import timezone

DIAS_TEXTO = {
    0: "lunes",
    1: "martes",
    2: "miércoles",
    3: "jueves",
    4: "viernes",
    5: "sábado",
    6: "domingo",
}


def es_modo_demo(request):
    """True solo para ``?demo=1`` y un usuario con rol DEVELOPER o superusuario."""
    if request.GET.get("demo") != "1":
        return False
    usuario = getattr(request, "user", None)
    if usuario is None or not usuario.is_authenticated:
        return False
    if usuario.is_superuser:
        return True
    return getattr(usuario, "role", "") == "DEVELOPER"


# ── Imagenes sinteticas ────────────────────────────────────────────────


def _tono_piel(rnd):
    return rnd.choice([
        (226, 190, 160), (205, 168, 138), (185, 145, 115),
        (160, 120, 92), (232, 198, 170),
    ])


def _aula(semilla, ancho=1280, alto=720):
    from PIL import Image, ImageDraw, ImageFilter

    rnd = random.Random(semilla)
    img = Image.new("RGB", (ancho, alto), (228, 233, 240))
    d = ImageDraw.Draw(img)

    # Pared, pizarra y escritorio del docente.
    d.rectangle([0, 0, ancho, 240], fill=(212, 220, 231))
    d.rounded_rectangle(
        [90, 35, ancho - 90, 215], radius=10,
        fill=(250, 250, 249), outline=(196, 202, 210), width=3,
    )
    d.rounded_rectangle([ancho - 380, 222, ancho - 110, 286], radius=12, fill=(178, 160, 140))
    d.rounded_rectangle([120, 222, 420, 286], radius=12, fill=(178, 160, 140))

    # Mesas en tres filas.
    for fila in range(3):
        y = 372 + fila * 112
        for col in range(4):
            x = 55 + col * 305
            d.rounded_rectangle([x, y, x + 250, y + 72], radius=14, fill=(166, 148, 128))
            d.rounded_rectangle([x, y + 60, x + 250, y + 72], radius=6, fill=(150, 132, 114))

    # Personas: cabeza y hombros en una capa aparte que luego se difumina.
    personas = []
    for fila in range(3):
        y = 342 + fila * 112
        for col in range(4):
            if rnd.random() < 0.20:
                continue
            cx = 120 + col * 300 + rnd.randint(-14, 14)
            cy = y - 52 + rnd.randint(-8, 8)
            personas.append((cx, cy, rnd.randint(26, 34)))

    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dc = ImageDraw.Draw(capa)
    for cx, cy, r in personas:
        dc.ellipse(
            [cx - r, cy - int(r * 1.25), cx + r, cy + int(r * 1.25)],
            fill=_tono_piel(rnd) + (255,),
        )
        dc.rounded_rectangle(
            [cx - int(r * 1.55), cy + int(r * 0.95), cx + int(r * 1.55), cy + int(r * 2.3)],
            radius=int(r * 0.55), fill=(68, 80, 98, 255),
        )
    capa = capa.filter(ImageFilter.GaussianBlur(radius=11))
    return Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")


def _retrato(semilla, lado=320):
    from PIL import Image, ImageDraw, ImageFilter

    rnd = random.Random(semilla)
    img = Image.new("RGB", (lado, lado), (223, 228, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, lado, int(lado * 0.42)], fill=(208, 216, 227))
    d.rounded_rectangle([0, int(lado * 0.72), lado, lado], radius=18, fill=(150, 160, 176))

    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dc = ImageDraw.Draw(capa)
    r = int(lado * 0.27)
    cx, cy = lado // 2, int(lado * 0.42)
    dc.ellipse([cx - r, cy - int(r * 1.3), cx + r, cy + int(r * 1.3)], fill=_tono_piel(rnd) + (255,))
    dc.rounded_rectangle(
        [cx - int(r * 1.7), cy + int(r * 1.0), cx + int(r * 1.7), lado],
        radius=int(r * 0.6), fill=(68, 80, 98, 255),
    )
    capa = capa.filter(ImageFilter.GaussianBlur(radius=9))
    return Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")


def _imagenes():
    """Genera (una sola vez) las imagenes de la demo y devuelve sus URLs."""
    destino = Path(settings.MEDIA_ROOT) / "demo"
    destino.mkdir(parents=True, exist_ok=True)

    archivos = {
        "PLENA": destino / "captura_plena.jpg",
        "ALEATORIA": destino / "captura_aleatoria.jpg",
        "CIERRE": destino / "captura_cierre.jpg",
        "DESCONOCIDO": destino / "desconocido.jpg",
        "SUPLANTACION": destino / "suplantacion.jpg",
    }

    if not all(ruta.exists() for ruta in archivos.values()):
        for motivo, semilla in (("PLENA", 11), ("ALEATORIA", 23), ("CIERRE", 37)):
            _aula(semilla).save(archivos[motivo], quality=86)
        _retrato(5).save(archivos["DESCONOCIDO"], quality=88)
        _retrato(9).save(archivos["SUPLANTACION"], quality=88)

    base = settings.MEDIA_URL
    return {clave: f"{base}demo/{ruta.name}" for clave, ruta in archivos.items()}


# ── Objetos de prueba ──────────────────────────────────────────────────


def _usuario(nombre, matricula):
    partes = nombre.split(" ", 1)
    return SimpleNamespace(
        id=abs(hash(matricula)) % 9000 + 100,
        username=matricula,
        first_name=partes[0],
        last_name=partes[1] if len(partes) > 1 else "",
        get_full_name=lambda: nombre,
        estudiante_perfil=SimpleNamespace(matricula=matricula),
    )


def _estudiante(nombre, matricula):
    usuario = _usuario(nombre, matricula)
    return SimpleNamespace(user=usuario, matricula=matricula, id=usuario.id)


def _registro(estudiante, hora, ultima, similitud, registro_id):
    return SimpleNamespace(
        id=registro_id,
        estudiante=estudiante,
        hora_entrada=hora,
        ultima_vez_visto=ultima,
        similitud_ia=similitud,
        en_revision=similitud is not None and similitud < 0.40,
        tipo_evento="ASISTENCIA_NORMAL",
        notas_auditoria="",
        captura_fraude=None,
        alerta_revisada=False,
    )


def _evento(url, hora, motivo, candidato="", similitud=None, evento="INTRUSO", registro_id=100):
    return SimpleNamespace(
        id=registro_id,
        estudiante=None,
        hora_entrada=hora,
        ultima_vez_visto=hora,
        similitud_ia=similitud,
        mejor_coincidencia=candidato,
        mejor_similitud=similitud,
        tipo_evento=evento,
        notas_auditoria=motivo,
        captura_fraude=SimpleNamespace(url=url),
        alerta_revisada=False,
        en_revision=False,
    )


def _captura(url, motivo, hora, caras, confirmados, ventana="", semilla=""):
    return SimpleNamespace(
        motivo=motivo,
        imagen=SimpleNamespace(url=url),
        tomada_en=datetime.combine(date.today(), hora),
        n_caras=caras,
        n_confirmados=confirmados,
        ventana=ventana,
        semilla=semilla,
    )


# ── Contextos ──────────────────────────────────────────────────────────


def contexto_demo_sesion(estado="EN_CURSO"):
    urls = _imagenes()
    hoy = timezone.localtime().date()

    presentes = [
        _registro(_estudiante("Jorge Medina", "UNC-2026-001"), time(8, 2), time(9, 46), 0.91, 1),
        _registro(_estudiante("Kate Ruiz", "UNC-2026-002"), time(8, 5), time(9, 44), 0.34, 2),
        _registro(_estudiante("Dani Paz", "UNC-2026-003"), time(8, 7), time(9, 45), 0.88, 3),
        _registro(_estudiante("Fran López", "UNC-2026-004"), time(8, 12), time(9, 41), 0.31, 4),
        _registro(_estudiante("José Rangel", "UNC-2026-006"), time(8, 9), time(9, 43), 0.86, 5),
        _registro(_estudiante("Alexa Cedeño", "UNC-2026-007"), time(8, 3), time(9, 47), 0.93, 6),
    ]
    ausentes = [
        _estudiante("Jesús Mora", "UNC-2026-005"),
        _estudiante("Carlos Pérez", "UNC-2026-008"),
        _estudiante("Kevin Silva", "UNC-2026-009"),
    ]
    desconocidos = [
        _evento(urls["DESCONOCIDO"], time(8, 23), "Persona no registrada.", "jesus", 0.21, "INTRUSO", 101),
        _evento(urls["DESCONOCIDO"], time(8, 51), "Persona no registrada.", "carlos", 0.19, "INTRUSO", 102),
        _evento(urls["DESCONOCIDO"], time(9, 18), "Persona no registrada.", "", None, "INTRUSO", 103),
    ]
    suplantaciones = [
        _evento(
            urls["SUPLANTACION"], time(9, 5),
            "Posible fraude (anti-spoofing). Mejor coincidencia: jesus (0.93).",
            "jesus", 0.93, "SPOOFING", 104,
        ),
    ]
    capturas = {
        "PLENA": _captura(urls["PLENA"], "PLENA", time(8, 41), 9, 6),
        "ALEATORIA": _captura(
            urls["ALEATORIA"], "ALEATORIA", time(9, 12), 8, 6,
            ventana="25-75", semilla="r-4f2a",
        ),
        "CIERRE": _captura(urls["CIERRE"], "CIERRE", time(9, 47), 7, 5, ventana="80-100", semilla="r-9c17"),
    }
    capturas_lista = [
        {
            "motivo": "PLENA",
            "titulo": "Plena",
            "descripcion": "El momento con más identidades confirmadas.",
            "captura": capturas["PLENA"],
        },
        {
            "motivo": "ALEATORIA",
            "titulo": "Aleatoria",
            "descripcion": "Instante sorteado al iniciar la clase.",
            "captura": capturas["ALEATORIA"],
        },
        {
            "motivo": "CIERRE",
            "titulo": "Cierre",
            "descripcion": "Instante sorteado en el tramo final.",
            "captura": capturas["CIERRE"],
        },
    ]

    vista = {
        "titulo": "Visión Artificial",
        "seccion": "A",
        "aula": "Aula 3",
        "profesor": "Prof. Pérez",
        "fecha": hoy,
        "dia": DIAS_TEXTO[hoy.weekday()],
        "horario": "08:00–10:00",
        "estado": estado,
        "inicio_real": "08:01",
        "fin_real": "09:58" if estado == "FINALIZADA" else None,
        "motivo_fin": "Cierre por horario" if estado == "FINALIZADA" else "",
    }
    resumen = {
        "confirmados": len(presentes),
        "ausentes": len(ausentes),
        "revision": sum(1 for r in presentes if r.en_revision),
        "intrusos": len(desconocidos),
        "spoofing": len(suplantaciones),
        "otra_seccion": 0,
        "total_inscritos": len(presentes) + len(ausentes),
    }
    return {
        "vista": vista,
        "resumen": resumen,
        "presentes": presentes,
        "ausentes": ausentes,
        "desconocidos": desconocidos,
        "suplantaciones": suplantaciones,
        "capturas": capturas,
        "capturas_lista": capturas_lista,
        "registros": presentes + desconocidos + suplantaciones,
        "puede_gestionar": True,
        "es_demo": True,
    }


def contexto_demo_directorio():
    plantilla = [
        ("Jorge Medina", "UNC-2026-001", 15, 2),
        ("Kate Ruiz", "UNC-2026-002", 15, 2),
        ("Dani Paz", "UNC-2026-003", 15, 3),
        ("Fran López", "UNC-2026-004", 12, 5),
        ("Jesús Mora", "UNC-2026-005", 15, 8),
        ("José Rangel", "UNC-2026-006", 15, 9),
        ("Alexa Cedeño", "UNC-2026-007", 15, 12),
        ("Carlos Pérez", "UNC-2026-008", 15, 15),
        ("Kevin Silva", "UNC-2026-009", 15, 21),
        ("Valentina Ruiz", "VAL-2026-001", None, None),
    ]

    estudiantes = []
    for nombre, matricula, muestras, dias in plantilla:
        usuario = _usuario(nombre, matricula)
        if muestras is None:
            usuario.face_data = None
        else:
            usuario.face_data = SimpleNamespace(
                n_muestras=muestras,
                fecha=timezone.now() - timedelta(days=dias),
                updated_at=timezone.now() - timedelta(days=dias),
            )
        usuario.date_joined = timezone.now() - timedelta(days=40 + (dias or 0))
        estudiantes.append(usuario)

    con = sum(1 for e in estudiantes if e.face_data)
    return {
        "estudiantes": estudiantes,
        "con_biometria": con,
        "sin_biometria": len(estudiantes) - con,
        "es_demo": True,
    }
