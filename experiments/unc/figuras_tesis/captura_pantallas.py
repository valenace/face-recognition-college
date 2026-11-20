#!/usr/bin/env python
"""Capturas del prototipo para la tesis.

Requiere el servidor de desarrollo corriendo:

    venv/bin/python manage.py runserver

Uso:

    venv/bin/python experiments/unc/figuras_tesis/captura_pantallas.py \
        --sesion 107 --dsf 2 \
        --salida experiments/unc/figuras_tesis/salida_pantallas

Las versiones sin difuminar se guardan en ``originales/`` (ignorada por git);
las versiones con nombres y matrículas difuminados quedan en la carpeta de
salida. No se envía ningún formulario: el modal de registro solo se abre.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

from capturas_web import ocultar_privado

BASE = "http://127.0.0.1:8000"
USUARIO = "admin"
CLAVE = "admin123"
ANCHO, ALTO = 1920, 1080

ESTILO_PRIVACIDAD = """
#presentes td:nth-child(1),
#presentes td:nth-child(2),
#ausentes p.text-sm.font-semibold,
#ausentes p.font-mono,
#desconocidos .font-semibold,
#suplantacion .font-semibold {
    filter: blur(11px) !important;
}
"""

SECCIONES = [
    ("11r_presentes.png", "#presentes"),
    ("11r_ausentes.png", "#ausentes"),
    ("11r_suplantacion.png", "#suplantacion"),
    ("11r_desconocidos.png", "#desconocidos"),
]


def _capturas_salon(page):
    titulo = page.get_by_role("heading", name="Capturas del salón", exact=True)
    return titulo.locator("xpath=ancestor::div[contains(@class, 'glass-card')][1]")


def _aplicar_privacidad(page):
    page.evaluate(
        """(css) => {
            const previo = document.getElementById('privacidad-pantallas');
            if (previo) previo.remove();
            const estilo = document.createElement('style');
            estilo.id = 'privacidad-pantallas';
            estilo.textContent = css;
            document.head.appendChild(estilo);
        }""",
        ESTILO_PRIVACIDAD,
    )
    page.wait_for_timeout(400)


def _quitar_privacidad(page):
    page.evaluate(
        """() => {
            const previo = document.getElementById('privacidad-pantallas');
            if (previo) previo.remove();
        }"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", type=int, required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--dsf", type=int, default=2)
    parser.add_argument(
        "--salida",
        default=str(Path(__file__).resolve().parent / "salida_pantallas"),
    )
    args = parser.parse_args()

    salida = Path(args.salida)
    originales = salida / "originales"
    originales.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        navegador = pw.chromium.launch(channel="chrome", headless=True)
        contexto = navegador.new_context(
            viewport={"width": ANCHO, "height": ALTO},
            device_scale_factor=args.dsf,
        )
        page = contexto.new_page()

        # ── Login ──────────────────────────────────────────────────
        page.goto(args.base + "/login", wait_until="domcontentloaded")
        page.fill("input[name=username]", USUARIO)
        page.fill("input[name=password]", CLAVE)
        page.click("button[type=submit]")
        page.wait_for_url(lambda url: "/login" not in url, timeout=20000)
        page.wait_for_load_state("networkidle")

        # ── Tarea 1: detalle de la sesión ──────────────────────────
        page.goto(
            args.base + f"/sesiones/{args.sesion}/", wait_until="networkidle"
        )
        ocultar_privado(page, True)
        page.wait_for_timeout(800)

        # Originales (sin difuminar)
        page.screenshot(
            path=str(originales / "11_sesion_detalle.png"), full_page=True
        )
        _capturas_salon(page).screenshot(
            path=str(originales / "11r_capturas.png")
        )
        for nombre, selector in SECCIONES:
            page.locator(selector).screenshot(path=str(originales / nombre))

        # Versión de entrega: nombres y matrículas difuminados.
        _aplicar_privacidad(page)
        page.screenshot(path=str(salida / "11_sesion_detalle.png"), full_page=True)
        _capturas_salon(page).screenshot(path=str(salida / "11r_capturas.png"))
        for nombre, selector in SECCIONES:
            page.locator(selector).screenshot(path=str(salida / nombre))
        _quitar_privacidad(page)

        # ── Tarea 2: modal de Nuevo Registro (sin enviar) ──────────
        page.goto(args.base + "/directorio/", wait_until="networkidle")
        ocultar_privado(page, True)
        page.click("#btn-abrir-modal")
        page.wait_for_selector("#modal-content", state="visible", timeout=10000)
        page.wait_for_timeout(500)
        modal = page.locator("#modal-content")
        modal.screenshot(path=str(originales / "20_nuevo_registro.png"))
        modal.screenshot(path=str(salida / "20_nuevo_registro.png"))

        contexto.close()
        navegador.close()

    print(f"[OK] Capturas en {salida}")
    print(f"[OK] Originales en {originales}")


if __name__ == "__main__":
    main()
