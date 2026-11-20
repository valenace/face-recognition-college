#!/usr/bin/env python
"""Tarea 2 — capturas del panel web (Playwright + Chrome del sistema).

Requiere el servidor de desarrollo corriendo:

    venv/bin/python manage.py runserver

Uso (v2, device_scale_factor=2 para que el texto se lea al reducir):

    venv/bin/python experiments/unc/figuras_tesis/capturas_web.py \
        --sesion 106 --dsf 2 --elementos --ocultar-eliminar \
        --salida experiments/unc/figuras_tesis/salida_v2

La captura de /en-vivo/ puede usar una sesión real (escribe en ella) con
`--sesion-vivo <id>`; sin esa opción arranca en modo "Sin sesión (solo
visualizar)" y no escribe nada.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
VIDEO_POR_DEFECTO = "data/unc/salon/VID_20260907_102851_parte2_36s-fin.mp4"
SALIDA_POR_DEFECTO = Path(__file__).resolve().parent / "salida"
USUARIO = "admin"
CLAVE = "admin123"
ANCHO, ALTO = 1920, 1080


def ocultar_privado(page, ocultar_eliminar=False):
    """Oculta el usuario logueado y (opcional) el botón de eliminar sesión."""
    page.evaluate(
        """
        (ocultarEliminar) => {
            document.querySelectorAll('#sidebar .mb-6.px-2').forEach(e => {
                if (e.querySelector('.rounded-full')) e.style.display = 'none';
            });
            document.querySelectorAll('header div.items-end').forEach(e => e.style.display = 'none');
            document.querySelectorAll('header div.rounded-full').forEach(e => e.style.display = 'none');
            const nombres = ['admin', 'Administrador', 'Administrator', 'Administrador UNC'];
            document.querySelectorAll('span,p,h1,h2,h3').forEach(e => {
                if (e.children.length === 0 && nombres.includes(e.textContent.trim())) {
                    e.style.display = 'none';
                }
            });
            if (ocultarEliminar) {
                document.querySelectorAll('form[action*="/eliminar/"]')
                    .forEach(f => f.style.display = 'none');
            }
        }
        """,
        ocultar_eliminar,
    )


def _capturar_clip(page, ruta, caja, margen=10):
    if not caja:
        print(f"[AVISO] No se encontro el elemento para {ruta.name}")
        return
    clip = {
        "x": max(0, caja["x"] - margen),
        "y": max(0, caja["y"] - margen),
        "width": caja["width"] + 2 * margen,
        "height": caja["height"] + 2 * margen,
    }
    page.screenshot(path=str(ruta), clip=clip, full_page=True)
    print(f"[OK] {ruta.name} ({int(clip['width'])}x{int(clip['height'])} CSS)")


def _caja_directorio_tabla(page):
    return page.evaluate(
        """
        () => {
            const stat = [...document.querySelectorAll('p')]
                .find(p => p.textContent.trim().toLowerCase() === 'total registrados');
            const titulo = [...document.querySelectorAll('h3')]
                .find(h => h.textContent.trim().toLowerCase() === 'estudiantes registrados');
            if (!stat || !titulo) return null;
            const grid = stat.closest('div.glass-card').parentElement;
            const tabla = titulo.closest('div.glass-card');
            const a = grid.getBoundingClientRect();
            const b = tabla.getBoundingClientRect();
            const x = Math.min(a.x, b.x);
            const y = Math.min(a.y, b.y);
            return {
                x: x + window.scrollX,
                y: y + window.scrollY,
                width: Math.max(a.right, b.right) - x,
                height: Math.max(a.bottom, b.bottom) - y,
            };
        }
        """
    )


def _caja_tarjetas(page):
    return page.evaluate(
        """
        () => {
            const marca = [...document.querySelectorAll('p')]
                .find(p => p.textContent.trim().toLowerCase() === 'confirmados');
            if (!marca) return null;
            const grid = marca.closest('div.glass-card').parentElement;
            const r = grid.getBoundingClientRect();
            return {x: r.x + scrollX, y: r.y + scrollY, width: r.width, height: r.height};
        }
        """
    )


def _caja_revision(page):
    return page.evaluate(
        """
        () => {
            const titulo = [...document.querySelectorAll('h3')]
                .find(h => h.textContent.trim() === 'Asistencias por revisar');
            if (!titulo) return null;
            const card = titulo.closest('div.glass-card');
            const r = card.getBoundingClientRect();
            return {x: r.x + scrollX, y: r.y + scrollY, width: r.width, height: r.height};
        }
        """
    )


def _caja_registros(page, intrusos=3):
    return page.evaluate(
        """
        (intrusos) => {
            const titulo = [...document.querySelectorAll('h3')]
                .find(h => h.textContent.trim() === 'Registros');
            if (!titulo) return null;
            const card = titulo.closest('div.glass-card');
            const filas = [...card.querySelectorAll('tbody tr')];
            const intrusas = filas.filter(tr => tr.textContent.includes('Intruso'));
            const limite = intrusas[Math.min(intrusos, intrusas.length) - 1] || filas[filas.length - 1];
            if (!limite) return null;
            const a = card.getBoundingClientRect();
            const b = limite.getBoundingClientRect();
            return {
                x: a.x + scrollX,
                y: a.y + scrollY,
                width: a.width,
                height: b.bottom - a.top,
            };
        }
        """,
        intrusos,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sesion", type=int, required=True, help="ID de la sesión")
    parser.add_argument("--fuente", default=VIDEO_POR_DEFECTO)
    parser.add_argument("--salida", default=str(SALIDA_POR_DEFECTO))
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--dsf", type=int, default=1, help="device_scale_factor")
    parser.add_argument("--elementos", action="store_true",
                        help="Capturas por elemento (10r, 11r_*)")
    parser.add_argument("--ocultar-eliminar", action="store_true",
                        help="Oculta el boton 'Eliminar sesion'")
    parser.add_argument("--sesion-vivo", type=int, default=None,
                        help="Sesion a seleccionar en /en-vivo/ (escribe en ella)")
    parser.add_argument("--confirmados-min", type=int, default=1,
                        help="Esperar a que Confirmados >= N en el en-vivo")
    parser.add_argument("--limpiar-fuente", action="store_true",
                        help="Vacia el campo Fuente antes de la captura 12")
    parser.add_argument("--sin-vivo", action="store_true",
                        help="No repetir la captura en vivo (deja la existente)")
    parser.add_argument("--espera-max", type=int, default=300)
    args = parser.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    fuente = args.fuente

    with sync_playwright() as pw:
        navegador = pw.chromium.launch(channel="chrome", headless=True)
        contexto = navegador.new_context(
            viewport={"width": ANCHO, "height": ALTO},
            device_scale_factor=args.dsf,
        )
        page = contexto.new_page()

        # ── Login ───────────────────────────────────────────────────────────
        page.goto(args.base + "/login", wait_until="domcontentloaded")
        page.fill("input[name=username]", USUARIO)
        page.fill("input[name=password]", CLAVE)
        page.click("button[type=submit]")
        page.wait_for_url(lambda url: "/login" not in url, timeout=20000)
        page.wait_for_load_state("networkidle")

        # ── 10. Directorio ──────────────────────────────────────────────────
        page.goto(args.base + "/directorio/", wait_until="networkidle")
        ocultar_privado(page, args.ocultar_eliminar)
        page.wait_for_timeout(800)
        page.screenshot(path=str(salida / "10_directorio.png"), full_page=True)
        print("[OK] 10_directorio.png (pagina completa)")
        if args.elementos:
            _capturar_clip(
                page, salida / "10r_directorio_tabla.png", _caja_directorio_tabla(page)
            )

        # ── 11. Detalle de la sesión ────────────────────────────────────────
        page.goto(args.base + f"/sesiones/{args.sesion}/", wait_until="networkidle")
        ocultar_privado(page, args.ocultar_eliminar)
        page.wait_for_timeout(600)
        page.screenshot(path=str(salida / "11_sesion_detalle.png"), full_page=True)
        print("[OK] 11_sesion_detalle.png (pagina completa)")
        if args.elementos:
            _capturar_clip(page, salida / "11r_tarjetas.png", _caja_tarjetas(page))
            caja_revision = _caja_revision(page)
            if caja_revision:
                _capturar_clip(page, salida / "11r_revision.png", caja_revision)
            else:
                print("[AVISO] La sesion no tiene tabla 'Asistencias por revisar'")
            _capturar_clip(page, salida / "11r_registros.png", _caja_registros(page))

        # ── 12. En vivo con un cuadro anotado ───────────────────────────────
        if not args.sin_vivo:
            page.goto(args.base + "/en-vivo/", wait_until="domcontentloaded")
            ocultar_privado(page, args.ocultar_eliminar)
            if args.sesion_vivo:
                page.select_option("#sesion", str(args.sesion_vivo))
            else:
                page.select_option("#sesion", "")
            page.fill("#fuente", fuente)
            page.click("#btn-iniciar")
            page.wait_for_function(
                """(minimo) => {
                    const caras = parseInt(document.getElementById('m-caras').textContent || '0', 10);
                    const frames = parseInt(document.getElementById('m-frames').textContent || '0', 10);
                    const confirmados = parseInt(document.getElementById('m-confirmados').textContent || '0', 10);
                    const estado = document.getElementById('texto-estado').textContent;
                    return estado === 'Capturando' && caras > 0 && frames >= 200
                        && confirmados >= minimo;
                }""",
                arg=args.confirmados_min,
                timeout=args.espera_max * 1000,
            )
            page.wait_for_timeout(2500)
            if args.limpiar_fuente:
                page.fill("#fuente", "")
            page.screenshot(path=str(salida / "12_en_vivo.png"))
            print("[OK] 12_en_vivo.png")
            page.click("#btn-detener")
            page.wait_for_timeout(1500)
        contexto.close()
        navegador.close()
    print("[OK] Capturas terminadas en", salida)


if __name__ == "__main__":
    main()
