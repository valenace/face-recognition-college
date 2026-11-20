from types import SimpleNamespace

import numpy as np
import pytest


def _decisiones(confirmados):
    filas = [
        {
            "nombre": f"persona_{i}",
            "estado": "CONFIRMADO",
            "bbox": [10 + i * 50, 10, 40 + i * 50, 50],
        }
        for i in range(confirmados)
    ]
    filas.append({"nombre": "Desconocido", "estado": "DESCONOCIDO", "bbox": [0, 0, 5, 5]})
    return filas


@pytest.mark.unit
class TestProgramadorCapturas:
    def test_ventanas_dentro_de_rango(self):
        from core.capturas_sesion import ProgramadorCapturas

        programador = ProgramadorCapturas(None, duracion_segundos=100, semilla="abc")
        assert 0.25 <= programador.ventanas["ALEATORIA"][1] <= 0.75
        assert 0.80 <= programador.ventanas["CIERRE"][1] <= 1.0
        assert programador.duracion == 100

    def test_misma_semilla_mismo_sorteo(self):
        from core.capturas_sesion import ProgramadorCapturas

        a = ProgramadorCapturas(None, duracion_segundos=100, semilla="abc")
        b = ProgramadorCapturas(None, duracion_segundos=100, semilla="abc")
        assert a.ventanas == b.ventanas

    def test_emite_las_tres_capturas(self):
        from core.capturas_sesion import ProgramadorCapturas

        programador = ProgramadorCapturas(None, duracion_segundos=100, semilla="abc")
        guardadas = []
        frame = np.zeros((80, 80, 3), dtype=np.uint8)

        for segundo in range(0, 101):
            decisiones = _decisiones(3 if segundo == 40 else 1)
            programador.evaluar(
                frame, decisiones, segundo,
                guardar=lambda motivo, *_: guardadas.append(motivo),
            )

        assert "PLENA" in guardadas
        assert guardadas.count("ALEATORIA") == 1
        assert guardadas.count("CIERRE") == 1
        assert guardadas.count("PLENA") >= 2  # el máximo de confirmados se actualiza

    def test_finalizar_completa_las_que_faltan(self):
        from core.capturas_sesion import ProgramadorCapturas

        programador = ProgramadorCapturas(None, duracion_segundos=100, semilla="abc")
        guardadas = []
        frame = np.zeros((80, 80, 3), dtype=np.uint8)

        programador.evaluar(
            frame, _decisiones(1), 0,
            guardar=lambda motivo, *_: guardadas.append(motivo),
        )
        programador.finalizar(
            frame, _decisiones(1),
            guardar=lambda motivo, *_: guardadas.append(motivo),
        )

        assert set(guardadas) == {"PLENA", "ALEATORIA", "CIERRE"}
