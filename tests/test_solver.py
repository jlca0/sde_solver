"""Pruebas unitarias para el módulo C++ `sde` (`cpp/solver.hpp` y `cpp/main.cpp`)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_DIRECTORIO_ACTUAL = Path(__file__).resolve().parent
if str(_DIRECTORIO_ACTUAL) not in sys.path:
    sys.path.insert(0, str(_DIRECTORIO_ACTUAL))

import sde  # noqa: E402


class PruebasCaminoBrowniano(unittest.TestCase):
    """Pruebas sobre la generación de trayectorias del proceso de Wiener `BrownianPath`."""

    def test_dimension_valor_inicial_y_replicabilidad(self) -> None:
        """Comprueba longitud, condición inicial W_0=0 y determinismo por semilla."""
        horizonte = 2.0
        pasos = 100
        camino_1 = sde.BrownianPath(horizonte, pasos, 42)
        camino_2 = sde.BrownianPath(horizonte, pasos, 42)
        camino_3 = sde.BrownianPath(horizonte, pasos, 43)

        self.assertEqual(len(camino_1.camino), pasos + 1)
        self.assertEqual(camino_1.camino[0], 0.0)
        np.testing.assert_allclose(camino_1.camino, camino_2.camino, rtol=0.0, atol=0.0)
        self.assertFalse(np.allclose(camino_1.camino, camino_3.camino))

    def test_distribucion_incrementos_y_variacion_cuadratica(self) -> None:
        """Verifica media nula, varianza T en el extremo y variación cuadrática media."""
        horizonte = 1.5
        pasos = 300
        dt = horizonte / pasos
        n_caminos = 800

        terminales = np.empty(n_caminos, dtype=float)
        variaciones_cuad = np.empty(n_caminos, dtype=float)
        for k in range(n_caminos):
            w = np.asarray(sde.BrownianPath(horizonte, pasos, k).camino, dtype=float)
            dw = np.diff(w)
            terminales[k] = w[-1]
            variaciones_cuad[k] = np.sum(dw ** 2)

        error_estandar = math.sqrt(horizonte / n_caminos)
        self.assertLess(abs(np.mean(terminales)), 4.0 * error_estandar)
        self.assertAlmostEqual(float(np.var(terminales, ddof=1)), horizonte, delta=0.15 * horizonte)

        self.assertAlmostEqual(float(np.mean(variaciones_cuad)), horizonte, delta=0.05 * horizonte)
        self.assertAlmostEqual(float(np.mean(variaciones_cuad) / pasos), dt, delta=0.05 * dt)


class PruebasPuenteBrowniano(unittest.TestCase):
    """Pruebas sobre la clase `BrownianBridge` del solver C++."""

    def test_extremos_y_formula_puente(self) -> None:
        """Comprueba que B_0 = B_T = 0 y B_t = W_t - (t/T)*W_T en todos los nodos."""
        horizonte = 3.0
        pasos = 60
        camino_w = sde.BrownianPath(horizonte, pasos, 17)
        puente_b = sde.BrownianBridge(horizonte, camino_w)

        w = np.asarray(camino_w.camino, dtype=float)
        b = np.asarray(puente_b.camino, dtype=float)
        t = np.linspace(0.0, horizonte, pasos + 1)

        self.assertEqual(len(b), pasos + 1)
        self.assertAlmostEqual(b[0], 0.0, places=14)
        self.assertAlmostEqual(b[-1], 0.0, places=12)
        np.testing.assert_allclose(b, w - (t / horizonte) * w[-1], rtol=1e-13, atol=1e-13)

    def test_varianza_punto_medio(self) -> None:
        """Verifica que la varianza en t = T/2 coincida con el valor teórico T/4."""
        horizonte = 2.0
        pasos = 100
        n_caminos = 1000
        indice_medio = pasos // 2

        valores_medios = np.empty(n_caminos, dtype=float)
        for k in range(n_caminos):
            camino_w = sde.BrownianPath(horizonte, pasos, 1000 + k)
            puente_b = sde.BrownianBridge(horizonte, camino_w)
            valores_medios[k] = puente_b.camino[indice_medio]

        varianza_teorica = horizonte / 4.0
        self.assertLess(abs(np.mean(valores_medios)), 4.0 * math.sqrt(varianza_teorica / n_caminos))
        self.assertAlmostEqual(
            float(np.var(valores_medios, ddof=1)), varianza_teorica, delta=0.15 * varianza_teorica
        )


class PruebasCaminoGeometricoExacto(unittest.TestCase):
    """Pruebas sobre la solución exacta del MBG `ExactGeomPath`."""

    def test_formula_exacta_y_volatilidad_nula(self) -> None:
        """Valida coincidencia exacta con la fórmula cerrada del MBG y el caso sigma=0."""
        x0 = 100.0
        horizonte = 1.5
        mu = 0.25
        sigma = 0.4
        pasos = 150

        camino_w = sde.BrownianPath(horizonte, pasos, 7)
        w = np.asarray(camino_w.camino, dtype=float)
        t = np.linspace(0.0, horizonte, pasos + 1)

        mbg = sde.ExactGeomPath(x0, horizonte, mu, sigma, camino_w)
        trayectoria = np.asarray(mbg.get_trayectoria(), dtype=float)

        esperado = x0 * np.exp((mu - 0.5 * sigma * sigma) * t + sigma * w)
        self.assertEqual(len(trayectoria), pasos + 1)
        self.assertEqual(trayectoria[0], x0)
        self.assertTrue(np.all(trayectoria > 0.0))
        np.testing.assert_allclose(trayectoria, esperado, rtol=1e-12, atol=1e-12)

        mbg_det = sde.ExactGeomPath(x0, horizonte, mu, 0.0, camino_w)
        np.testing.assert_allclose(mbg_det.get_trayectoria(), x0 * np.exp(mu * t), rtol=1e-12)

    def test_esperanza_terminal_mbg(self) -> None:
        """Verifica que la media muestral terminal coincida con X0 * exp(mu * T)."""
        x0 = 50.0
        horizonte = 1.0
        mu = 0.20
        sigma = 0.30
        pasos = 50
        n_caminos = 1500

        finales = np.empty(n_caminos, dtype=float)
        for k in range(n_caminos):
            camino_w = sde.BrownianPath(horizonte, pasos, 5000 + k)
            finales[k] = sde.ExactGeomPath(x0, horizonte, mu, sigma, camino_w).get_trayectoria()[-1]

        media_teorica = x0 * math.exp(mu * horizonte)
        varianza_teorica = (
            (x0 ** 2) * math.exp(2.0 * mu * horizonte) * (math.exp((sigma ** 2) * horizonte) - 1.0)
        )
        error_estandar = math.sqrt(varianza_teorica / n_caminos)
        self.assertLess(abs(float(np.mean(finales)) - media_teorica), 4.0 * error_estandar)


class PruebasEulerMaruyama(unittest.TestCase):
    """Pruebas sobre el integrador numérico `EulerMaruyama`."""

    def test_formula_paso_a_paso(self) -> None:
        """Compara cada iteración de `EulerMaruyama` frente a una referencia explícita."""
        x0 = 10.0
        horizonte = 1.0
        pasos = 40
        dt = horizonte / pasos
        camino_w = sde.BrownianPath(horizonte, pasos, 99)
        w = np.asarray(camino_w.camino, dtype=float)

        def funcion_mu(t: float, x: float) -> float:
            """Deriva de prueba dependiente del tiempo y el estado."""
            return 0.5 * x - 0.2 * t

        def funcion_sigma(t: float, x: float) -> float:
            """Difusión de prueba afín en el estado."""
            return 0.3 * x + 1.0

        solver_em = sde.EulerMaruyama(pasos)
        solver_em.solve(x0, horizonte, funcion_mu, funcion_sigma, camino_w)
        trayectoria = np.asarray(solver_em.get_trayectoria(), dtype=float)

        referencia = np.empty(pasos + 1, dtype=float)
        referencia[0] = x0
        for i in range(pasos):
            t_i = i * dt
            dw = w[i + 1] - w[i]
            referencia[i + 1] = (
                referencia[i]
                + funcion_mu(t_i, referencia[i]) * dt
                + funcion_sigma(t_i, referencia[i]) * dw
            )

        np.testing.assert_allclose(trayectoria, referencia, rtol=1e-13, atol=1e-13)

    def test_submuestreo_malla_gruesa(self) -> None:
        """Verifica el refinamiento inverso usando una máscara entera sobre `BrownianPath`."""
        x0 = 100.0
        horizonte = 1.0
        pasos_finos = 100
        pasos_gruesos = 25
        salto = pasos_finos // pasos_gruesos
        dt = horizonte / pasos_gruesos

        camino_w = sde.BrownianPath(horizonte, pasos_finos, 12)
        w = np.asarray(camino_w.camino, dtype=float)

        def funcion_mu(_t: float, x: float) -> float:
            """Deriva lineal homogénea."""
            return 0.1 * x

        def funcion_sigma(_t: float, x: float) -> float:
            """Difusión proporcional al estado."""
            return 0.2 * x

        solver_em = sde.EulerMaruyama(pasos_gruesos)
        solver_em.solve(x0, horizonte, funcion_mu, funcion_sigma, camino_w)
        trayectoria = np.asarray(solver_em.get_trayectoria(), dtype=float)

        self.assertEqual(len(trayectoria), pasos_gruesos + 1)
        referencia = np.empty(pasos_gruesos + 1, dtype=float)
        referencia[0] = x0
        for i in range(pasos_gruesos):
            dw = w[(i + 1) * salto] - w[i * salto]
            referencia[i + 1] = referencia[i] + 0.1 * referencia[i] * dt + 0.2 * referencia[i] * dw
        np.testing.assert_allclose(trayectoria, referencia, rtol=1e-13, atol=1e-13)

    def test_pasos_no_multiplos_lanza_error(self) -> None:
        """Comprueba que se lance `RuntimeError` si la malla browniana no es múltiplo."""
        camino_w = sde.BrownianPath(1.0, 100, 1)
        solver_em = sde.EulerMaruyama(30)
        with self.assertRaises(RuntimeError):
            solver_em.solve(10.0, 1.0, lambda _t, _x: 0.0, lambda _t, _x: 1.0, camino_w)

    def test_orden_convergencia_fuerte_un_medio(self) -> None:
        """Verifica empíricamente el orden fuerte ~0.5 de Euler-Maruyama sobre MBG."""
        x0, horizonte, mu_val, sigma_val = 100.0, 1.0, 0.5, 0.5
        n_caminos = 1500
        pasos_finos = 400
        caminos = [sde.BrownianPath(horizonte, pasos_finos, k) for k in range(n_caminos)]
        exactos_finales = np.array(
            [
                sde.ExactGeomPath(x0, horizonte, mu_val, sigma_val, bp).get_trayectoria()[-1]
                for bp in caminos
            ]
        )

        def funcion_mu(_t: float, x: float) -> float:
            """Deriva del MBG."""
            return mu_val * x

        def funcion_sigma(_t: float, x: float) -> float:
            """Volatilidad del MBG."""
            return sigma_val * x

        errores = []
        for pasos in (50, 100, 200, 400):
            error_acum = 0.0
            for k, bp in enumerate(caminos):
                solver_em = sde.EulerMaruyama(pasos)
                solver_em.solve(x0, horizonte, funcion_mu, funcion_sigma, bp)
                error_acum += abs(solver_em.get_trayectoria()[-1] - exactos_finales[k])
            errores.append(error_acum / n_caminos)

        ordenes = [math.log(errores[i] / errores[i + 1]) / math.log(2.0) for i in range(len(errores) - 1)]
        orden_medio = sum(ordenes) / len(ordenes)
        self.assertGreater(orden_medio, 0.40)
        self.assertLess(orden_medio, 0.65)


class PruebasMilstein(unittest.TestCase):
    """Pruebas sobre el integrador numérico de orden superior `Milstein`."""

    def test_formula_paso_a_paso_y_equivalencia_ruido_aditivo(self) -> None:
        """Valida la iteración de Milstein y su equivalencia con Euler-Maruyama si sigma_x=0."""
        x0 = 25.0
        horizonte = 1.0
        pasos = 50
        dt = horizonte / pasos
        camino_w = sde.BrownianPath(horizonte, pasos, 21)
        w = np.asarray(camino_w.camino, dtype=float)

        def funcion_mu(_t: float, x: float) -> float:
            """Deriva lineal de prueba."""
            return 0.3 * x

        def funcion_sigma(_t: float, x: float) -> float:
            """Difusión lineal de prueba."""
            return 0.4 * x

        def funcion_sigma_x(_t: float, _x: float) -> float:
            """Derivada espacial de la difusión."""
            return 0.4

        solver_ms = sde.Milstein(pasos)
        solver_ms.solve(x0, horizonte, funcion_mu, funcion_sigma, funcion_sigma_x, camino_w)
        trayectoria = np.asarray(solver_ms.get_trayectoria(), dtype=float)

        referencia = np.empty(pasos + 1, dtype=float)
        referencia[0] = x0
        for i in range(pasos):
            t_i = i * dt
            dw = w[i + 1] - w[i]
            s = funcion_sigma(t_i, referencia[i])
            sx = funcion_sigma_x(t_i, referencia[i])
            referencia[i + 1] = (
                referencia[i]
                + funcion_mu(t_i, referencia[i]) * dt
                + s * dw
                + 0.5 * s * sx * (dw * dw - dt)
            )
        np.testing.assert_allclose(trayectoria, referencia, rtol=1e-13, atol=1e-13)

        # Cuando sigma_x == 0 (ruido aditivo), Milstein debe coincidir con Euler-Maruyama.
        solver_em = sde.EulerMaruyama(pasos)
        solver_em.solve(x0, horizonte, lambda t, _x: -2.0 + 0.1 * t, lambda _t, _x: 3.5, camino_w)
        solver_ms_ad = sde.Milstein(pasos)
        solver_ms_ad.solve(
            x0, horizonte, lambda t, _x: -2.0 + 0.1 * t, lambda _t, _x: 3.5, lambda _t, _x: 0.0, camino_w
        )
        np.testing.assert_allclose(
            solver_ms_ad.get_trayectoria(), solver_em.get_trayectoria(), rtol=1e-14, atol=1e-14
        )

    def test_pasos_no_multiplos_lanza_error(self) -> None:
        """Comprueba que se lance `RuntimeError` si la malla browniana no es múltiplo."""
        camino_w = sde.BrownianPath(1.0, 100, 1)
        solver_ms = sde.Milstein(30)
        with self.assertRaises(RuntimeError):
            solver_ms.solve(
                10.0, 1.0, lambda _t, _x: 0.0, lambda _t, _x: 1.0, lambda _t, _x: 0.0, camino_w
            )

    def test_orden_convergencia_fuerte_uno_y_mejora_sobre_euler(self) -> None:
        """Verifica empíricamente orden fuerte ~1.0 y menor error que Euler-Maruyama."""
        x0, horizonte, mu_val, sigma_val = 100.0, 1.0, 0.5, 0.5
        n_caminos = 1500
        pasos_finos = 400
        caminos = [sde.BrownianPath(horizonte, pasos_finos, 10000 + k) for k in range(n_caminos)]
        exactos_finales = np.array(
            [
                sde.ExactGeomPath(x0, horizonte, mu_val, sigma_val, bp).get_trayectoria()[-1]
                for bp in caminos
            ]
        )

        def funcion_mu(_t: float, x: float) -> float:
            """Deriva del MBG."""
            return mu_val * x

        def funcion_sigma(_t: float, x: float) -> float:
            """Volatilidad del MBG."""
            return sigma_val * x

        def funcion_sigma_x(_t: float, _x: float) -> float:
            """Derivada espacial de la volatilidad del MBG."""
            return sigma_val

        errores_ms = []
        errores_em = []
        for pasos in (50, 100, 200, 400):
            err_ms = 0.0
            err_em = 0.0
            for k, bp in enumerate(caminos):
                solver_ms = sde.Milstein(pasos)
                solver_ms.solve(x0, horizonte, funcion_mu, funcion_sigma, funcion_sigma_x, bp)
                err_ms += abs(solver_ms.get_trayectoria()[-1] - exactos_finales[k])

                solver_em = sde.EulerMaruyama(pasos)
                solver_em.solve(x0, horizonte, funcion_mu, funcion_sigma, bp)
                err_em += abs(solver_em.get_trayectoria()[-1] - exactos_finales[k])
            errores_ms.append(err_ms / n_caminos)
            errores_em.append(err_em / n_caminos)

        ordenes = [
            math.log(errores_ms[i] / errores_ms[i + 1]) / math.log(2.0)
            for i in range(len(errores_ms) - 1)
        ]
        orden_medio = sum(ordenes) / len(ordenes)
        self.assertGreater(orden_medio, 0.85)
        self.assertLess(orden_medio, 1.15)
        self.assertLess(errores_ms[-1], errores_em[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
