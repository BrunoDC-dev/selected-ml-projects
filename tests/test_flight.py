"""Exercise timing, causal attention, activation, saturation and paired evaluation."""

import unittest
from itertools import product

import numpy as np
import torch

from flight.actors import AssistanceActor, CorrectionActor
from flight.alarm import (
    ACTIVAR,
    CASILLEROS,
    ESPERAR,
    actualizar_q,
    casillero,
    elegir_accion,
    escalones,
    escalones_de_casillero,
)
from flight.demo import toy_selector
from flight.metrics import matched_means, maximum_drop_cm
from flight.selector import decidir_inicio
from flight.thrust import conservar_total, extra_request, scale_commands
from flight.transformer import VentanaTransformer, indices_ventana


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_readings_span_200_ms_and_include_the_latest(self):
        indices = indices_ventana(200, 4)
        self.assertEqual(indices.tolist(), [-81, -81, -54, -54, -28, -28, -1, -1])
        self.assertEqual(len(set(indices)), 4)

    @torch.no_grad()
    def test_future_reading_cannot_change_past_states(self):
        model = VentanaTransformer().eval()
        frames = torch.randn(2, 4, 21)

        def encode(x):
            seq = model.entrada(x) + model.posiciones
            return model.bloque(seq, src_mask=model.mascara)

        original = encode(frames)
        packed = frames.repeat_interleave(2, dim=1).flatten(1)
        torch.testing.assert_close(model(packed), original[:, -1])
        frames[:, -1, 0] += 100
        changed = encode(frames)
        torch.testing.assert_close(changed[:, :3], original[:, :3])
        self.assertFalse(torch.allclose(changed[:, -1], original[:, -1]))

    def test_actions_are_bounded_scalars(self):
        for model, width in [(CorrectionActor(), 168), (AssistanceActor(), 16)]:
            values = model.eval()(torch.randn(5, width))
            self.assertEqual(values.shape, (5, 1))
            self.assertTrue((values.abs() <= 1).all())

    def test_all_400_table_states_are_reachable(self):
        states = set()
        for obs in product(
            [0, 0.25, 0.5, 0.75, 1],
            [0, 0.05, 0.12, 0.25],
            [0, 0.2, 0.4, 0.7],
            [0, 0.6, 1.5, 3, 5],
        ):
            idx = casillero(obs)
            self.assertEqual(escalones_de_casillero(idx), escalones(obs))
            states.add(idx)
        self.assertEqual(states, set(range(400)))
        self.assertEqual(CASILLEROS, 400)
        self.assertEqual(escalones([0.25, 0.03, 0.10, 0.5]), [1, 0, 0, 0])

    def test_alarm_waits_on_ties_and_bootstraps_only_when_nonterminal(self):
        q = np.zeros((CASILLEROS, 2))
        self.assertEqual(elegir_accion(q, 0), ESPERAR)
        actualizar_q(q, 1, ACTIVAR, 2.0, None, True, 1, 0.5)
        self.assertEqual(elegir_accion(q, 1), ACTIVAR)
        change = actualizar_q(q, 0, ESPERAR, 0.0, 1, False, 1, 0.5)
        self.assertEqual(change, 1.0)

    def test_selector_and_timeout_require_a_live_opportunity(self):
        def delayed(_):
            return -1.0

        self.assertEqual(
            decidir_inicio([(280, None)], delayed, paso_limite=300), (-1, None)
        )
        steps = [(280, None), (300, None)]
        self.assertEqual(
            decidir_inicio(steps, delayed, paso_limite=300), (300, "timeout")
        )
        self.assertEqual(
            decidir_inicio(steps, lambda _: 1.0, paso_limite=300), (280, "selector")
        )
        with self.assertRaises(ValueError):
            decidir_inicio(steps, lambda _: float("nan"))

    def test_example_selector_reads_elapsed_seconds(self):
        times = [(t, np.r_[np.zeros(15), t / 1000]) for t in range(0, 301, 20)]
        self.assertEqual(
            decidir_inicio(times, toy_selector(), paso_limite=300), (100, "selector")
        )

    def test_proportional_scaling_and_saturation(self):
        base = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(scale_commands(base, 1), base * 1.15)
        np.testing.assert_allclose(scale_commands([6, 6, 6, 6], 1), np.full(4, 6))
        np.testing.assert_allclose(scale_commands([0, 0, 0, 0], -1), np.zeros(4))

    def test_extra_thrust_is_capped_across_all_four_rotors(self):
        self.assertEqual(extra_request(-10, -2, 1), 3)
        self.assertEqual(extra_request(0.5, 1, -1), 0)
        corrected = np.array([6.0, 5.75, 2.0, 2.0])
        output = conservar_total(corrected, corrected.sum() + 3.0)
        np.testing.assert_allclose(output, [6, 6, 3.375, 3.375])
        np.testing.assert_allclose(conservar_total([5.9] * 4, 26.6), [6] * 4)


class EvaluationTests(unittest.TestCase):
    def test_five_seconds_include_both_endpoints(self):
        trace = [5.0, 3.0, 3.1, 3.0, 3.0, 2.8, 2.5, 1.2]
        self.assertAlmostEqual(maximum_drop_cm(trace, 1, hz=1), 50)
        self.assertIsNone(maximum_drop_cm(trace[:6], 1, hz=1))
        self.assertEqual(maximum_drop_cm([2, 3, 4, 5, 6, 7], 0, hz=1), 0)

    def test_match_all_variants_before_displaying_selected_means(self):
        values = {
            "A": {1: 50, 2: 95, 3: 60},
            "B": {3: 40, 2: 90, 1: 42},
            "C": {1: 48, 2: None, 3: 42},
        }
        n, avg = matched_means(values)
        self.assertEqual(n, 2)
        self.assertEqual(avg, {"A": 55, "B": 41, "C": 45})
        with self.assertRaises(ValueError):
            matched_means({"A": {1: 20}, "B": {2: 40}})
        with self.assertRaises(ValueError):
            matched_means({"A": {1: float("nan")}})
