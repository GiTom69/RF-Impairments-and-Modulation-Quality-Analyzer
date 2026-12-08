import unittest

from fastapi.testclient import TestClient

from rf_analyzer.api.server import app
from rf_analyzer.engine import PipelineEngine


class TestPipelineEngine(unittest.TestCase):
    def test_default_chain_and_prefix_cache_hit(self) -> None:
        eng = PipelineEngine()
        state1 = eng.run()
        self.assertEqual(len(state1["chain"]), 4)
        self.assertEqual(len(state1["stages"]), 3)
        self.assertEqual(state1["errors"], [])
        # IQ Modulator is default viz enabled -> should have spectrum & constellation arrays
        mod_stage = state1["stages"][0]
        self.assertEqual(mod_stage["name"], "IQ Modulator")
        self.assertIn("freqs", mod_stage)
        self.assertIn("sym_i", mod_stage)
        self.assertEqual(mod_stage["metrics"]["ber"], 0.0)
        self.assertTrue(mod_stage["metrics"]["mer_is_inf"])

        # Second run with no changes should hit prefix cache and be super fast
        state2 = eng.run()
        self.assertEqual(state2["stages"][0]["metrics"]["ber"], 0.0)

    def test_add_reorder_param_and_remove_block(self) -> None:
        eng = PipelineEngine()
        ps_id = eng.add_block("pulse_shape")
        pa_id = eng.add_block("pa_nonlinearity_simple")
        eng.set_viz(ps_id, "spectrum", True)
        eng.set_param(pa_id, "pa_1dbcp_dbm", 5.0)
        eng.reorder_block(pa_id, 0)
        state = eng.run()
        types = [b["block_type"] for b in state["chain"]]
        self.assertEqual(
            types,
            ["bit_source", "iq_modulator", "pa_nonlinearity_simple", "pulse_shape", "channel_awgn", "adc_quantizer"],
        )
        eng.remove_block(pa_id)
        state_after = eng.run()
        self.assertEqual(len(state_after["chain"]), 5)


class TestFastAPIWebSocket(unittest.TestCase):
    def test_rest_and_websocket_roundtrip(self) -> None:
        client = TestClient(app)
        r = client.get("/api/registry")
        self.assertEqual(r.status_code, 200)
        block_types = {b["block_type"] for b in r.json()["blocks"]}
        self.assertIn("pulse_shape", block_types)
        self.assertIn("matched_filter", block_types)
        self.assertIn("phase_noise_advanced", block_types)
        self.assertIn("pa_nonlinearity_advanced", block_types)
        self.assertIn("noise_figure", block_types)

        with client.websocket_connect("/ws/pipeline") as ws:
            init_msg = ws.receive_json()
            self.assertEqual(init_msg["type"], "init")
            self.assertIn("registry", init_msg)
            self.assertEqual(len(init_msg["chain"]), 4)

            ws.send_json({"action": "add_block", "block_type": "pa_nonlinearity_simple"})
            upd = ws.receive_json()
            self.assertEqual(upd["type"], "pipeline_state")
            self.assertEqual(len(upd["chain"]), 5)
            pa_id = upd["selected_block_id"]

            ws.send_json({"action": "set_param", "instance_id": pa_id, "name": "pa_1dbcp_dbm", "value": -2.0})
            upd2 = ws.receive_json()
            self.assertEqual(upd2["errors"], [])
            self.assertLess(upd2["compute_ms"], 500.0)


if __name__ == "__main__":
    unittest.main()
