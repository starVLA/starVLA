import ast
import inspect
import unittest
from pathlib import Path

import numpy as np

from examples.simBenchmarks.LIBERO.eval_files.model2libero_interface import ModelClient

EVAL_CALVIN = Path(__file__).resolve().parents[1] / "examples/simBenchmarks/calvin/eval_files/eval_calvin.py"


def _load_calvin_policy_client(model_client):
    """Build ``CalvinPolicyClient`` from eval_calvin.py alone; the module itself imports the CALVIN simulator."""
    tree = ast.parse(EVAL_CALVIN.read_text())
    class_def = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "CalvinPolicyClient")
    namespace = {"ModelClient": model_client, "np": np}  # np: method annotations
    exec(compile(ast.Module(body=[class_def], type_ignores=[]), str(EVAL_CALVIN), "exec"), namespace)
    return namespace["CalvinPolicyClient"]


class CalvinPolicyClientTest(unittest.TestCase):
    def _construct(self, **kwargs):
        signature = inspect.signature(ModelClient.__init__)
        calls = []

        def model_client(*args, **client_kwargs):
            signature.bind(None, *args, **client_kwargs)  # TypeError on an argument ModelClient does not accept
            calls.append(client_kwargs)
            return object()

        _load_calvin_policy_client(model_client)(**kwargs)
        return calls

    def test_model_client_arguments_match_its_signature(self):
        calls = self._construct(
            host="127.0.0.1",
            port=8000,
            resize_size=224,
            pretrained_path="/ckpt/checkpoints/steps_30000_pytorch_model.pt",
            unnorm_key="franka",
        )

        self.assertEqual(calls, [{"host": "127.0.0.1", "port": 8000, "image_size": [224, 224], "unnorm_key": "franka"}])

    def test_empty_unnorm_key_is_sent_as_none(self):
        calls = self._construct(host="127.0.0.1", port=8000)

        self.assertIsNone(calls[0]["unnorm_key"])


if __name__ == "__main__":
    unittest.main()
