import tempfile
import unittest
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from token_routing.compatibility import resolve_annotation_path
from token_routing.model.language_model.token_routing import (
    TokenRoutingConfig,
    TokenRoutingForSegmentation,
)


class PaperIdentityTests(unittest.TestCase):
    def test_config_and_automodel_roundtrip_preserve_paper_identity(self):
        config = TokenRoutingConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            partial_rotary_factor=0.5,
            model_type="archived_multimodal",
            architectures=["ArchivedSegmentationModel"],
        )
        model = AutoModelForCausalLM.from_config(config)
        self.assertIsInstance(model, TokenRoutingForSegmentation)
        self.assertEqual(config.to_dict()["model_type"], "token_routing")
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored_config = AutoConfig.from_pretrained(directory)
            self.assertEqual(
                restored_config.architectures, ["TokenRoutingForSegmentation"]
            )
            restored = AutoModelForCausalLM.from_pretrained(directory)
        self.assertEqual(set(model.state_dict()), set(restored.state_dict()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key])

    def test_explicit_annotation_path_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.json"
            path.write_text("[]")
            self.assertEqual(resolve_annotation_path(path), path)


if __name__ == "__main__":
    unittest.main()
