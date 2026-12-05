import importlib.util
import unittest
from pathlib import Path
import torch
from transformers import PhiConfig
from transformers.models.phi.modeling_phi import PhiModel as StockPhiModel

spec = importlib.util.spec_from_file_location(
    "routing_phi",
    Path(__file__).resolve().parents[1]
    / "token_routing/model/language_model/modeling_phi.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RoutingTests(unittest.TestCase):

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.config = PhiConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            partial_rotary_factor=0.5,
            resid_pdrop=0,
            embd_pdrop=0,
            attention_dropout=0,
        )
        self.config.mask_start_layer = 2
        self.config.num_proxies = 2
        self.config.proxy_projection_dim = 8
        self.config.routing_hidden_dim = 16
        self.config._attn_implementation = "eager"

    def inputs(self):
        states = torch.randn(2, 12, 32, requires_grad=True)
        mask = torch.zeros(2, 12, dtype=torch.bool)
        mask[0, 8:10] = True
        mask[1, 9:11] = True
        image = torch.zeros_like(mask)
        image[0, 1:7] = True
        image[1, 2:8] = True
        return (states, mask, image)

    def test_plain_language_matches_upstream(self):
        ours = module.PhiModel(self.config).eval()
        stock = StockPhiModel(self.config).eval()
        stock.load_state_dict(
            {k: v for (k, v) in ours.state_dict().items() if ".img_mlp." not in k},
            strict=True,
        )
        ids = torch.randint(0, 64, (2, 7))
        torch.testing.assert_close(
            ours(ids, use_cache=False).last_hidden_state,
            stock(ids, use_cache=False).last_hidden_state,
        )

    def test_early_mask_tokens_are_unchanged(self):
        layer = module.PhiDecoderLayer(self.config, 0)
        (states, mask, image) = self.inputs()
        attention = torch.zeros(2, 1, 12, 12).masked_fill(
            ~torch.ones(12, 12).bool().tril(), float("-inf")
        )
        output = layer(
            states,
            mask,
            image,
            True,
            attention_mask=attention,
            position_ids=torch.arange(12)[None],
        )[0]
        torch.testing.assert_close(output[mask], states[mask])
        self.assertFalse(torch.equal(output[~mask], states[~mask]))

    def test_proxies_receive_exact_ffn(self):
        layer = module.PhiDecoderLayer(self.config, 1)
        (states, _, image) = self.inputs()
        torch.manual_seed(13)
        proxy = image[0].nonzero(as_tuple=True)[0][torch.randperm(6)[:2]]
        torch.manual_seed(13)
        output = layer.routed_ffn(states, image)
        torch.testing.assert_close(output[0, proxy], layer.mlp(states[0, proxy]))
        torch.testing.assert_close(output[~image], layer.mlp(states[~image]))

    def test_checkpointing_forward_and_backward(self):
        model = module.PhiModel(self.config).train()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        (states, mask, image) = self.inputs()
        output = model(
            inputs_embeds=states,
            seg_query_mask=mask,
            img_token_ids=image,
            seg_flag=True,
            attention_mask=torch.ones(2, 12),
            use_cache=False,
        ).last_hidden_state
        self.assertEqual(output.shape, states.shape)
        (output.square().mean() + output[..., 0].mean()).backward()
        self.assertTrue(torch.isfinite(states.grad).all())
        self.assertIsNotNone(model.layers[0].img_mlp.q_proj.weight.grad)


if __name__ == "__main__":
    unittest.main()
