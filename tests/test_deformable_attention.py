import importlib.util
import unittest
from pathlib import Path
import torch

path = (
    Path(__file__).resolve().parents[1]
    / "token_routing/model/mask_decoder/Mask2Former_Simplify/modeling/pixel_decoder/ops/functions/ms_deform_attn_func.py"
)
spec = importlib.util.spec_from_file_location("deformable_core", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DeformableAttentionTests(unittest.TestCase):
    def test_cpu_backward_matches_finite_differences(self):
        torch.manual_seed(5)
        shape = torch.tensor([[2, 2]])
        values = torch.randn(1, 4, 1, 2, dtype=torch.double, requires_grad=True)
        locations = (
            torch.rand(1, 2, 1, 1, 2, 2, dtype=torch.double) * 0.4 + 0.3
        ).requires_grad_()
        weights = torch.rand(1, 2, 1, 1, 2, dtype=torch.double, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda v, l, w: module.ms_deform_attn_core_pytorch(v, shape, l, w),
                (values, locations, weights),
            )
        )


if __name__ == "__main__":
    unittest.main()
