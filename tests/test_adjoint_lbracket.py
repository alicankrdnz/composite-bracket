"""Gerçek birimli L-braket (küçük mesh) üzerinde Taylor kalan testi."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from day2_adjoint_check import build, taylor_test

from cfao.config import GeometryConfig, ProjectConfig


@pytest.mark.parametrize("key", ["cfrp", "gfrp"])
def test_taylor_remainder_second_order(key):
    cfg = ProjectConfig(geometry=GeometryConfig(nelx=25, nely=25), material_key=key)
    c_of, rho, d, lb, _ = build(cfg, seed=1)
    rho.requires_grad_(True)
    c_of(rho).backward()
    grad = rho.grad.detach()
    assert torch.all(grad[torch.as_tensor(lb.passive)] == 0)
    r0, r1, s0, s1 = taylor_test(c_of, rho.detach(), d, grad)
    assert np.all(np.abs(s0[-2:] - 1) < 0.1)
    assert np.all(np.abs(s1 - 2) < 0.05), s1
