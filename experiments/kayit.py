"""Kayıtlı koşu dosyalarını (.pt) okuma ve keskin tasarımı NN'siz yeniden analiz etme."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import MATERIALS, GeometryConfig, LaminateConfig, StressConfig
from cfao.failure import failure_report
from cfao.mesh import make_lbracket
from cfao.optimize import DesignEvaluator

R = Path(__file__).resolve().parent / "results"
CORNER = (40.0, 40.0)


@dataclass
class Run:
    path: Path
    data: dict
    ev: DesignEvaluator
    material: str
    mode: str
    c: float
    u: np.ndarray
    S: np.ndarray | None
    S_max: float | None
    sf: float

    @property
    def rho(self):
        return self.data["rho_sharp"]

    @property
    def ang(self):
        return self.data["ang_sharp"]


def load_run(pt: Path) -> Run:
    d = torch.load(pt, weights_only=False)
    cfg = d["config"]
    mode = cfg["optim"]["angle_mode"]
    lam = LaminateConfig(**{**cfg["laminate"], "discrete_angles_deg": tuple(cfg["laminate"]["discrete_angles_deg"])})
    st = StressConfig(**cfg["stress"]) if "stress" in cfg else StressConfig()
    ev = DesignEvaluator(make_lbracket(GeometryConfig(**cfg["geometry"])), MATERIALS[cfg["material_key"]], lam, mode)
    with torch.no_grad():
        c, u = ev.compliance(d["rho_sharp"], d["ang_sharp"], 1.0)
        S = S_max = None
        if mode != "qi":
            fr, S = failure_report(ev, d["rho_sharp"], d["ang_sharp"], u, CORNER, st.corner_radius,
                                   st.exclude_load_radius)
            S_max = fr["S_max"]
    return Run(pt, d, ev, cfg["material_key"], mode, c.item(), u.numpy(), S, S_max, st.safety_factor)
