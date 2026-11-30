"""Hazır koşu ayarları, raporlanan sonuçları gerçekten üreten ayarlarla aynı mı?"""
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from cfao.config import compliance_only_config, tsai_wu_config

R = Path(__file__).resolve().parents[1] / "experiments" / "results"

CASES = [(R / "day4" / f"{m}_{md}.pt", compliance_only_config(m, md))
         for m in ("cfrp", "gfrp") for md in ("continuous", "discrete", "fixed0", "qi")]
CASES += [(R / "day6" / f"{m}_{md}_seed{s}.pt", compliance_only_config(m, md, s))
          for m in ("cfrp", "gfrp") for md in ("continuous", "discrete", "fixed0") for s in (1, 2)]
CASES += [(R / "day6" / f"{m}_continuous_tsaiwu.pt", tsai_wu_config(m, "continuous")) for m in ("cfrp", "gfrp")]


CASES += [(R / "day6" / f"{m}_discrete_tsaiwu.pt", tsai_wu_config(m, "discrete")) for m in ("cfrp", "gfrp")]


@pytest.mark.parametrize("path,cfg", CASES, ids=[c[0].stem for c in CASES])
def test_preset_matches_saved_run(path, cfg):
    if not path.exists():
        pytest.skip("sonuç dosyası yok")
    saved = torch.load(path, weights_only=False)["config"]
    now = asdict(cfg)
    if "stress" not in saved:
        assert now["stress"]["enabled"] is False
        del now["stress"]
    st = saved.get("stress")
    if st is not None and "dmo_interp" not in st:
        used = st["enabled"] and saved["optim"]["angle_mode"] == "discrete"
        st["dmo_interp"] = "stress" if used else now["stress"]["dmo_interp"]
    if st is not None and "lr_factor" not in st:
        st["lr_factor"] = 1.0
    if st is not None and "points" not in st:   # kayıtlı koşular gerilmeyi eleman merkezinde okudu
        st["points"] = "center"
        assert now["stress"]["points"] == "center"
    defaults = {"load_angle_deg": 0.0, "parametrization": "nn", "filter_radius": 2.5, "beta_max": 0.0,
                "beta_start": 100, "beta_every": 40}
    for sec, key in (("geometry", "load_angle_deg"), ("optim", "parametrization"), ("optim", "filter_radius"),
                     ("optim", "beta_max"), ("optim", "beta_start"), ("optim", "beta_every")):
        if key not in saved[sec]:
            saved[sec][key] = now[sec][key]
            assert now[sec][key] == defaults[key]
    if "mass_mode" not in saved["optim"]:
        assert now["optim"]["mass_mode"] == "al"
        del now["optim"]["mass_mode"]
    assert saved == now


def test_presets_do_not_share_state():
    a, b = tsai_wu_config("cfrp", "continuous"), compliance_only_config("cfrp", "continuous")
    assert a.stress.enabled and not b.stress.enabled
    assert a.optim.mass_mode == "projection" and b.optim.mass_mode == "al"
