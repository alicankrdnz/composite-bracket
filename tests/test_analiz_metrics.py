"""experiments/analiz.py betimleyici ölçüleri."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from analiz import interface_length  # noqa: E402


def test_interface_ignores_passive_and_outer_boundary():
    # 4×4 alan, sağ üst 2×2 pasif. Katı: sol sütun tamamen + alt satır tamamen.
    active = np.ones((4, 4), bool)
    active[2:, 2:] = False                       # satır = y (alt satır 0)
    solid = np.zeros((4, 4), bool)
    solid[:, 0] = True
    solid[0, :] = True
    # Sayılması gereken iç kenarlar (iki komşu da aktif, biri katı biri boşluk):
    #  yatay: satır 1, 2, 3'te sütun 0|1  → 3 ; dikey: sütun 1, 2, 3'te satır 0|1 → 3
    # (2, 3)–(1, 3) gibi pasif komşulu kenarlar ve dış sınır sayılmaz.
    assert interface_length(solid, active, 1.0, 1.0) == 6.0
    # Katı pasif kesiğe değse bile arayüz eklenmez. solid2: satır 1'de sütun 2, 3 de katı (üstleri pasif).
    # Elle sayım: satır 1 yatay 0|1, 1|2 → 2; satır 2, 3 yatay 0|1 → 2; sütun 1 dikey 0|1 → 1. Toplam 5.
    # Eski (maskesiz) yöntem katı–pasif kenarlarını da (sütun 2, 3'te satır 1|2) sayıp 7 verirdi.
    solid2 = solid.copy()
    solid2[1, 2:] = True
    assert interface_length(solid2, active, 1.0, 1.0) == 5.0
    old = (solid2[:, 1:] != solid2[:, :-1]).sum() + (solid2[1:] != solid2[:-1]).sum()
    assert old == 7
    full = active.copy()
    assert interface_length(full, active, 2.0, 3.0) == 0.0   # tamamen dolu aktif alan: iç arayüz yok
