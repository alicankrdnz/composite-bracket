"""Veri güdümlü model: problem parametreleri → optimum tasarım alanı (gözetimli öğrenme).

Girdi u = [φ/60°, kütle oranı (−1…1'e ölçekli), malzeme (CFRP = −1, GFRP = +1)].
Çıktı: 4 katman ρ_k (kümülatif sigmoid, ρ_1 ≥ … ≥ ρ_4), katman başına (cos 2θ, sin 2θ) ve log c.
Kayıp: MSE(ρ) + w_açı · ρ-ağırlıklı MSE(cos 2θ, sin 2θ) + w_c · MSE(log c, standartlaştırılmış).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DTYPE, DatasetConfig, GeometryConfig, SurrogateConfig
from .mesh import make_lbracket

K = 4


@dataclass
class Dataset:
    u: torch.Tensor          # (n, 3) normalize girdiler
    rho: torch.Tensor        # (n, K, H, W) gri ρ (eğitim hedefi)
    cs: torch.Tensor         # (n, 2K, H, W) cos 2θ, sin 2θ
    logc: torch.Tensor       # (n,) log c_keskin
    passive: torch.Tensor    # (H, W) bool
    meta: list               # örnek başına parametreler + c_keskin + M_yildiz


def encode(phi_deg: float, mass_fraction: float, material: str, dc: DatasetConfig) -> list[float]:
    lo, hi = dc.mass_range
    return [phi_deg / max(abs(v) for v in dc.phi_range_deg), 2 * (mass_fraction - lo) / (hi - lo) - 1,
            -1.0 if material == "cfrp" else 1.0]


def dataset_geometry(dc: DatasetConfig) -> GeometryConfig:
    return GeometryConfig(nelx=dc.nel, nely=dc.nel, n_load_nodes=dc.n_load_nodes)


def load_dataset(folder: Path, dc: DatasetConfig | None = None) -> Dataset:
    dc = dc or DatasetConfig()
    n = dc.nel
    u, rho, cs, logc, meta = [], [], [], [], []
    for f in sorted(Path(folder).glob("ornek_*.npz")):
        d = np.load(f)
        u.append(encode(float(d["phi_deg"]), float(d["mass_fraction"]), str(d["material"]), dc))
        rho.append(d["rho"].T.reshape(K, n, n))
        cs.append(np.concatenate([d["c"].T, d["s"].T]).reshape(2 * K, n, n))
        logc.append(np.log(float(d["c_keskin"])))
        meta.append({"index": int(f.stem.split("_")[1]), "phi_deg": float(d["phi_deg"]),
                     "mass_fraction": float(d["mass_fraction"]), "material": str(d["material"]),
                     "c_keskin": float(d["c_keskin"]), "M_yildiz": float(d["M_yildiz"])})
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=DTYPE)
    passive = torch.as_tensor(np.asarray(make_lbracket(dataset_geometry(dc)).passive).reshape(n, n))
    return Dataset(t(u), t(rho), t(cs), t(logc), passive, meta)


def split_indices(n: int, cfg: SurrogateConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = np.random.default_rng(cfg.split_seed).permutation(n)
    a, b = int(cfg.split[0] * n), int((cfg.split[0] + cfg.split[1]) * n)
    return perm[:a], perm[a:b], perm[b:]


class _Heads(nn.Module):
    """Ham çıktıdan ρ (kümülatif sigmoid) ve (cos, sin) üretir; pasif bölgede ρ = 0."""

    def __init__(self, passive: torch.Tensor):
        super().__init__()
        self.register_buffer("active", (~passive).to(DTYPE))

    def fields(self, raw: torch.Tensor):
        self.last_logits = raw[:, :K]  # fizik kaybı kütle projeksiyonu için (physics_compliance)
        rho = torch.cumprod(torch.sigmoid(raw[:, :K]), dim=1) * self.active
        return rho, torch.tanh(raw[:, K:3 * K])


class MLPSurrogate(_Heads):
    """Tam bağlı ağ: u → 2 gizli katman → 12 × H × W alan + log c."""

    def __init__(self, passive: torch.Tensor, hidden: int = 256):
        super().__init__(passive)
        self.n = passive.shape[0]
        self.body = nn.Sequential(nn.Linear(3, hidden, dtype=DTYPE), nn.SiLU(),
                                  nn.Linear(hidden, hidden, dtype=DTYPE), nn.SiLU())
        self.field = nn.Linear(hidden, 3 * K * self.n * self.n, dtype=DTYPE)
        self.logc = nn.Linear(hidden, 1, dtype=DTYPE)

    def forward(self, u):
        h = self.body(u)
        rho, cs = self.fields(self.field(h).view(-1, 3 * K, self.n, self.n))
        return rho, cs, self.logc(h).squeeze(-1)


class CNNSurrogate(_Heads):
    """u → yoğun katman → 7×7 öznitelik haritası → 3 ters evrişim (14, 28, 56) → H×W'ye yeniden örnekleme."""

    def __init__(self, passive: torch.Tensor, ch: int = 64):
        super().__init__(passive)
        self.n, self.ch = passive.shape[0], ch
        self.embed = nn.Sequential(nn.Linear(3, 128, dtype=DTYPE), nn.SiLU())
        self.to_map = nn.Sequential(nn.Linear(128, 2 * ch * 7 * 7, dtype=DTYPE), nn.SiLU())
        up = lambda a, b: [nn.ConvTranspose2d(a, b, 4, 2, 1, dtype=DTYPE), nn.SiLU(),
                           nn.Conv2d(b, b, 3, padding=1, dtype=DTYPE), nn.SiLU()]
        self.dec = nn.Sequential(*up(2 * ch, ch), *up(ch, ch // 2), *up(ch // 2, ch // 4))
        self.out = nn.Conv2d(ch // 4, 3 * K, 3, padding=1, dtype=DTYPE)
        self.logc = nn.Sequential(nn.Linear(128, 64, dtype=DTYPE), nn.SiLU(), nn.Linear(64, 1, dtype=DTYPE))

    def forward(self, u):
        h = self.embed(u)
        z = self.dec(self.to_map(h).view(-1, 2 * self.ch, 7, 7))
        z = nn.functional.interpolate(z, size=(self.n, self.n), mode="bilinear", align_corners=False)
        rho, cs = self.fields(self.out(z))
        return rho, cs, self.logc(h).squeeze(-1)


def loss_fn(model, ds: Dataset, idx, cfg: SurrogateConfig, logc_stats):
    rho, cs, logc = model(ds.u[idx])
    # Standartlaştırılmış MSE: ((ŷ − μ)/σ − (y − μ)/σ)² = ((ŷ − y)/σ)²; μ farkta sadeleşir, yalnız σ gerekir.
    # (Başlangıç kaybının büyük olması μ'den değil, log c başlığının 0 civarından başlamasındandır.)
    _, sd = logc_stats
    w = ds.rho[idx].repeat(1, 2, 1, 1)
    l_rho = ((rho - ds.rho[idx]) ** 2).mean()
    l_ang = (w * (cs - ds.cs[idx]) ** 2).sum() / w.sum().clamp_min(1e-12)
    l_c = (((logc - ds.logc[idx]) / sd) ** 2).mean()
    return l_rho + cfg.w_angle * l_ang + cfg.w_logc * l_c, (l_rho.item(), l_ang.item(), l_c.item())


def train(model, ds: Dataset, tr, va, cfg: SurrogateConfig, verbose: bool = False):
    """Adam + erken durdurma (doğrulama kaybı); en iyi doğrulama ağırlıkları geri yüklenir."""
    torch.manual_seed(cfg.seed)
    stats = (ds.logc[tr].mean().item(), ds.logc[tr].std().item())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    g = np.random.default_rng(cfg.seed)
    hist = {"egitim": [], "dogrulama": []}
    best, best_state, wait = np.inf, None, 0
    for ep in range(cfg.epochs):
        model.train()
        perm = g.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), cfg.batch):
            b = perm[i:i + cfg.batch]
            loss, _ = loss_fn(model, ds, b, cfg, stats)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl, _ = loss_fn(model, ds, va, cfg, stats)
        hist["egitim"].append(tot / len(tr))
        hist["dogrulama"].append(vl.item())
        if vl.item() < best:
            best, best_state, wait = vl.item(), copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if verbose and ep % 25 == 0:
            print(f"epoch {ep:4d}  eğitim {hist['egitim'][-1]:.5f}  doğrulama {vl.item():.5f}", flush=True)
        if wait >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return hist, stats


def to_elements(field: torch.Tensor) -> torch.Tensor:
    """(C, H, W) → (H·W, C): eleman numarası e = j·nelx + i (satır = y)."""
    return field.reshape(field.shape[0], -1).T


def mass_matched(rho_gray: torch.Tensor, mass_of, M_star: float) -> torch.Tensor:
    """Kütlesi M*'ı aşmayan en büyük kütleli eşiklenmiş tasarım (eşik ikiye bölme ile)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        t = 0.5 * (lo + hi)
        if mass_of((rho_gray > t).to(rho_gray.dtype)) > M_star:
            lo = t
        else:
            hi = t
    return (rho_gray > hi).to(rho_gray.dtype)


def sample_evaluator(dc: DatasetConfig, index: int, angle_mode: str = "continuous"):
    """index. veri örneğinin problemi (aynı φ, malzeme, mesh) için FEA değerlendiricisi ve hedef kütle M*."""
    from .config import dataset_sample
    from .optimize import DesignEvaluator, target_mass
    _, cfg = dataset_sample(dc, index)
    ev = DesignEvaluator(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, angle_mode)
    return ev, target_mass(ev, cfg.optim)


def unit_cs(cs_el: torch.Tensor) -> dict:
    """(ne, 2K) ham (cos 2θ, sin 2θ) → birim vektör (c, s); ağ çıktısı birim çember üzerinde olmayabilir."""
    c, s = cs_el[:, :K], cs_el[:, K:]
    nrm = torch.sqrt(c * c + s * s).clamp_min(1e-12)
    return {"c": c / nrm, "s": s / nrm}


def fea_check(ev, M_star: float, rho_el: torch.Tensor, cs_el: torch.Tensor | None = None):
    """Gri ρ (ne, K) → kütle eşlemeli ikili tasarım → saf FEA (p = 1). Döner: (c, M/M*, ikili ρ).

    Tüm tasarımlar (gerçek optimum dahil) aynı protokolle ikilenir: eşik, M ≤ M* olacak şekilde en küçük
    eşik seçilir. Böylece karşılaştırılan tasarımların kütlesi eşit (≤ %0.5 fark) olur.
    """
    with torch.no_grad():
        rho_b = mass_matched(rho_el, lambda r: ev.mass(r).item(), M_star)
        ang = unit_cs(cs_el) if cs_el is not None else {}
        c, _ = ev.compliance(rho_b, ang, 1.0)
        return c.item(), ev.mass(rho_b).item() / M_star, rho_b


def topology_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    """İki ikili katman alanı (ne, K) için kesişim / birleşim (tüm katmanlar birlikte)."""
    a, b = a > 0.5, b > 0.5
    return (a & b).sum().item() / max((a | b).sum().item(), 1)


def nearest_neighbor(u: torch.Tensor, train_idx, query: int) -> int:
    """Aynı malzemeli eğitim örnekleri arasında (φ, kütle oranı) normalize uzayında en yakını."""
    idx = np.asarray(train_idx)
    idx = idx[(u[idx, 2] == u[query, 2]).numpy()]
    d = ((u[idx, :2] - u[query, :2]) ** 2).sum(-1)
    return int(idx[int(d.argmin())])


def data_ambiguity(ds: Dataset) -> list[dict]:
    """Veri setinin içsel belirsizliği: her örnek ile (aynı malzemeli) en yakın komşusu arasındaki
    girdi mesafesi, topoloji IoU'su ve ortak dolu bölgedeki açı farkı. Girdiler yaklaştıkça fark sıfıra
    gitmiyorsa eşleme tek değerli değildir (farklı yerel optimumlar) ve bu, her modelin MSE'sine bir taban koyar."""
    n = len(ds.u)
    out = []
    for i in range(n):
        others = [k for k in range(n) if k != i and ds.u[k, 2] == ds.u[i, 2]]
        if not others:
            continue
        j = nearest_neighbor(ds.u, others, i)
        a, b = ds.rho[i] > 0.5, ds.rho[j] > 0.5
        out.append({"i": i, "j": j, "material": ds.meta[i]["material"],
                    "mesafe": ((ds.u[i, :2] - ds.u[j, :2]) ** 2).sum().sqrt().item(),
                    "iou": (a & b).sum().item() / max((a | b).sum().item(), 1),
                    "aci_farki_deg": angle_error_deg(ds.cs[i], ds.cs[j], a & b)})
    return out


def angle_error_deg(cs_a: torch.Tensor, cs_b: torch.Tensor, mask: torch.Tensor) -> float:
    """İki (cos 2θ, sin 2θ) alanı (2K, H, W) arasındaki ortalama açı farkı (derece, mod 180°), maske (K, H, W) içinde."""
    ta = 0.5 * torch.atan2(cs_a[K:], cs_a[:K])
    tb = 0.5 * torch.atan2(cs_b[K:], cs_b[:K])
    d = torch.remainder(ta - tb, np.pi)
    d = torch.minimum(d, np.pi - d)
    return float(np.degrees(d[mask].mean().item())) if mask.any() else float("nan")


def physics_compliance(ev, M_star: float, logits_el: torch.Tensor, cs_el: torch.Tensor, p: float) -> torch.Tensor:
    """Diferansiyellenebilir FEA: ağın ρ logitleri (ne, K) → kütle projeksiyonu (M = M* tam, optimize.mass_projection)
    → SIMP cezalı (p) compliance. Gradyan adjoint LinearSolve'dan gelir; elle duyarlılık yok."""
    from .optimize import mass_projection
    rho, _ = mass_projection(logits_el, ev, M_star)
    c, _ = ev.compliance(rho, unit_cs(cs_el), p)
    return c


class EvaluatorCache:
    """Örnek indeksi → (FEA değerlendiricisi, M*), ilk kullanımda kurulur."""

    def __init__(self, dc: DatasetConfig):
        self.dc, self.store = dc, {}

    def __call__(self, index: int):
        if index not in self.store:
            self.store[index] = sample_evaluator(self.dc, index)
        return self.store[index]


def sharp_ratio(model, ds: Dataset, idx, cache: EvaluatorCache, c_ref: dict) -> np.ndarray:
    """Her örnek için ikilenmiş (kütle eşlemeli) tahmini tasarımın saf FEA c'si / c_optimum."""
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 32):
            ii = idx[b:b + 32]
            rho, cs, _ = model(ds.u[ii])
            for j, i in enumerate(ii):
                ev, M = cache(ds.meta[i]["index"])
                out.append(fea_check(ev, M, to_elements(rho[j]), to_elements(cs[j]))[0] / c_ref[int(i)])
    return np.array(out)


def physics_finetune(model, ds: Dataset, tr, va, pc, sc: SurrogateConfig, logc_stats, dc: DatasetConfig,
                     verbose: bool = False):
    """MSE ile eğitilmiş modeli FEA-içi kayıpla ince ayarlar.

    Kayıp = ortalama_b c_p(ρ̂_b, θ̂_b)/c_opt,b + w_sup·(MSE ρ + w_açı·MSE açı) + w_logc·MSE log c.
    c_opt,b: veri setindeki FEA optimumunun keskin compliance'ı (yalnızca ölçek). Denetimli terim küçük tutulur:
    ağı tek bir optimuma değil, yüksek rijitliğe çeker; böylece çok-modlu verinin ortalaması alınmaz.
    Her epoch sonunda doğrulama ölçütü ikilenmiş tasarımın saf FEA oranının medyanıdır; en iyisi geri yüklenir.
    """
    torch.manual_seed(pc.seed)
    cache = EvaluatorCache(dc)
    c_ref = {int(i): ds.meta[i]["c_keskin"] for i in list(tr) + list(va)}
    opt = torch.optim.Adam(model.parameters(), lr=pc.lr)
    g = np.random.default_rng(pc.seed)
    _, sd = logc_stats  # μ farkta sadeleşir (loss_fn'deki not)
    hist = {"fizik": [], "dogrulama_medyan": [float(np.median(sharp_ratio(model, ds, va, cache, c_ref)))]}
    best, best_state, wait = hist["dogrulama_medyan"][0], copy.deepcopy(model.state_dict()), 0
    if verbose:
        print(f"başlangıç: doğrulama medyan c/c_opt {best:.4f}", flush=True)
    for ep in range(pc.epochs):
        model.train()
        perm = g.permutation(tr)
        tot = 0.0
        for b in range(0, len(perm), pc.batch):
            ii = perm[b:b + pc.batch]
            rho, cs, logc = model(ds.u[ii])
            logits = model.last_logits
            phys = 0.0
            for j, i in enumerate(ii):
                ev, M = cache(ds.meta[i]["index"])
                phys = phys + physics_compliance(ev, M, to_elements(logits[j]), to_elements(cs[j]), pc.p) / c_ref[int(i)]
            phys = phys / len(ii)
            w = ds.rho[ii].repeat(1, 2, 1, 1)
            sup = ((rho - ds.rho[ii]) ** 2).mean() + sc.w_angle * (w * (cs - ds.cs[ii]) ** 2).sum() / w.sum()
            lc = (((logc - ds.logc[ii]) / sd) ** 2).mean()
            loss = phys + pc.w_sup * sup + pc.w_logc * lc
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += phys.item() * len(ii)
        model.eval()
        med = float(np.median(sharp_ratio(model, ds, va, cache, c_ref)))
        hist["fizik"].append(tot / len(tr))
        hist["dogrulama_medyan"].append(med)
        if verbose:
            print(f"epoch {ep:3d}  fizik c_p/c_opt {hist['fizik'][-1]:.4f}  doğrulama medyan c/c_opt {med:.4f}", flush=True)
        if med < best:
            best, best_state, wait = med, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= pc.patience:
                break
    model.load_state_dict(best_state)
    return hist


def refine_design(field_el: torch.Tensor, nel: int, factor: int) -> torch.Tensor:
    """(ne, C) eleman alanını her elemanı factor × factor alt elemana kopyalayarak inceltir (e = j·nelx + i).
    İkili tasarımın geometrisi ve kütlesi aynen korunur; yalnızca FEA çözünürlüğü artar (mesh bağımsızlık testi)."""
    C = field_el.shape[1]
    f = field_el.reshape(nel, nel, C)
    f = f.repeat_interleave(factor, dim=0).repeat_interleave(factor, dim=1)
    return f.reshape(nel * factor * nel * factor, C)


def fine_evaluator(dc: DatasetConfig, index: int, factor: int):
    """index. örneğin problemi factor kat ince mesh'te. Yük aynı kenar parçasına (n_load_nodes−1)·factor+1 düğümle."""
    from .config import dataset_sample
    from .optimize import DesignEvaluator, target_mass
    _, cfg = dataset_sample(dc, index)
    cfg.geometry.nelx = cfg.geometry.nely = dc.nel * factor
    cfg.geometry.n_load_nodes = (dc.n_load_nodes - 1) * factor + 1
    ev = DesignEvaluator(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, "continuous")
    return ev, target_mass(ev, cfg.optim)
