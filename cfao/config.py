"""Proje genelindeki tüm fiziksel ve sayısal parametreler."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

MPA_PER_GPA = 1000.0
MM3_PER_M3 = 1.0e9

DTYPE = torch.float64


@dataclass(frozen=True)
class LaminaMaterial:
    """Tek yönlü (UD) lamina, malzeme eksenlerinde (1 = fiber yönü). E, G, dayanımlar MPa; yoğunluk kg/m³."""
    name: str
    E1: float
    E2: float
    G12: float
    nu12: float
    Xt: float
    Xc: float
    Yt: float
    Yc: float
    S: float
    density: float
    source: str

    @property
    def density_kg_per_mm3(self) -> float:
        return self.density / MM3_PER_M3


_KAW = ("A. K. Kaw, Mechanics of Composite Materials, 2nd ed., CRC Press, 2006, "
        "Tablo 2.1 (tipik UD lamina özellikleri)")

CFRP_T300_5208 = LaminaMaterial(
    name="T300/5208 CFRP",
    E1=181.0 * MPA_PER_GPA, E2=10.3 * MPA_PER_GPA, G12=7.17 * MPA_PER_GPA, nu12=0.28,
    Xt=1500.0, Xc=1500.0, Yt=40.0, Yc=246.0, S=68.0,
    density=1590.0, source=_KAW,
)

GFRP_EGLASS_EPOXY = LaminaMaterial(
    name="E-cam/epoksi GFRP",
    E1=38.6 * MPA_PER_GPA, E2=8.27 * MPA_PER_GPA, G12=4.14 * MPA_PER_GPA, nu12=0.26,
    Xt=1062.0, Xc=610.0, Yt=31.0, Yc=118.0, S=72.0,
    density=1800.0, source=_KAW,
)

MATERIALS = {"cfrp": CFRP_T300_5208, "gfrp": GFRP_EGLASS_EPOXY}


@dataclass
class GeometryConfig:
    """L-braket alanı ve yük: uzunluklar mm, yük N. load_angle_deg φ: f ∝ (sin φ, −cos φ), 0 = aşağı."""
    width: float = 100.0
    height: float = 100.0
    cutout_w: float = 60.0
    cutout_h: float = 60.0
    nelx: int = 100
    nely: int = 100
    load_total: float = 100.0
    n_load_nodes: int = 6
    load_angle_deg: float = 0.0

    @property
    def dx(self) -> float:
        return self.width / self.nelx

    @property
    def dy(self) -> float:
        return self.height / self.nely


@dataclass
class LaminateConfig:
    """t_ply mm; n_max potansiyel katman; discrete_angles_deg DMO aday açıları."""
    t_ply: float = 0.125
    n_max: int = 4
    rho_min: float = 1.0e-9
    discrete_angles_deg: tuple = (0.0, 45.0, -45.0, 90.0)


@dataclass
class NetworkConfig:
    """TOuNN tarzı Fourier-özellikli MLP (SPEC §6)."""
    n_freq: int = 64
    fourier_sigma: float = 4.0
    hidden: int = 64
    depth: int = 3
    seed: int = 0


@dataclass
class OptimConfig:
    """Optimizasyon ve continuation (SPEC §7). parametrization: "nn" (CFAONet) | "direct" (direct.py, filtre r mm).
    beta_max > 0: direct modda Heaviside β, beta_start'tan itibaren her beta_every iterasyonda 2 katı (1 → beta_max)."""
    n_iter: int = 300
    lr: float = 5e-3
    p_start: float = 1.0
    p_end: float = 3.0
    p_step: float = 0.5
    p_every: int = 25
    angle_mode: str = "continuous"
    t_start: float = 1.0
    t_end: float = 0.05
    t_iters: int = 200
    dmo_pw: float | None = 1.0
    angle_init_scale: float = 0.1
    mass_fraction: float = 0.2
    ref_material_key: str = "cfrp"
    mass_mode: str = "al"
    al_mu: float = 50.0
    al_every: int = 20
    tol_rel_change: float = 1e-4
    tol_patience: int = 10
    tol_mass: float = 0.01
    parametrization: str = "nn"
    filter_radius: float = 2.5
    beta_max: float = 0.0
    beta_start: int = 100
    beta_every: int = 40


@dataclass
class StressConfig:
    """Tsai-Wu kısıtı (SPEC §5). corner_radius ve exclude_load_radius mm; kısıt SF·S ≤ 1.
    points: kısıtta gerilmenin okunduğu nokta(lar), "center" (eleman merkezi) veya "gauss" (2×2 Gauss, hepsi
    P-norm'a girer). Raporlanan Tsai-Wu sayıları (failure_report) her zaman Gauss noktalarının en büyüğüdür.
    Kayıtlı Tsai-Wu koşuları "center" ile yapıldı; varsayılan bu yüzden "center" (tekrar üretilebilirlik)."""
    enabled: bool = False
    q: float = 0.5
    P: float = 8.0
    al_mu: float = 20.0
    alpha_damping: float = 0.5
    corner_radius: float = 10.0
    start_iter: int = 150
    ramp_iters: int = 50
    safety_factor: float = 1.5
    exclude_load_radius: float = 3.0
    dmo_interp: str = "index"
    lr_factor: float = 1.0
    points: str = "center"


@dataclass
class ProjectConfig:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    laminate: LaminateConfig = field(default_factory=LaminateConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    material_key: str = "cfrp"

    @property
    def material(self) -> LaminaMaterial:
        return MATERIALS[self.material_key]


LBRACKET_COMPLIANCE_ITERS = 400
LBRACKET_TSAIWU_ITERS = 500


def compliance_only_config(material_key: str, angle_mode: str, seed: int = 0) -> ProjectConfig:
    """Gün 4 / tohum koşuları: kütle AL cezası ile, gerilme kısıtı yok."""
    cfg = ProjectConfig(material_key=material_key)
    cfg.optim.angle_mode = angle_mode
    cfg.optim.n_iter = LBRACKET_COMPLIANCE_ITERS
    cfg.network.seed = seed
    return cfg


def tsai_wu_config(material_key: str, angle_mode: str) -> ProjectConfig:
    """Gün 6 Tsai-Wu kısıtlı koşular: kütle tam projeksiyonla (iki AL çarpanı yarışmasın)."""
    cfg = ProjectConfig(material_key=material_key)
    cfg.optim.angle_mode = angle_mode
    cfg.optim.n_iter = LBRACKET_TSAIWU_ITERS
    cfg.optim.mass_mode = "projection"
    cfg.stress.enabled = True
    return cfg


FROZEN_PHASE2_ITERS = 400


def frozen_angle_configs(material_key: str) -> tuple[ProjectConfig, ProjectConfig]:
    """(aşama 1, aşama 2) ayarları."""
    p1 = tsai_wu_config(material_key, "discrete")
    p1.optim.t_iters, p1.optim.t_end = 450, 0.005
    p1.stress.lr_factor = 0.1
    p2 = tsai_wu_config(material_key, "discrete")
    p2.optim.t_end = p1.optim.t_end
    p2.optim.n_iter = FROZEN_PHASE2_ITERS
    p2.optim.p_start = p2.optim.p_end
    p2.optim.t_iters = 0
    p2.optim.lr = p1.optim.lr * p1.stress.lr_factor
    p2.stress.start_iter, p2.stress.ramp_iters = 0, 0
    return p1, p2


DIRECT_LR = 0.05


def direct_config(material_key: str, seed: int = 0, radius: float = 2.5, lr: float = DIRECT_LR) -> ProjectConfig:
    """NN'siz referans: compliance_only_config ile aynı problem, eleman başına değişken + filtre."""
    cfg = compliance_only_config(material_key, "continuous", seed)
    cfg.optim.parametrization = "direct"
    cfg.optim.filter_radius = radius
    cfg.optim.lr = lr
    return cfg


@dataclass
class ConditionalConfig:
    """Yük yönüne koşullu ağ (genelleme deneyi). Açılar derece; test açıları eğitimde hiç görülmez.
    cond_sigma None: φ yalnızca ek girdi (v1); sayı: φ Fourier fazına da girer (v2, network.CFAONet).
    """
    phi_train_deg: tuple = (-45.0, -15.0, 15.0, 45.0)
    phi_test_deg: tuple = (-30.0, 0.0, 30.0)
    phi_scale_deg: float = 45.0
    n_iter: int = 600
    cond_sigma: float | None = None


def conditional_reference_config(phi_deg: float) -> ProjectConfig:
    """Genelleme deneyinde tek açı için ayrı (koşulsuz) NN koşusu; kütle projeksiyonla tam."""
    cfg = compliance_only_config("cfrp", "continuous")
    cfg.geometry.load_angle_deg = phi_deg
    cfg.optim.mass_mode = "projection"
    return cfg


@dataclass
class DatasetConfig:
    """Veri güdümlü model için FEA ile üretilen optimum tasarım veri seti (50×50, klasik optimizasyon).

    Girdiler: yük açısı φ [derece], kütle oranı, malzeme. Her örnek bağımsız tohumla rastgele örneklenir.
    """
    n_samples: int = 1000
    phi_range_deg: tuple = (-60.0, 60.0)
    mass_range: tuple = (0.15, 0.30)
    materials: tuple = ("cfrp", "gfrp")
    nel: int = 50
    n_load_nodes: int = 3
    filter_radius: float = 5.0
    n_iter: int = 300
    beta_max: float = 16.0
    seed: int = 2026


def dataset_sample(dc: DatasetConfig, index: int) -> tuple[dict, ProjectConfig]:
    """index. örneğin parametreleri ve onu üreten optimizasyon ayarı (deterministik)."""
    import numpy as np
    rng = np.random.default_rng([dc.seed, index])
    params = {"phi_deg": float(rng.uniform(*dc.phi_range_deg)),
              "mass_fraction": float(rng.uniform(*dc.mass_range)),
              "material": str(dc.materials[int(rng.integers(len(dc.materials)))])}
    cfg = direct_config(params["material"], seed=index, radius=dc.filter_radius)
    cfg.geometry.nelx = cfg.geometry.nely = dc.nel
    cfg.geometry.n_load_nodes = dc.n_load_nodes
    cfg.geometry.load_angle_deg = params["phi_deg"]
    cfg.optim.mass_fraction = params["mass_fraction"]
    cfg.optim.n_iter = dc.n_iter
    cfg.optim.beta_max = dc.beta_max
    return params, cfg


@dataclass
class SurrogateConfig:
    """Veri güdümlü model (parametre → optimum tasarım alanı + compliance) eğitim ayarları."""
    split: tuple = (0.8, 0.1, 0.1)
    split_seed: int = 0
    epochs: int = 400
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    w_angle: float = 0.5
    w_logc: float = 0.1
    patience: int = 60
    mlp_hidden: int = 256
    cnn_channels: int = 64
    seed: int = 0


@dataclass
class PhysicsTuneConfig:
    """Fizik kayıplı ince ayar: kayıp = ortalama c_p(tahmin)/c_optimum + w_sup·(denetimli ρ/açı kaybı) + w_logc·log c kaybı.
    Model seçimi: doğrulama kümesinde ikilenmiş tasarımın saf FEA c / c_optimum medyanı (gerçek ölçüt)."""
    epochs: int = 30
    batch: int = 16
    lr: float = 1e-4
    p: float = 3.0
    w_sup: float = 0.1
    w_logc: float = 0.1
    patience: int = 8
    seed: int = 0
