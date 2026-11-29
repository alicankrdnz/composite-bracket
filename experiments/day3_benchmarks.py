"""Gün 3: konsol ve yarım-MBB üzerinde NN tabanlı CFAO (sürekli açı, CFRP)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import CFRP_T300_5208, LaminateConfig, NetworkConfig, OptimConfig
from cfao.mesh import make_cantilever, make_mbb
from cfao.optimize import optimize
from cfao.postprocess import plot_design, plot_history, principal_alignment, reanalyze

OUT = Path(__file__).resolve().parent / "results" / "day3"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    lam, net = LaminateConfig(), NetworkConfig()
    rows = ["problem,mass_fraction,iter,c_gri,c_keskin,M_gri/M*,M_keskin/M*,grilik,bosluk_orani,hizalanma_deg"]
    for mf in (0.15, 0.40):
        opt = OptimConfig(n_iter=300, mass_fraction=mf)
        for name, prob in (("konsol", make_cantilever(80, 40, 80.0, 40.0, 100.0)),
                           ("mbb", make_mbb(120, 40, 120.0, 40.0, 100.0))):
            res = optimize(prob, CFRP_T300_5208, lam, net, opt, verbose=False)
            rep = reanalyze(res)
            void = (rep.rho_sharp.sum(1) == 0).double().mean().item()
            al = principal_alignment(res, rep.rho_sharp, rep.u_sharp)
            rows.append(f"{name},{mf},{res.iterations},{rep.compliance_gray:.5f},{rep.compliance_sharp:.5f},"
                        f"{rep.mass_gray / rep.target_mass:.4f},{rep.mass_sharp / rep.target_mass:.4f},"
                        f"{res.history.gray[-1]:.4f},{void:.3f},{al:.2f}")
            print(rows[-1])
            tag = f"{name}_mf{mf:.2f}"
            plot_design(res, rep.rho_sharp, OUT / f"{tag}.png", f"{name}, CFRP, M*/M_dolu = {mf} (keskin)")
            plot_history(res, OUT / f"{tag}_gecmis.png", tag)
    (OUT / "ozet.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
