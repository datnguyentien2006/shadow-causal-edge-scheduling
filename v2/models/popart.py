"""Regime-conditioned PopArt normalizer (Phase-2 Recurrent PPO readiness).

Tracks separate running (mean, std) statistics for the Clean-A and
Imperfect-B regimes so reward normalization never mixes the two operating
conditions. Pure NumPy; state is exportable via state_dict()/load().
"""
import numpy as np

REGIMES = ("clean_A", "imperfect_B")


class PopArtNormalizer:
    def __init__(self, beta=0.99, eps=1e-5):
        self.beta = float(beta)
        self.eps = float(eps)
        self.stats = {r: {"mean": 0.0, "var": 1.0, "count": 0} for r in REGIMES}

    def update(self, values, regime):
        assert regime in self.stats, f"unknown regime {regime}"
        st = self.stats[regime]
        vals = np.asarray(values, dtype=np.float64).ravel()
        for v in vals:
            st["count"] += 1
            if st["count"] == 1:
                st["mean"] = float(v)
                st["var"] = 1.0
                continue
            old_mean = st["mean"]
            old_var = st["var"]
            st["mean"] = self.beta * old_mean + (1 - self.beta) * float(v)
            st["var"] = self.beta * old_var + (1 - self.beta) * (float(v) - old_mean) ** 2

    def normalize(self, values, regime):
        st = self.stats[regime]
        sd = np.sqrt(st["var"] + self.eps)
        return (np.asarray(values, dtype=np.float64) - st["mean"]) / sd

    def denormalize(self, values, regime):
        st = self.stats[regime]
        sd = np.sqrt(st["var"] + self.eps)
        return np.asarray(values, dtype=np.float64) * sd + st["mean"]

    def state_dict(self):
        return {"beta": self.beta, "eps": self.eps, "stats": self.stats, "regimes": list(REGIMES)}

    def load(self, d):
        self.beta = float(d["beta"]); self.eps = float(d["eps"])
        self.stats = {r: dict(v) for r, v in d["stats"].items()}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pop = PopArtNormalizer()
    clean = rng.normal(5.0, 2.0, 5000)
    imperf = rng.normal(-3.0, 6.0, 5000)
    pop.update(clean, "clean_A")
    pop.update(imperf, "imperfect_B")
    print("clean_A stats", {k: round(v, 3) for k, v in pop.stats["clean_A"].items()})
    print("imperfect_B stats", {k: round(v, 3) for k, v in pop.stats["imperfect_B"].items()})
    n = pop.normalize(np.array([5.0]), "clean_A")
    d = pop.denormalize(n, "clean_A")
    assert abs(float(d[0]) - 5.0) < 0.5
    assert abs(pop.stats["clean_A"]["mean"] - 5.0) < 0.5
    assert abs(pop.stats["imperfect_B"]["mean"] - (-3.0)) < 1.0
    print("POPART TEST PASS")


