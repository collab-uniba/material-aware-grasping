"""MatFiLM — material-CONDITIONED geometry processing (FiLM), the "smart" model.

Instead of CONCATENATING the material vector next to the geometry features (where a
shared MLP has to discover the geometry x material products on its own — which it
fails to do, so raw scalars and the learned embedding TIE), we let the material
MODULATE the geometry features directly:

    FiLM (Perez et al. 2018):  out = (1 + gamma(m)) * geom_log + beta(m)

where (gamma, beta) are produced by a tiny MLP from the material conditioner m.
This natively forms the multiplicative coupling the grasp-hold physics requires
(e.g. the boundary mu*antipodal vs rho*V): gamma re-weights each geometry channel
as a function of the material, beta shifts it.

IDENTITY INIT (key): the last layer is zero-initialised so gamma = beta = 0 at
step 0 -> the model STARTS exactly as the plain additive geometry model and can
only EARN the material-modulation if it reduces the loss. This guarantees the FiLM
model is a strict superset of the concat baseline's main-effect, so it cannot do
worse for the wrong reason, and makes "FiLM vs concat" a clean comparison.

Why this is where the EMBEDDING finally has a lever: in concat, raw scalars and the
learned embedding both feed the same downstream MLP, which equalises them (the tie).
In FiLM, the conditioner's representational quality DIRECTLY sets gamma/beta — so a
nonlinear physics code (V4 hypernetwork) can shape a better modulation than raw
scalars can with a single linear projection. (Honest caveat: at full data / clean
label the label is closed-form in the raw attrs, so this edge is expected mainly in
the low-data / interaction-heavy regime — a sample-efficiency claim, not a ceiling win.)
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception as _e:  # pragma: no cover
    torch = None; nn = object  # type: ignore
    _HAS_TORCH = False


if _HAS_TORCH:

    class FiLMConditioner(nn.Module):
        """Material -> per-geometry-channel (gamma, beta); applies (1+gamma)*g + beta.

        Args:
            cond_dim: dimensionality of the material conditioner (raw scalars = K,
                      embedding = embed_dim, one-hot = n_materials).
            geom_dim: number of geometry feature channels to modulate.
            hidden:   width of the tiny conditioner MLP.

        forward(geom_log[B, geom_dim], cond[B, cond_dim]) -> [B, geom_dim]
        """

        def __init__(self, cond_dim: int, geom_dim: int, hidden: int = 16):
            super().__init__()
            self.geom_dim = int(geom_dim)
            self.net = nn.Sequential(
                nn.Linear(int(cond_dim), int(hidden)),
                nn.ReLU(inplace=True),
                nn.Linear(int(hidden), 2 * int(geom_dim)),
            )
            # IDENTITY INIT: zero the last layer so gamma=beta=0 at init.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, geom_log, cond):
            gb = self.net(cond)
            gamma = gb[:, : self.geom_dim]
            beta = gb[:, self.geom_dim:]
            return (1.0 + gamma) * geom_log + beta

        def extra_repr(self) -> str:
            return f"geom_dim={self.geom_dim}"


def _smoke_test() -> int:
    if not _HAS_TORCH:
        print("[conditioning] torch missing; module imports OK; exit 0.")
        return 0
    torch.manual_seed(0)
    B, gd, cd = 16, 8, 4
    film = FiLMConditioner(cond_dim=cd, geom_dim=gd, hidden=16)
    g = torch.randn(B, gd)
    m = torch.randn(B, cd)
    out = film(g, m)
    assert out.shape == (B, gd), out.shape
    # IDENTITY at init: gamma=beta=0 -> out == geom_log exactly
    assert torch.allclose(out, g, atol=1e-6), "identity-init FAILED (should start == geom)"
    # after a gradient step it should move (earns modulation)
    opt = torch.optim.SGD(film.parameters(), lr=1.0)
    loss = ((film(g, m) - 1.0) ** 2).mean(); loss.backward(); opt.step()
    out2 = film(g, m)
    assert not torch.allclose(out2, g, atol=1e-6), "FiLM never moves off identity"
    print("[conditioning] SMOKE OK: identity-init verified (out==geom at step 0), "
          "modulation activates after a step.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke_test())
