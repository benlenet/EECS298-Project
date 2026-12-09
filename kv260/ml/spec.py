"""Phase 3 model variants: S0 generalist, S1 independent specialists, S2 shared-core specialists,
S3 noise-conditioned single model (control).

One GRU with parameters split into groups that a specialist may own:
  core      w_hh (3H, H) recurrent weights
  input     w_ih (3H, D)
  bias      b_ih, b_hh (3H each)
  io        in_gain, in_off (scalars applied to x), readout weights and bias
  delta     U (3H, r), V (r, H): w_hh + U V  (rank-r specialist of the recurrent weights)
  cond      extra input column carrying nu/8, i.e. a nu-dependent gate bias (S3)
Payload accounting: `payload_words(groups)` counts the parameters a specialist replaces.
"""
import torch
import torch.nn as nn

GROUPS = dict(core=("w_hh",), input=("w_ih",), bias=("b_ih", "b_hh"), io=("in_gain", "in_off", "ro_w", "ro_b"),
              delta=("U", "V"), cond=("w_inu",))
SPEC_SETS = {
    "all": ("core", "input", "bias", "io", "delta", "cond"),
    "s2a": ("input", "bias", "io"),            # recurrent weights frozen
    "s2b": ("bias", "io"),                     # recurrent and input weights frozen
    "s2r": ("input", "bias", "io", "delta"),   # plus rank-r delta on w_hh
    "readout": ("io",),                        # only readout and input scale (smallest payload)
}


class SpecGRU(nn.Module):
    def __init__(self, H, D=1, out="softplus", rank=0, cond=False, bias0=None):
        super().__init__()
        self.H, self.D, self.out, self.rank, self.cond, self.needs_nu = H, D, out, rank, cond, cond
        self.w_ih = nn.Parameter(torch.empty(3 * H, D))
        self.w_hh = nn.Parameter(torch.empty(3 * H, H))
        self.b_ih, self.b_hh = nn.Parameter(torch.zeros(3 * H)), nn.Parameter(torch.zeros(3 * H))
        self.in_gain, self.in_off = nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))
        self.ro_w, self.ro_b = nn.Parameter(torch.empty(H)), nn.Parameter(torch.empty(1))
        for p in (self.w_ih, self.w_hh):
            nn.init.orthogonal_(p) if p.shape[1] > 1 else nn.init.xavier_uniform_(p)
        nn.init.normal_(self.ro_w, std=0.1 if out == "softplus" else 0.01)      # as ml/models/nets.py
        nn.init.constant_(self.ro_b, -4.0 if out == "softplus" else 0.018)
        if rank:
            self.U = nn.Parameter(torch.zeros(3 * H, rank))
            self.V = nn.Parameter(torch.randn(rank, H) * 0.01)
        if cond:
            self.w_inu = nn.Parameter(torch.zeros(3 * H, 1))

    def weights(self):
        wh = self.w_hh + self.U @ self.V if self.rank else self.w_hh
        wi = torch.cat([self.w_ih, self.w_inu], 1) if self.cond else self.w_ih
        return wi, wh

    CHUNK = 16384     # cuDNN refuses very long sequences (external recordings reach 97,677 frames)

    def forward(self, x, nu=None, h0=None, ret_state=False):   # (B, T) -> (B, T)
        if x.shape[1] > self.CHUNK:                              # same result: the state is carried across chunks
            outs, h = [], h0
            for a in range(0, x.shape[1], self.CHUNK):
                y, h = self.forward(x[:, a:a + self.CHUNK].contiguous(), nu, h, True)
                outs.append(y)
            y = torch.cat(outs, 1)
            return (y, h) if ret_state else y
        f = (x * self.in_gain + self.in_off).t().unsqueeze(-1)
        if self.cond:
            assert nu is not None, "noise-conditioned model needs nu"
            f = torch.cat([f, (nu / 8.0).view(1, -1, 1).expand(f.shape[0], -1, 1)], -1)
        wi, wh = self.weights()
        h0 = f.new_zeros(1, f.shape[1], self.H) if h0 is None else h0
        h, _ = torch._VF.gru(f, h0, [wi, wh, self.b_ih, self.b_hh], True, 1, 0.0, self.training, False, False)
        o = (h @ self.ro_w + self.ro_b).t()
        y = nn.functional.softplus(o) if self.out == "softplus" else torch.relu(o)
        return (y, h[-1][None]) if ret_state else y

    # --- parameter groups -----------------------------------------------------------------
    def set_trainable(self, spec):
        names = {n for g in SPEC_SETS[spec] for n in GROUPS[g]}
        for n, p in self.named_parameters():
            p.requires_grad_(n in names)

    def payload_words(self, spec):
        names = {n for g in SPEC_SETS[spec] for n in GROUPS[g]}
        return sum(p.numel() for n, p in self.named_parameters() if n in names)

    @classmethod
    def from_net(cls, state, H, D=1, out="softplus", rank=0, cond=False):
        """Initialise from a trained ml.models.nets.Net (family gru) state dict."""
        m = cls(H, D, out, rank, cond)
        with torch.no_grad():
            m.w_ih.copy_(state["rnn.weight_ih_l0"])
            m.w_hh.copy_(state["rnn.weight_hh_l0"])
            m.b_ih.copy_(state["rnn.bias_ih_l0"])
            m.b_hh.copy_(state["rnn.bias_hh_l0"])
            m.ro_w.copy_(state["readout.weight"][0])
            m.ro_b.copy_(state["readout.bias"])
        return m


def clone(m, rank=0, cond=False):
    """Copy of a generalist with a rank-r delta added (U = 0, so the copy starts as the same model)."""
    n = SpecGRU(m.H, m.D, m.out, rank, cond)
    own = dict(n.named_parameters())
    with torch.no_grad():
        for k, v in m.named_parameters():
            own[k].copy_(v)
    return n
