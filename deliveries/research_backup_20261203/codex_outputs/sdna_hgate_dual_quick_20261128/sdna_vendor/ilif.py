import torch
import torch.nn as nn

__all__ = ['MultiStepMultiSpikeNode']


class _MultiSpikeFn(torch.autograd.Function):
    """Integer spike with clipped straight-through gradient (SDT-V3 `multispike`)."""

    @staticmethod
    def forward(ctx, x, lens):
        ctx.save_for_backward(x)
        ctx.lens = lens
        return torch.floor(torch.clamp(x, 0.0, float(lens)) + 0.5)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        mask = (x > 0) & (x < ctx.lens)          # matches V3: (0 < input) & (input < lens)
        return grad_output * mask.to(grad_output.dtype), None


class MultiStepMultiSpikeNode(nn.Module):
    """Drop-in for MultiStepLIFNode that fires integer spikes (SFA).

    Args:
        D: integer firing level (V3 calls it Norm/T; default 4). A neuron emits
           0..D spikes per timestep; output is divided by D back into [0, 1].
        v_threshold: folded in as input gain (1/v_threshold). Mirrors the
           per-neuron thresholds this repo sets on its LIF nodes.
        membrane: if True, integrate over the leading time axis with integer
           soft reset. Default False = stateless V3 `Multispike`.
        leaky: membrane integration type (only used when membrane=True).
           True  => LIF-SR: mem += (x - mem)/tau, integer firing + soft reset.
           False => IF-SR:  mem += x (no leak) + soft reset.
        tau: leak constant for the LIF-SR variant.
        detach_reset: detach the soft-reset term.
    """

    def __init__(self, D=4, v_threshold=1.0, membrane=False, leaky=True,
                 tau=2.0, detach_reset=True):
        super().__init__()
        assert int(D) >= 1, "D (integer firing level) must be >= 1"
        self.D = int(D)
        self.v_threshold = float(v_threshold)
        self.membrane = bool(membrane)
        self.leaky = bool(leaky)
        self.tau = float(tau)
        self.detach_reset = bool(detach_reset)

    def _fire(self, x):
        if self.v_threshold != 1.0:
            x = x / self.v_threshold
        return _MultiSpikeFn.apply(x, self.D) / self.D

    def forward(self, x):
        if not self.membrane:
            return self._fire(x)
        # Integer-LIF: leaky integrate over the leading (time) axis, integer
        # firing, soft reset by the fired count. Membrane state is local to this
        # forward (the whole [T, ...] sequence arrives at once), so there is no
        # cross-batch state and functional.reset_net is a safe no-op.
        mem = torch.zeros_like(x[0])
        out = []
        for t in range(x.shape[0]):
            if self.leaky:
                mem = mem + (x[t] - mem) / self.tau   # LIF-SR (leaky integrate)
            else:
                mem = mem + x[t]                       # IF-SR (pure integrate, no leak)
            s = _MultiSpikeFn.apply(mem / self.v_threshold, self.D)
            reset = s * self.v_threshold
            mem = mem - (reset.detach() if self.detach_reset else reset)
            out.append(s / self.D)
        return torch.stack(out, dim=0)

    def extra_repr(self):
        return (f"D={self.D}, v_threshold={self.v_threshold}, "
                f"membrane={self.membrane}, leaky={self.leaky}")
