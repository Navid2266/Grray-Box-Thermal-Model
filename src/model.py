"""GRU-based parameter estimator for building thermal RC identification."""

import torch
import torch.nn as nn
import torch.nn.init as init


class RCModel(nn.Module):
    """Estimates thermal resistance (R) and capacitance (C) parameters from
    a short window of multi-zone temperature measurements.

    Architecture: two stacked GRU layers → dropout → fully-connected → Softplus.
    The Softplus activation guarantees all R/C outputs are strictly positive.
    C values are additionally scaled by a learnable parameter (C_scale) to match
    their physical order of magnitude (~10⁵–10⁶ J/K) without manual tuning.

    Args:
        input_size  : number of features per timestep (1 for temperature)
        hidden_size : GRU hidden state dimension
        num_R       : number of thermal resistances to predict
        num_C       : number of thermal capacitances to predict
    """

    def __init__(self, input_size: int, hidden_size: int, num_R: int, num_C: int):
        super().__init__()
        self.num_R = num_R
        self.num_C = num_C

        self.gru1     = nn.GRU(input_size, hidden_size, batch_first=True)
        self.gru2     = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout  = nn.Dropout(0.2)
        self.fc       = nn.Linear(hidden_size, num_R + num_C)
        self.softplus = nn.Softplus()
        self.C_scale  = nn.Parameter(torch.tensor(1e6))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)
        elif isinstance(m, nn.GRU):
            for name, param in m.named_parameters():
                if 'weight' in name:
                    init.xavier_uniform_(param.data)
                elif 'bias' in name:
                    param.data.fill_(0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch, seq_length, input_size * num_zones)
        Returns:
            out : (batch, num_R + num_C) — positive R and C values
        """
        out, _ = self.gru1(x)
        out = self.dropout(out)
        out, _ = self.gru2(out)
        out = self.softplus(self.fc(out[:, -1, :]))
        out[:, self.num_R:] = out[:, self.num_R:] * self.C_scale
        return out
