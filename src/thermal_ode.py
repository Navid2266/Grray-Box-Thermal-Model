"""Physics-based thermal ODE for a 4-zone RC building model."""

import torch
from torchdiffeq import odeint


class ThermalODEFunc(torch.nn.Module):
    """State-space thermal ODE for a 4-zone building with envelope and shared-wall nodes.

    The building thermal network uses the electrical analogy:
      - R values [K/W] represent thermal resistances between nodes
      - C values [J/K] represent thermal capacitances of each node

    State vector T (12 elements):
        indices 0–3  : indoor zone temperatures  T_in1, T_in2, T_in3, T_in4
        indices 4–7  : outer-envelope node temps T_e1,  T_e2,  T_e3,  T_e4
        indices 8–11 : shared-wall node temps    T_e21, T_e23, T_e31, T_e41

    Dynamics:
        dT/dt = C⁻¹ · (A · T + B · [T_a, T_aeq])

    where T_a is the outdoor temperature and T_aeq = T_a + solar_factor · Q_irradiation
    accounts for solar gains through opaque surfaces.

    Resistance naming convention:
        R_in_eN  : indoor zone N ↔ its outer envelope node
        R_e_aN   : outer envelope node N ↔ ambient
        R_in_aN  : indoor zone N ↔ ambient (e.g. windows/infiltration)
        R_in_eNM : shared-wall node between zone N and zone M ↔ zone N
        R_e_aNM  : shared-wall node between zone N and zone M ↔ zone M

    Args:
        R_values       : list/tensor of 20 resistance values (order matches naming above)
        C_values       : list/tensor of 12 capacitance values
        T_out_series   : 1-D array of outdoor temperatures at TIMESTEP_SECONDS intervals
        start_time     : simulation window start [s]
        end_time       : simulation window end [s]
        Q_irradiation  : solar irradiance [W/m²]
        solar_factor   : fraction of irradiance added to equivalent outdoor temperature
        timestep       : measurement interval [s]
    """

    def __init__(self, R_values, C_values, T_out_series,
                 start_time: float, end_time: float,
                 Q_irradiation: float = 100, solar_factor: float = 0.2,
                 timestep: float = 600):
        super().__init__()
        self.C_values      = C_values
        self.T_out_series  = T_out_series
        self.start_time    = start_time
        self.end_time      = end_time
        self.Q_irradiation = Q_irradiation
        self.solar_factor  = solar_factor
        self.timestep      = timestep

        (R_in_e1, R_in_e2, R_in_e3, R_in_e4,
         R_e_a1,  R_e_a2,  R_e_a3,  R_e_a4,
         R_in_a1, R_in_a2, R_in_a3, R_in_a4,
         R_in_e21, R_in_e23, R_in_e31, R_in_e41,
         R_e_a21,  R_e_a23,  R_e_a31,  R_e_a41) = R_values

        self.A = torch.tensor([
            # Row: T_in1
            [-1/R_in_e21 - 1/R_in_e1 - 1/R_in_e41 - 1/R_in_e31 - 1/R_in_a1,
              0, 0, 0,
              1/R_in_e1, 0, 0, 0,
              1/R_in_e21, 0, 1/R_in_e31, 1/R_in_e41],
            # Row: T_in2
            [0,
             -1/R_in_a2 - 1/R_in_e2 - 1/R_in_e23 - 1/R_e_a21,
              0, 0,
              0, 1/R_in_e2, 0, 0,
              1/R_e_a21, 1/R_in_e23, 0, 0],
            # Row: T_in3
            [0, 0,
             -1/R_e_a23 - 1/R_in_a3 - 1/R_e_a31 - 1/R_in_e3,
              0,
              0, 0, 1/R_in_e3, 0,
              0, 1/R_e_a23, 1/R_e_a31, 0],
            # Row: T_in4
            [0, 0, 0,
             -1/R_in_e4 - 1/R_in_a4 - 1/R_e_a41,
              0, 0, 0, 1/R_in_e4,
              0, 0, 0, 1/R_e_a41],
            # Row: T_e1
            [1/R_in_e1, 0, 0, 0, -1/R_in_e1 - 1/R_e_a1, 0, 0, 0, 0, 0, 0, 0],
            # Row: T_e2
            [0, 1/R_in_e2, 0, 0, 0, -1/R_in_e2 - 1/R_e_a2, 0, 0, 0, 0, 0, 0],
            # Row: T_e3
            [0, 0, 1/R_in_e3, 0, 0, 0, -1/R_in_e3 - 1/R_e_a3, 0, 0, 0, 0, 0],
            # Row: T_e4
            [0, 0, 0, 1/R_in_e4, 0, 0, 0, -1/R_in_e4 - 1/R_e_a4, 0, 0, 0, 0],
            # Row: T_e21
            [1/R_in_e21, 1/R_e_a21, 0, 0, 0, 0, 0, 0, -1/R_in_e21 - 1/R_e_a21, 0, 0, 0],
            # Row: T_e23
            [0, 1/R_in_e23, 1/R_e_a23, 0, 0, 0, 0, 0, 0, -1/R_in_e23 - 1/R_e_a23, 0, 0],
            # Row: T_e31
            [1/R_in_e31, 0, 1/R_e_a31, 0, 0, 0, 0, 0, 0, 0, -1/R_in_e31 - 1/R_e_a31, 0],
            # Row: T_e41
            [1/R_in_e41, 0, 0, 1/R_e_a41, 0, 0, 0, 0, 0, 0, 0, -1/R_in_e41 - 1/R_e_a41],
        ], requires_grad=True)

        self.B = torch.tensor([
            [1/R_in_a1, 0], [1/R_in_a2, 0], [1/R_in_a3, 0], [1/R_in_a4, 0],
            [0, 1/R_e_a1], [0, 1/R_e_a2], [0, 1/R_e_a3], [0, 1/R_e_a4],
            [0, 0], [0, 0], [0, 0], [0, 0],
        ])

    def _outdoor_temp(self, t):
        """Linearly interpolate outdoor temperature between two measurement points."""
        idx = int(self.start_time // self.timestep)
        T0 = torch.tensor(float(self.T_out_series[idx]),     dtype=torch.float32)
        T1 = torch.tensor(float(self.T_out_series[idx + 1]), dtype=torch.float32)
        alpha = (t - self.start_time) / (self.end_time - self.start_time)
        return T0 + (T1 - T0) * alpha

    def forward(self, t, T):
        T = T.view(-1)
        C_diag = torch.tensor(
            [float(c) for c in self.C_values], dtype=torch.float32, requires_grad=True
        )
        C_inv = torch.linalg.inv(torch.diag(C_diag))

        T_a   = self._outdoor_temp(t)
        T_aeq = T_a + self.solar_factor * self.Q_irradiation
        u     = torch.stack([T_a, T_aeq])

        dTdt = C_inv @ (self.A @ T + self.B @ u)
        return dTdt.view(-1)


def simulate(R_values, C_values, initial_conditions, T_out_series,
             start_time: float, end_time: float,
             Q_irradiation: float = 100, solar_factor: float = 0.2,
             timestep: float = 600,
             method: str = 'dopri5', rtol: float = 1e-5, atol: float = 1e-7):
    """Integrate the building thermal ODE over one timestep.

    Args:
        R_values           : 20 thermal resistances (list or tensor)
        C_values           : 12 thermal capacitances (list or tensor)
        initial_conditions : 12-element array — full ODE state at start_time
        T_out_series       : 1-D array of outdoor temperatures (10-min intervals)
        start_time         : [s]
        end_time           : [s]

    Returns:
        Tensor of shape (4,) — predicted indoor zone temperatures at end_time
    """
    ode_func = ThermalODEFunc(
        R_values, C_values, T_out_series,
        start_time, end_time, Q_irradiation, solar_factor, timestep
    )
    t_span = torch.tensor([start_time, end_time], dtype=torch.float32)
    y0 = torch.tensor(initial_conditions, dtype=torch.float32).reshape(-1)

    result = odeint(ode_func, y0.requires_grad_(True), t_span,
                    method=method, rtol=rtol, atol=atol)
    return result[-1, :4]
