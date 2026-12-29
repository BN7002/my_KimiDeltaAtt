import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  


class ShortConv(nn.Module):
    def __init__(self, d_model, kernel_size, activation: nn.functional = "", residual:bool =False):
        super().__init__()
        self.kernel_size = kernel_size
        self.activation = activation
        self.residual = residual
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=self.kernel_size,
            groups=d_model,
            bias=False,
            padding=kernel_size-1
        )
    def forward(self, x: torch.Tensor):
        y = self.conv(x.transpose(1,2))
        y = y[:, : , :x.shape[1]].transpose(1, 2)

        if self.activation == "silu":
            y = F.silu(y)
        if self.residual:
            y = y + x
        return y


class UT_transform(nn.Module):
    def __init__(self, ):
        super().__init__()

    def forward(self, x):
        pass
class KDA(nn.Module):
    def __init__(self, d_k, d_x, d_v, alpha_rank, kernel_size, channel_size):
        super().__init__()
        self.register_buffer("g_min", torch.tensor([-5.0]))
        self.kernel_size = kernel_size
        self.channel_size = channel_size
        self.chunk_size = 4
        self.d_k = d_k
        self.d_x = d_x
        self.d_v = d_v
        # self.d_bottleneck = d_bn

        in_scale = d_x ** 0.5
        alpha_scale = alpha_rank ** 0.5
        self.sh_conv_query = ShortConv(d_k, kernel_size=self.kernel_size)
        self.sh_conv_key = ShortConv(d_k, kernel_size=self.kernel_size)
        self.sh_conv_value = ShortConv(d_v, kernel_size=self.kernel_size)
        self.W_query = nn.Parameter(torch.randn(d_k, d_x) / in_scale)
        self.W_key = nn.Parameter(torch.randn(d_k, d_x) / in_scale)
        self.W_value = nn.Parameter(torch.randn(d_v, d_x) / in_scale)
        self.W_beta = nn.Parameter(torch.randn(1, d_x) / in_scale)
        self.alpha_rank = alpha_rank
        self.W_alpha_down = nn.Parameter(torch.randn(alpha_rank, d_x) / in_scale)
        self.W_alpha_up = nn.Parameter(torch.randn(d_k, alpha_rank) / alpha_scale)
        self.b_alpha = nn.Parameter(torch.zeros(d_k))
        self.A_h_log = nn.Parameter(torch.zeros(1, 1))
        # self.UT_transform = UT_transform() # jeszcze nie zrobione


        # self.S_t = torch.zeros(d_k, d_v)
    def make_activations(self, x):
        # (2)
        q_t = torch.matmul(self.W_query, x.transpose(-2, -1)).transpose(-2, -1)
        q_t = F.normalize(F.silu(self.sh_conv_query(q_t)), dim=-1)
        k_t = torch.matmul(self.W_key, x.transpose(-2, -1)).transpose(-2, -1)
        k_t = F.normalize(F.silu(self.sh_conv_key(k_t)), dim=-1)

        v_t = torch.matmul(self.W_value, x.transpose(-2, -1)).transpose(-2, -1)
        v_t = F.silu(self.sh_conv_value(v_t))
        Beta_t = torch.matmul(self.W_beta, x.transpose(-2, -1)).transpose(-2, -1)
        Beta_t = F.sigmoid(Beta_t)
        z_t = torch.matmul(self.W_alpha_down, x.transpose(-2, -1))
        # print(f"{z_t.shape}")
        z_t = torch.matmul(self.W_alpha_up, z_t).transpose(-2, -1)
        z_t = z_t + self.b_alpha
        # (4)
        
        # (5)
        g_t = self.g_min * torch.sigmoid(torch.exp(self.A_h_log) * z_t)

        #self.g_min*F.sigmoid( torch.exp(torch.mul(torch.exp(self.A_h), z_t)))
        alfa_t = torch.exp(g_t)
        # print(f"alfa_t", alfa_t.shape)
        # print(f"z_t", z_t.shape)
        return q_t, k_t, v_t, Beta_t, alfa_t

    def S_update(self, x, S_in):
        return self.forward(x, S_in)

    def forward(self, x, S_in=None):
        B, L, _ = x.shape
        q, k, v, beta, alpha = self.make_activations(x)

        outs = []
        S = x.new_zeros(B, self.d_k, self.d_v) if S_in is None else S_in
        for t in range(L):
            S = alpha[:, t].unsqueeze(-1) * S
            k_t, v_t, q_t, b_t = k[:, t], v[:, t], q[:, t], beta[:, t]
            v_pred = torch.einsum("bdv,bd->bv", S, k_t)
            delta = b_t * (v_t - v_pred)
            S = S + torch.einsum("bd,bv->bdv", k_t, delta)
            outs.append(torch.einsum("bdv,bd->bv", S, q_t))

        return torch.stack(outs, dim=1), S


def stats(name, x):
    print(
        f"{name:12s}",
        "shape=", tuple(x.shape),
        "finite=", torch.isfinite(x).all().item(),
        "nan=", torch.isnan(x).any().item(),
        "inf=", torch.isinf(x).any().item(),
        "min=", x.nan_to_num().min().item(),
        "max=", x.nan_to_num().max().item(),
    )



# DIM = 16
# L = 4

# conv = ShortConv(DIM, 4, "silu", False)

# x = torch.randn(1, L, DIM)
# y = conv(x)
# print(x, y)
D_K = 128
D_X = 1024
D_V = 128
alpha_rank = 64
kda = KDA(d_k=D_K, d_x=D_X, d_v=D_V,alpha_rank=alpha_rank, kernel_size=4, channel_size=4)

x = torch.randn(2, 16, D_X)

y, s_t = kda(x)
stats("y", y)
stats("s_t", s_t)
# print(y.shape)

