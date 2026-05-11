import inspect
import math
import struct
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np 
import torch
import torch.nn.functional as F
from torch import nn

# following karpathy and jameswdelancey: https://github.com/jameswdelancey/llama3.c/blob/master/model.py

@dataclass
class PEModelArgs:
    # default hyperparameters for the Llama 7B model
    point_dim: int
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    hidden_dim: Optional[int] = None
    multiple_of: int = 256  # MLP hidden layer size will be multiple of
    norm_eps: float = 1e-5
    max_seq_len: int = 2048
    dropout: float = 0.0
    order: str = "None"
    center: str = "None"


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cos = torch.cos(freqs)  # real part
    freqs_sin = torch.sin(freqs)  # imaginary part
    return freqs_cos, freqs_sin


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:

    # reshape xq and xk to match the complex representation
    xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
    xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)

    # reshape freqs_cos and freqs_sin for broadcasting
    freqs_cos = reshape_for_broadcast(freqs_cos, xq_r)
    freqs_sin = reshape_for_broadcast(freqs_sin, xq_r)

    # apply rotation using real numbers
    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
    xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos

    # flatten last two dimensions
    xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
    xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self, args: PEModelArgs):
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        assert args.n_heads % self.n_kv_heads == 0
        model_parallel_size = 1
        self.n_local_heads = args.n_heads // model_parallel_size
        self.n_local_kv_heads = self.n_kv_heads // model_parallel_size
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        # use flash attention or a manual implementation?
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print(
                "WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0"
            )
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            self.register_buffer("mask", mask)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ):
        bsz, seqlen, _ = x.shape

        # QKV
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        # RoPE relative positional embeddings
        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)

        # grouped multiquery attention: expand out keys and values
        xk = repeat_kv(xk, self.n_rep)  # (bs, seqlen, n_local_heads, head_dim)
        xv = repeat_kv(xv, self.n_rep)  # (bs, seqlen, n_local_heads, head_dim)

        # make heads into a batch dimension
        xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # flash implementation
        if self.flash:
            output = torch.nn.functional.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False, # IMPORTANT: in point encoder we want self-attention, no causal attention!
            )
        else:
            # manual implementation
            scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
            assert hasattr(self, "mask")
            scores = (
                scores + self.mask[:, :, :seqlen, :seqlen]
            )  # (bs, n_local_heads, seqlen, cache_len + seqlen)
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = torch.matmul(scores, xv)  # (bs, n_local_heads, seqlen, head_dim)

        # restore time as batch dimension and concat heads
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)

        # final projection into the residual stream
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int, dropout: float):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 4 * dim
            hidden_dim = int(2 * hidden_dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: PEModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = Attention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin):
        h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class PointEncoder(nn.Module):
    def __init__(self, params: PEModelArgs):
        super().__init__()
        self.params = params
        self.n_layers = params.n_layers

        self.cls_embedding = nn.Parameter(torch.randn(1, 1, params.dim)) # we only need a CLS token
        self.dropout = nn.Dropout(params.dropout)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(TransformerBlock(layer_id, params))
        self.norm = RMSNorm(params.dim, eps=params.norm_eps)

        self.projector = nn.Linear(params.point_dim, params.dim, bias=False)

        # some useful precompute for the RoPE relative positional embeddings
        freqs_cos, freqs_sin = precompute_freqs_cis(
            self.params.dim // self.params.n_heads, self.params.max_seq_len
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("w3.weight") or pn.endswith("wo.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * params.n_layers)
                )
        
        # report number of parameters
        print("Point Encoder number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self):
        """
        Return the number of parameters in the model.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params
        
    def _apply_point_processing(self, points, order=None, center=None):
        """
        Preprocesses points before passing them to the point encoder.

        points: np.ndarray
            A 2D NumPy array where each row is a multi-dimensional data point.

        Returns:
            np.ndarray 
            The processed points. 
        """

        # CENTERING
        if center == "mean": 
            # Step 1: For every element in the batch, compute the mean point 
            batch_means = points.mean(dim=1, keepdim=True) # Shape: (batch_size, 1, num_input_dims+num_output_dims)
            points = points - batch_means

        if center == "standardize":
            # points shape: (batch_size, num_points, num_input_dims+num_output_dims)
            # Step 1: For every element in the batch, for every dimension, compute the mean and standard deviation of the points in that dimension
            batch_means = points.mean(dim=1, keepdim=True) # Shape: (batch_size, 1, num_input_dims+num_output_dims)
            batch_stds = points.std(dim=1, keepdim=True) # Shape: (batch_size, 1, num_input_dims+num_output_dims)

            # IMPORTANT: if the sampling is uniform and the y ranges are large, then the std can go to inf in our bfloat 16 precision. -> set it to the max value of bfloat 16 range 
            if torch.any(torch.isinf(batch_stds)):
                max_val = 3.3895313892515355e+30 
                batch_stds[torch.isinf(batch_stds)] = max_val

            # Step 2: Subtract the mean and divide by the standard deviation, add a small epsilon to avoid division by zero
            points = (points - batch_means) / (batch_stds + 1e-8)

        # SORTING
        if order == "magnitude_order":
            # Step 1: Compute magnitudes of each point
            magnitudes = torch.norm(points, dim=2)  # Shape: (batch_size, num_points)
            
            # Step 2: Order points by increasing magnitude
            sorted_magnitudes, sorted_indices = torch.sort(magnitudes, dim=1)  # Shape: (batch_size, num_points)
            
            # Step 3: Reorder points using the sorted indices
            sorted_points = torch.gather(points, 1, sorted_indices.unsqueeze(2).expand_as(points))

        elif order == "squashed_magnitude_order":
            # Step 1: Compute magnitudes of each point
            magnitudes = torch.norm(points, dim=2)  # Shape: (batch_size, num_points)
            
            # Step 2: Order points by increasing magnitude
            sorted_magnitudes, sorted_indices = torch.sort(magnitudes, dim=1)  # Shape: (batch_size, num_points)
            
            # Step 3: Reorder points using the sorted indices
            sorted_points = torch.gather(points, 1, sorted_indices.unsqueeze(2).expand_as(points))

            # Step 4: Squash the points into [-1, 1] range by using tanh
            sorted_points = torch.tanh(sorted_points)

        elif order == "scaled_magnitude_order":
            # Step 1: Normalize the points
            # Compute magnitudes of each point
            magnitudes = torch.norm(points, dim=2)  # Shape: (batch_size, num_points)

            # Find the maximum magnitude for each batch
            max_magnitudes = magnitudes.max(dim=1, keepdim=True).values  # Shape: (batch_size, 1)

            # Normalize points by the maximum magnitude in the batch
            normalized_points = points / max_magnitudes.unsqueeze(2)  # Shape: (batch_size, num_points, num_dimensions)

            # Step 2: Order points by increasing magnitude
            # Sort magnitudes and get the sorting indices
            sorted_magnitudes, sorted_indices = torch.sort(magnitudes, dim=1)  # Shape: (batch_size, num_points)

            # Reorder the points using the sorted indices
            sorted_points = torch.gather(normalized_points, 1, sorted_indices.unsqueeze(2).expand_as(normalized_points))
        else: 
            # no sorting
            sorted_points = points

        return sorted_points

    def forward(self, points):
        _bsz, seqlen, point_dim = points.shape

        # point preprocessing
        points = self._apply_point_processing(points, order=self.params.order , center=self.params.center)

        # point projection
        point_emb = self.projector(points)

        # get embedding of the cls token and prepend it
        cls_emb = self.cls_embedding.expand(_bsz, -1, -1)  # Shape: (_bsz, 1, params.dim), expand to cls embedding to batch size
        h = torch.cat([cls_emb, point_emb], dim=1)

        h = self.dropout(h)

        # Adjust positional encodings to include CLS token
        freqs_cos = self.freqs_cos[:seqlen + 1] 
        freqs_sin = self.freqs_sin[:seqlen + 1]

        for layer in self.layers:
            h = layer(h, freqs_cos, freqs_sin)
        h = self.norm(h)

        # # get the embedding of the cls token
        cls_emb = h[:, 0, :]

        # return cls token embedding and all point embeddings
        return cls_emb, h

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer
