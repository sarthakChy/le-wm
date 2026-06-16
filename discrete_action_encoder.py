"""DiscreteActionEncoder — encodes a sequence of discrete token-ID actions.

Interface
---------
Input:  x  [B, T, L]  int64   — B=batch, T=timesteps, L=tokens per action step
Output: y  [B, T, D]  float   — D=embed_dim

Design notes
------------
* Positional embeddings are learned over the **L** (token within one action)
  dimension, NOT over T (time). T can grow arbitrarily during rollout.
* The inner nn.TransformerEncoder operates on the L dimension:
    shape inside encoder: [B*T, L, D]
  This keeps T as a pure batch dimension so rollout of arbitrary length works.
* Mean-pool over non-padding positions. Denominator clamped to ≥1 to avoid NaN
  on all-pad inputs.
* No dependency on GameAgent's tokenizer at runtime — only pad_id is needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DiscreteActionEncoder(nn.Module):
    """Encodes discrete action token sequences to continuous embeddings.

    Args:
        vocab_size:  Total number of token IDs (must cover all IDs in data).
        embed_dim:   Output embedding dimension (D).
        max_seq_len: Maximum number of tokens per single action step (L).
                     Used only to size the learned positional embedding table.
                     Inputs with L' <= max_seq_len work without recomputing.
        num_layers:  Number of TransformerEncoder layers.
        nhead:       Number of attention heads.
        mlp_dim:     Feed-forward hidden dim inside each Transformer layer.
        pad_id:      Token ID used for padding (ignored in mean-pool).
        dropout:     Dropout probability applied inside Transformer layers.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        max_seq_len: int = 128,
        num_layers: int = 2,
        nhead: int = 4,
        mlp_dim: int = 512,
        pad_id: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

        # Token embedding (over vocab)
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)

        # Learned positional embedding over L (tokens per action), NOT over T
        # Shape: [1, max_seq_len, embed_dim] — broadcast over B*T
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        # Small Transformer encoder operating on the L dimension
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,   # expects [batch, seq, dim]
            norm_first=True,    # pre-LN is more stable
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,  # avoid deprecation warning with masks
        )

        # Final projection (LayerNorm → Linear) to embed_dim
        self.out_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, L] int64 — token IDs

        Returns:
            [B, T, embed_dim] float
        """
        if x.dim() != 3:
            raise ValueError(
                f"DiscreteActionEncoder expects rank-3 input [B, T, L], got shape {x.shape}"
            )

        B, T, L = x.shape
        x = x.long()

        # Flatten time into batch for the inner Transformer: [B*T, L]
        x_flat = x.reshape(B * T, L)

        # Padding mask: True where the token is pad — [B*T, L]
        pad_mask = x_flat.eq(self.pad_id)  # True = ignore

        # Token + positional embeddings — positional emb over L
        tok = self.token_emb(x_flat)                      # [B*T, L, D]
        pos = self.pos_emb[:, :L, :]                      # [1,   L, D]
        h = tok + pos                                      # [B*T, L, D]

        # Transformer over L (with padding mask)
        h = self.transformer(h, src_key_padding_mask=pad_mask)  # [B*T, L, D]

        # Mean-pool over non-padding positions
        # non_pad: [B*T, L, 1]  float, 1.0 where NOT pad
        non_pad = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * non_pad).sum(dim=1)                  # [B*T, D]
        denom = non_pad.sum(dim=1).clamp(min=1.0)          # [B*T, 1]
        pooled = pooled / denom                            # [B*T, D]

        # Project and reshape back to [B, T, D]
        out = self.out_proj(pooled)                        # [B*T, D]
        out = out.reshape(B, T, self.embed_dim)            # [B,  T, D]
        return out
