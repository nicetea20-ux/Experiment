"""Experimental integrated temporal-memory core for DYN-3.

This is an original prototype inspired by published CMM and CfC/LTC principles.
It is not a language model and does not claim autonomous cognition. The explicit
advance_internal method makes the no-observation transition testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_STATE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class TemporalMemoryState:
    """The complete recurrent state passed between cognitive steps."""

    active: Tensor  # [batch, model_dim]
    short_term: Tensor  # [batch, stm_slots, model_dim]
    long_term: Tensor  # [batch, ltm_slots, model_dim]
    elapsed: Tensor  # [batch, 1]
    signature: str

    def detached_checkpoint(self) -> dict[str, Any]:
        """Return a portable, CPU-only checkpoint without autograd history."""
        return {
            "format_version": _STATE_FORMAT_VERSION,
            "signature": self.signature,
            "active": self.active.detach().to(device="cpu", copy=True),
            "short_term": self.short_term.detach().to(device="cpu", copy=True),
            "long_term": self.long_term.detach().to(device="cpu", copy=True),
            "elapsed": self.elapsed.detach().to(device="cpu", copy=True),
        }

    def to(self, device: torch.device | str) -> TemporalMemoryState:
        """Move a state to a device without changing its values."""
        return TemporalMemoryState(
            active=self.active.to(device=device),
            short_term=self.short_term.to(device=device),
            long_term=self.long_term.to(device=device),
            elapsed=self.elapsed.to(device=device),
            signature=self.signature,
        )


class _MemoryTransformerBlock(nn.Module):
    """Shared self-attention update over active, STM and LTM tokens."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_feed_forward = nn.LayerNorm(model_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, model_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.norm_attention(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        tokens = tokens + self.dropout(attended)
        return tokens + self.dropout(self.feed_forward(self.norm_feed_forward(tokens)))


class TemporalMemoryCore(nn.Module):
    """CMM-inspired matrix memory with an explicit continuous-time transition.

    advance_observation incorporates an external observation embedding.
    advance_internal updates the same shared state without an observation;
    it uses an internally supplied drive or a learned endogenous default drive.

    The core exposes a context readout for a later bidirectional language bridge,
    but does not implement that bridge in this first prototype.
    """

    def __init__(
        self,
        input_dim: int,
        drive_dim: int,
        model_dim: int = 64,
        stm_slots: int = 8,
        ltm_slots: int = 16,
        num_heads: int = 4,
        memory_layers: int = 1,
        dropout: float = 0.0,
        min_time_constant: float = 1e-3,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or drive_dim <= 0 or model_dim <= 0:
            raise ValueError("input_dim, drive_dim and model_dim must be positive")
        if stm_slots <= 0 or ltm_slots <= 0 or memory_layers <= 0:
            raise ValueError("memory slots and memory_layers must be positive")
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if min_time_constant <= 0:
            raise ValueError("min_time_constant must be positive")

        self.input_dim = input_dim
        self.drive_dim = drive_dim
        self.model_dim = model_dim
        self.stm_slots = stm_slots
        self.ltm_slots = ltm_slots
        self.min_time_constant = float(min_time_constant)
        self._signature = (
            f"temporal-memory-v1:{input_dim}:{drive_dim}:{model_dim}:"
            f"{stm_slots}:{ltm_slots}:{num_heads}:{memory_layers}:"
            f"{float(dropout).hex()}:{float(min_time_constant).hex()}"
        )

        self.observation_projection = nn.Linear(input_dim, model_dim)
        self.drive_projection = nn.Linear(drive_dim, model_dim)
        self.observation_type = nn.Parameter(torch.zeros(1, model_dim))
        self.internal_type = nn.Parameter(torch.zeros(1, model_dim))
        self.default_internal_drive = nn.Parameter(torch.zeros(1, drive_dim))

        self.initial_active = nn.Parameter(torch.zeros(1, model_dim))
        self.initial_stm = nn.Parameter(torch.zeros(1, stm_slots, model_dim))
        self.initial_ltm = nn.Parameter(torch.randn(1, ltm_slots, model_dim) * 0.02)

        total_tokens = 1 + ltm_slots + stm_slots
        self.position_embedding = nn.Parameter(torch.randn(1, total_tokens, model_dim) * 0.02)
        self.memory_blocks = nn.ModuleList(
            [_MemoryTransformerBlock(model_dim, num_heads, dropout) for _ in range(memory_layers)]
        )

        transition_input_dim = model_dim * 2 + 1
        self.transition_candidate = nn.Sequential(
            nn.Linear(transition_input_dim, model_dim),
            nn.Tanh(),
        )
        self.transition_time_constant = nn.Linear(transition_input_dim, model_dim)

        self.read_query = nn.Linear(model_dim, model_dim)
        self.read_attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.read_norm = nn.LayerNorm(model_dim)

    def initialize_state(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TemporalMemoryState:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        parameter = self.initial_active
        target_device = parameter.device if device is None else torch.device(device)
        if target_device != parameter.device:
            raise ValueError(
                "device must match the module parameters; convert the module with core.to(device=...)."
            )
        target_dtype = parameter.dtype if dtype is None else dtype
        if target_dtype != parameter.dtype:
            raise ValueError(
                "dtype must match the module parameters; convert the module with core.to(dtype=...)."
            )
        active = self.initial_active.to(device=target_device, dtype=target_dtype).expand(batch_size, -1)
        stm = self.initial_stm.to(device=target_device, dtype=target_dtype).expand(
            batch_size, -1, -1
        )
        ltm = self.initial_ltm.to(device=target_device, dtype=target_dtype).expand(
            batch_size, -1, -1
        )
        elapsed = torch.zeros(batch_size, 1, device=target_device, dtype=target_dtype)
        return TemporalMemoryState(
            active=active,
            short_term=stm,
            long_term=ltm,
            elapsed=elapsed,
            signature=self._signature,
        )

    def restore_state(
        self,
        checkpoint: dict[str, Any],
        *,
        device: torch.device | str | None = None,
    ) -> TemporalMemoryState:
        """Restore a previously detached checkpoint and validate its layout."""
        if checkpoint.get("format_version") != _STATE_FORMAT_VERSION:
            raise ValueError("Unsupported temporal-memory state format_version")
        if checkpoint.get("signature") != self._signature:
            raise ValueError("Temporal-memory checkpoint does not match this core configuration")
        required = ("active", "short_term", "long_term", "elapsed")
        if any(name not in checkpoint for name in required):
            raise ValueError("Temporal-memory checkpoint is missing state tensors")
        target_device = self.initial_active.device if device is None else torch.device(device)
        state = TemporalMemoryState(
            active=torch.as_tensor(checkpoint["active"], device=target_device),
            short_term=torch.as_tensor(checkpoint["short_term"], device=target_device),
            long_term=torch.as_tensor(checkpoint["long_term"], device=target_device),
            elapsed=torch.as_tensor(checkpoint["elapsed"], device=target_device),
            signature=self._signature,
        )
        self._validate_state(state)
        return state

    def _validate_state(self, state: TemporalMemoryState) -> None:
        if state.signature != self._signature:
            raise ValueError("state belongs to a different temporal-memory core configuration")
        parameter = next(self.parameters())
        if state.active.device != parameter.device or state.active.dtype != parameter.dtype:
            raise ValueError("state device/dtype must match the temporal-memory core parameters")
        if state.active.ndim != 2 or state.active.shape[-1] != self.model_dim:
            raise ValueError("state.active must have shape [batch, model_dim]")
        batch_size = state.active.shape[0]
        expected = {
            "short_term": (batch_size, self.stm_slots, self.model_dim),
            "long_term": (batch_size, self.ltm_slots, self.model_dim),
            "elapsed": (batch_size, 1),
        }
        for name, shape in expected.items():
            value = getattr(state, name)
            if tuple(value.shape) != shape:
                raise ValueError(f"state.{name} must have shape {shape}, got {tuple(value.shape)}")
        tensors = (state.active, state.short_term, state.long_term, state.elapsed)
        if any(value.device != state.active.device for value in tensors):
            raise ValueError("all state tensors must be on the same device")
        if any(value.dtype != state.active.dtype for value in tensors):
            raise ValueError("all state tensors must have the same dtype")

    def _normalize_delta_t(self, delta_t: float | Tensor, state: TemporalMemoryState) -> Tensor:
        if isinstance(delta_t, Tensor):
            dt = delta_t.to(device=state.active.device, dtype=state.active.dtype)
        else:
            dt = torch.tensor(delta_t, device=state.active.device, dtype=state.active.dtype)
        if dt.ndim == 0:
            dt = dt.reshape(1, 1).expand(state.active.shape[0], 1)
        elif dt.ndim == 1:
            dt = dt.reshape(-1, 1)
        if tuple(dt.shape) == (1, 1) and state.active.shape[0] > 1:
            dt = dt.expand(state.active.shape[0], 1)
        if tuple(dt.shape) != (state.active.shape[0], 1):
            raise ValueError("delta_t must be scalar, [batch] or [batch, 1]")
        if not torch.isfinite(dt).all().item() or (dt <= 0).any().item():
            raise ValueError("delta_t values must be finite and strictly positive")
        return dt

    def _update_memories(
        self,
        state: TemporalMemoryState,
        incoming_token: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        new_stm = torch.cat(
            (state.short_term[:, 1:, :], incoming_token.unsqueeze(1)),
            dim=1,
        )
        tokens = torch.cat((state.active.unsqueeze(1), state.long_term, new_stm), dim=1)
        tokens = tokens + self.position_embedding.to(dtype=tokens.dtype, device=tokens.device)
        for block in self.memory_blocks:
            tokens = block(tokens)
        active = tokens[:, 0, :]
        ltm_start = 1
        ltm_end = ltm_start + self.ltm_slots
        long_term = tokens[:, ltm_start:ltm_end, :]
        short_term = tokens[:, ltm_end:, :]
        return active, short_term, long_term

    def _continuous_transition(self, active: Tensor, drive: Tensor, delta_t: Tensor) -> Tensor:
        time_feature = torch.log1p(delta_t.clamp_min(self.min_time_constant))
        joined = torch.cat((active, drive, time_feature), dim=-1)
        candidate = self.transition_candidate(joined)
        time_constant = F.softplus(self.transition_time_constant(joined)) + self.min_time_constant
        decay = torch.exp(-delta_t / time_constant)
        return decay * active + (1.0 - decay) * candidate

    def advance_observation(
        self,
        state: TemporalMemoryState,
        observation: Tensor,
        delta_t: float | Tensor = 1.0,
    ) -> TemporalMemoryState:
        """Incorporate one external observation embedding and update shared state."""
        self._validate_state(state)
        if observation.ndim != 2 or observation.shape != (state.active.shape[0], self.input_dim):
            raise ValueError("observation must have shape [batch, input_dim]")
        observation = observation.to(device=state.active.device, dtype=state.active.dtype)
        if not torch.isfinite(observation).all().item():
            raise ValueError("observation values must be finite")
        dt = self._normalize_delta_t(delta_t, state)
        event_token = self.observation_projection(observation) + self.observation_type
        active, stm, ltm = self._update_memories(state, event_token)
        drive = self.drive_projection(self.default_internal_drive.expand(state.active.shape[0], -1))
        next_active = self._continuous_transition(active, drive, dt)
        return TemporalMemoryState(
            active=next_active,
            short_term=stm,
            long_term=ltm,
            elapsed=state.elapsed + dt,
            signature=self._signature,
        )

    def advance_internal(
        self,
        state: TemporalMemoryState,
        internal_drive: Tensor | None = None,
        delta_t: float | Tensor = 1.0,
    ) -> TemporalMemoryState:
        """Advance shared neural state without an external observation/text input.

        internal_drive represents an endogenous, typed signal such as active
        goal pressure, unresolved prediction error, uncertainty or a contradiction
        flag. When omitted, a learned default drive is used.
        """
        self._validate_state(state)
        batch_size = state.active.shape[0]
        if internal_drive is None:
            drive_input = self.default_internal_drive.expand(batch_size, -1)
        else:
            if internal_drive.ndim != 2 or internal_drive.shape != (batch_size, self.drive_dim):
                raise ValueError("internal_drive must have shape [batch, drive_dim]")
            drive_input = internal_drive.to(device=state.active.device, dtype=state.active.dtype)
        if not torch.isfinite(drive_input).all().item():
            raise ValueError("internal_drive values must be finite")
        dt = self._normalize_delta_t(delta_t, state)
        drive = self.drive_projection(drive_input)
        internal_token = drive + self.internal_type
        active, stm, ltm = self._update_memories(state, internal_token)
        next_active = self._continuous_transition(active, drive, dt)
        return TemporalMemoryState(
            active=next_active,
            short_term=stm,
            long_term=ltm,
            elapsed=state.elapsed + dt,
            signature=self._signature,
        )

    def read_context(self, state: TemporalMemoryState, query: Tensor | None = None) -> Tensor:
        """Read an integrated context vector from the shared STM/LTM state."""
        self._validate_state(state)
        memory = torch.cat((state.long_term, state.short_term), dim=1)
        if query is None:
            query_vector = state.active
        else:
            if query.shape != (state.active.shape[0], self.model_dim):
                raise ValueError("query must have shape [batch, model_dim]")
            query_vector = query.to(device=state.active.device, dtype=state.active.dtype)
        projected_query = self.read_query(query_vector).unsqueeze(1)
        context, _ = self.read_attention(
            projected_query,
            memory,
            memory,
            need_weights=False,
        )
        return self.read_norm(context.squeeze(1) + query_vector)
