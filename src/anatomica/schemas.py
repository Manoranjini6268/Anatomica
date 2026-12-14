"""Experiment configuration schema: the single source of truth shared by API, CLI and UI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

ExperimentKind = Literal["inspect", "patching", "ablation", "circuit"]
HookKind = Literal["resid_pre", "attn_out", "mlp_out", "z"]


class ExperimentConfig(BaseModel):
    """A complete, reproducible description of one experiment."""

    schema_version: int = 1
    name: str = Field("Untitled experiment", max_length=200)
    kind: ExperimentKind = "patching"
    model: str = "gpt2-small"
    device: str = "cpu"
    dtype: str = "float32"
    seed: int = 0
    prepend_bos: bool = True
    top_k: int = Field(10, ge=1, le=100)

    # inspect / ablation use `prompt`; patching uses clean -> corrupt
    prompt: str | None = None
    clean_prompt: str | None = None
    corrupt_prompt: str | None = None

    target: str | None = Field(None, description="Single-token target string, e.g. ' Paris'")
    alternative: str | None = Field(None, description="Single-token alternative, e.g. ' Rome'")

    hook: HookKind = "resid_pre"
    layers: list[int] | None = None  # None = all layers
    columns: list[int] | None = None  # positions (or heads for hook 'z'); None = all
    head_positions: list[int] | None = None  # positions replaced when hook == 'z'

    # circuit exploration (A10)
    heads: list[list[int]] | None = Field(
        None, description="[layer, head] pairs to study jointly; None = top heads by patch effect"
    )
    top_heads: int = Field(6, ge=1, le=32)
    max_edges: int = Field(12, ge=0, le=64)
    joint_mode: Literal["patch", "zero"] = "patch"

    @model_validator(mode="after")
    def _check(self) -> "ExperimentConfig":
        if self.kind in ("patching", "circuit"):
            if not self.clean_prompt or not self.corrupt_prompt:
                raise ValueError(f"{self.kind} needs clean_prompt and corrupt_prompt")
        else:
            if not self.prompt:
                raise ValueError(f"{self.kind} needs prompt")
        if self.kind in ("patching", "ablation", "circuit") and (not self.target or not self.alternative):
            raise ValueError(f"{self.kind} needs target and alternative tokens")
        if self.target is not None and self.target == self.alternative:
            raise ValueError("target and alternative must differ")
        return self


class LoadModelRequest(BaseModel):
    model: str
    device: str = "cpu"
    dtype: str = "float32"


class PromptRequest(BaseModel):
    model: str
    prompt: str
    prepend_bos: bool = True
    top_k: int = Field(10, ge=1, le=100)
    device: str = "cpu"
    dtype: str = "float32"


class DecodeRequest(BaseModel):
    model: str
    ids: list[int] = Field(..., max_length=1000)
    device: str = "cpu"
    dtype: str = "float32"


class AttentionRequest(PromptRequest):
    layer: int = 0
    head: int | None = None


AnnotationLabel = Literal["hypothesis", "observation", "question", "todo"]


class AnnotationCreate(BaseModel):
    """A human note. Annotations are experimental notes, never findings computed by Anatomica."""

    text: str = Field(..., min_length=1, max_length=4000)
    label: AnnotationLabel = "observation"
    run_id: str | None = None
    target: dict | None = Field(
        None, description='What it is about, e.g. {"kind": "head", "layer": 9, "head": 6}'
    )


class SettingsUpdate(BaseModel):
    device: str | None = None
    dtype: str | None = None
    max_seq_len: int | None = None
    max_cache_mb: int | None = None
    max_queued_jobs: int | None = None
    max_sweep_cells: int | None = None
    patch_batch_size: int | None = None
    memory_budget_mb: int | None = None
