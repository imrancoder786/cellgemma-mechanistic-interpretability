"""Shared CellGemma-E4B loader, official prompt helpers, ExpressionDecoder, and activation hook manager."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)

_MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]


class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage 2 MLP expression reconstruction decoder."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_hf_json(filename: str, repo_id: str = MODEL_ID) -> dict:
    with open(hf_hub_download(repo_id, filename), encoding="utf-8") as f:
        return json.load(f)


def load_decoder(name: str, repo_id: str = MODEL_ID) -> tuple[ExpressionDecoder, dict[str, float]]:
    cfg = load_hf_json(f"decoders/{name}/config.json", repo_id=repo_id)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(repo_id, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json", repo_id=repo_id)
    return decoder.eval(), mean_deltas


def load_control_cell(
    controls_data: dict, dataset: str, cell_idx: int, mean_deltas: dict[str, float]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    controls = controls_data[dataset]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def build_source_sentence(expr: np.ndarray, gene_names: list[str], top_k: int = 1000) -> str:
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_prompt(
    perturbation_text: str,
    gene_names: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 1000,
) -> str:
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names, top_k=top_k)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names, top_k=top_k)}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def drug_perturbation_text(drug_name: str, smiles: str, concentration_um: float) -> str:
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration_um} uM"
    )


def parse_output_sentence(sentence: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = sentence.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct_expression(
    response_text: str,
    gene_names: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    up, down = parse_output_sentence(response_text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        features, ctrl_vals, indices = [], [], []
        for is_up, genes in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(genes):
                idx = gene_to_idx[gene]
                features.append(
                    [is_up, float(rank), float(len(up)), float(len(down))] + _MEAN_GLOBAL_TASK_ONE_HOT
                )
                ctrl_vals.append(baseline[idx])
                indices.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[indices] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr, up, down


def load_cellgemma_model(model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        dtype=dtype,
    ).eval()
    return tokenizer, model


class ReadOnlyActivationCache:
    """Non-perturbing forward hook manager capturing residual stream outputs at selected layers."""

    def __init__(self, model: nn.Module, layer_indices: list[int], token_positions: Optional[list[int]] = None):
        self.model = model
        self.layer_indices = layer_indices
        self.token_positions = token_positions
        self.activations: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def _make_hook(self, layer_idx: int) -> Callable:
        def hook(_module, _inp, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if self.token_positions is not None:
                captured = tensor[:, self.token_positions, :].detach().to(torch.float32).cpu()
            else:
                captured = tensor.detach().to(torch.float32).cpu()
            self.activations[layer_idx] = captured
            return None  # Explicitly return None so forward pass is unmodified
        return hook

    def __enter__(self):
        self.activations.clear()
        for idx in self.layer_indices:
            h = self.model.model.layers[idx].register_forward_hook(self._make_hook(idx))
            self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
