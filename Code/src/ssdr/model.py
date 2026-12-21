"""Multimodal Semi-Structured Distributional Regression (SSDR) model."""

from __future__ import annotations

from collections.abc import Iterable
import torch
import torch.nn as nn

from .distributions import BetaBinomialHead, CumulativeLinkHead, ZOIBHead
from .orthogonalization import (
    MultiModalityPHO,
    OnlineOrthogonalizationCell,
    PostHocOrthogonalizer,
    TemperatureScaler,
)


def _disable_autocast_ctx(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return torch.amp.autocast(device_type="cuda", enabled=False)


def _normalize_ortho_mode(ortho_mode: str) -> str:
    aliases = {
        "none": "none",
        "ono": "ono",
        "ono_svd_float32": "ono",
        "pho": "pho",
        "pho_phogam": "pho",
    }
    if ortho_mode not in aliases:
        raise ValueError(f"Unknown ortho_mode '{ortho_mode}'. Expected one of {sorted(aliases)}.")
    return aliases[ortho_mode]


def build_tabular_mlp(
    in_dim: int,
    hidden_dims: tuple[int, ...] = (64, 32),
    latent_dim: int = 32,
    dropout: float = 0.1,
) -> nn.Module:
    """Lightweight MLP for unstructured tabular interaction branches."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)])
        prev = h
    layers.append(nn.Linear(prev, latent_dim))
    return nn.Sequential(*layers)


class _FrozenBackbone(nn.Module):
    """Wraps a frozen feature extractor so calling .train() never mutates BatchNorm/Dropout stats."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True):
        # Always keep frozen backbone in eval mode (protects BN running stats on small T4 batches)
        super().train(False)
        self.backbone.eval()
        return self

    def forward(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)


def build_image_encoder(
    backbone_name: str = "resnet18",
    latent_dim: int = 128,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build a timm CNN/ViT leaf image encoder projecting to latent_dim."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "build_image_encoder requires 'timm'. Install it in your Colab/GPU environment."
        ) from exc

    backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
    feat_dim = backbone.num_features
    if freeze_backbone:
        backbone = _FrozenBackbone(backbone)
    proj = nn.Linear(feat_dim, latent_dim)
    return nn.Sequential(backbone, proj)


class _TransformerPooledEncoder(nn.Module):
    """Wraps a HuggingFace Transformer backbone and projects mean/CLS pooling to latent_dim."""

    def __init__(self, backbone: nn.Module, latent_dim: int, pooling: str = "mean", freeze_backbone: bool = False):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.backbone = _FrozenBackbone(backbone) if freeze_backbone else backbone
        self.pooling = pooling
        hidden = backbone.config.hidden_size
        self.proj = nn.Linear(hidden, latent_dim)

    def forward(self, text_inputs: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        if isinstance(text_inputs, dict):
            outputs = self.backbone(**text_inputs)
        else:
            outputs = self.backbone(input_ids=text_inputs)
        hidden = outputs.last_hidden_state
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        elif isinstance(text_inputs, dict) and "attention_mask" in text_inputs:
            mask = text_inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        else:
            pooled = hidden.mean(dim=1)
        return self.proj(pooled)


def build_text_encoder(
    model_name: str = "distilbert-base-uncased",
    latent_dim: int = 64,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    input_is_embedding: bool = False,
    embedding_dim: int = 768,
    pooling: str = "mean",
) -> nn.Module:
    """Build a pre-observation text encoder (Transformer backbone or cached-embedding head)."""
    if input_is_embedding:
        return build_tabular_mlp(in_dim=embedding_dim, hidden_dims=(128,), latent_dim=latent_dim)

    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:
        raise ImportError(
            "build_text_encoder with input_is_embedding=False requires 'transformers'."
        ) from exc

    if pretrained:
        backbone = AutoModel.from_pretrained(model_name)
    else:
        config = AutoConfig.from_pretrained(model_name)
        backbone = AutoModel.from_config(config)

    return _TransformerPooledEncoder(
        backbone=backbone,
        latent_dim=latent_dim,
        pooling=pooling,
        freeze_backbone=freeze_backbone,
    )


class StructuredAdditivePredictor(nn.Module):
    """Structured linear + penalized smooth predictor for K distributional parameters."""

    def __init__(
        self,
        in_features: int,
        out_params: int,
        penalty_matrix: torch.Tensor | None = None,
        lambda_scale: float = 1.0,
        bias: bool = True,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_params, bias=bias)
        self.lambda_scale = lambda_scale
        if penalty_matrix is not None:
            S = penalty_matrix.float()
            if S.ndim == 2 and S.shape != (in_features, in_features):
                raise ValueError(f"Expected 2D penalty ({in_features}, {in_features}), got {tuple(S.shape)}.")
            if S.ndim == 3 and S.shape != (out_params, in_features, in_features):
                raise ValueError(
                    f"Expected 3D penalty ({out_params}, {in_features}, {in_features}), got {tuple(S.shape)}."
                )
            if S.ndim not in (2, 3):
                raise ValueError(f"penalty_matrix must be 2D or 3D, got {S.ndim}D.")
            self.register_buffer("penalty_matrix", S)
        else:
            self.register_buffer(
                "penalty_matrix",
                torch.zeros((in_features, in_features), dtype=torch.float32),
            )

    def forward(self, x_struct: torch.Tensor) -> torch.Tensor:
        return self.linear(x_struct.float())

    def penalty_loss(self, n_train: int = 1) -> torch.Tensor:
        """Quadratic smoothness penalty scaled consistently with mini-batch mean NLL."""
        with _disable_autocast_ctx(self.linear.weight.device.type):
            if self.lambda_scale == 0.0:
                return torch.tensor(0.0, device=self.linear.weight.device)
            w = self.linear.weight.float()  # (K, P)
            S = self.penalty_matrix.float()
            if S.ndim == 2:
                quad = torch.einsum("kp,pq,kq->k", w, S, w).sum()
            else:
                quad = torch.einsum("kp,kpq,kq->k", w, S, w).sum()
            return (self.lambda_scale * quad) / float(max(n_train, 1))


class MultimodalSSDR(nn.Module):
    """Unified Multimodal SSDR network combining structured predictor and deep encoders."""

    def __init__(
        self,
        n_struct_features: int,
        unstruct_latent_dim: int,
        dist_family: str = "cumulative_link",
        num_ordinal_classes: int = 5,
        ortho_mode: str = "pho",
        penalty_matrix: torch.Tensor | None = None,
        lambda_scale: float = 1.0,
        image_encoder: nn.Module | None = None,
        text_encoder: nn.Module | None = None,
        tabular_mlp: nn.Module | None = None,
        include_intercept_in_ortho: bool = True,
    ):
        super().__init__()
        if dist_family == "cumulative_link":
            self.head = CumulativeLinkHead(num_classes=num_ordinal_classes)
        elif dist_family == "zoib":
            self.head = ZOIBHead()
        elif dist_family == "beta_binomial":
            self.head = BetaBinomialHead()
        else:
            raise ValueError(f"Unsupported dist_family: {dist_family}")

        self.dist_family = dist_family
        self.ortho_mode = _normalize_ortho_mode(ortho_mode)
        self.num_params = self.head.num_params
        self.include_intercept_in_ortho = include_intercept_in_ortho

        self.structured = StructuredAdditivePredictor(
            in_features=n_struct_features,
            out_params=self.num_params,
            penalty_matrix=penalty_matrix,
            lambda_scale=lambda_scale,
            bias=True,
        )
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.tabular_mlp = tabular_mlp
        self.unstruct_head = nn.Linear(unstruct_latent_dim, self.num_params, bias=False)
        self.ono_cell = OnlineOrthogonalizationCell(
            include_intercept=include_intercept_in_ortho and (self.structured.linear.bias is not None)
        )
        # Idempotent post-hoc orthogonalization shift buffer (P_aug, K)
        self.register_buffer("pho_alpha_", None)

    def _augment_design(self, x_struct: torch.Tensor) -> torch.Tensor:
        X32 = x_struct.float()
        if self.include_intercept_in_ortho and (self.structured.linear.bias is not None):
            ones = torch.ones((X32.shape[0], 1), device=X32.device, dtype=torch.float32)
            return torch.cat([ones, X32], dim=1)
        return X32

    def encode_unstructured(
        self,
        image: torch.Tensor | None = None,
        text_emb: torch.Tensor | dict[str, torch.Tensor] | None = None,
        x_tab_dnn: torch.Tensor | None = None,
    ) -> torch.Tensor:
        latents = []
        if image is not None and self.image_encoder is not None:
            latents.append(self.image_encoder(image))
        if text_emb is not None and self.text_encoder is not None:
            latents.append(self.text_encoder(text_emb))
        if x_tab_dnn is not None and self.tabular_mlp is not None:
            latents.append(self.tabular_mlp(x_tab_dnn))
        if not latents:
            raise ValueError("At least one unstructured modality input must be provided.")
        return torch.cat(latents, dim=1)

    @torch.no_grad()
    def fit_pho(
        self,
        batches: Iterable[dict[str, torch.Tensor | dict[str, torch.Tensor] | None]],
        penalty_matrix: torch.Tensor | None = None,
        ridge_eps: float = 1e-8,
    ) -> torch.Tensor:
        """Fit exact mini-batch Post-Hoc Orthogonalization (PHO / PHOGAM) shift alpha.

        Each item in `batches` is a dict containing 'x_struct' and the active unstructured
        keys ('image', 'text_emb', 'x_tab_dnn'). Does not mutate structured weights; the
        shift is applied idempotently at eval time so total predictions remain unchanged.
        """
        was_training = self.training
        self.eval()
        self.pho_alpha_ = None

        use_bias = self.include_intercept_in_ortho and (self.structured.linear.bias is not None)
        n_aug = self.structured.linear.in_features + (1 if use_bias else 0)
        pho = PostHocOrthogonalizer(n_struct=n_aug, n_params=self.num_params, ridge_eps=ridge_eps)

        for batch in batches:
            x_s = batch["x_struct"]
            u_hat = self.encode_unstructured(
                image=batch.get("image"),
                text_emb=batch.get("text_emb"),
                x_tab_dnn=batch.get("x_tab_dnn"),
            )
            zeta = self.unstruct_head(u_hat.float())
            X_aug = self._augment_design(x_s)
            pho.update(X_aug, zeta)

        # Pad penalty matrix with zero row/col for intercept when bias is included
        K_aug = None
        if penalty_matrix is not None:
            K = penalty_matrix.float()
            if use_bias:
                if K.ndim == 2:
                    K_aug = torch.zeros((n_aug, n_aug), dtype=torch.float32)
                    K_aug[1:, 1:] = K
                elif K.ndim == 3:
                    K_aug = torch.zeros((K.shape[0], n_aug, n_aug), dtype=torch.float32)
                    K_aug[:, 1:, 1:] = K
                else:
                    raise ValueError(f"penalty_matrix must be 2D or 3D, got {K.ndim}D.")
            else:
                K_aug = K

        alpha = pho.solve(penalty_matrix=K_aug)
        alpha_2d = alpha.reshape(n_aug, self.num_params).to(self.structured.linear.weight.device)
        self.register_buffer("pho_alpha_", alpha_2d)

        if was_training:
            self.train()
        return alpha_2d

    def reset_pho(self) -> None:
        self.pho_alpha_ = None

    def forward(
        self,
        x_struct: torch.Tensor,
        image: torch.Tensor | None = None,
        text_emb: torch.Tensor | dict[str, torch.Tensor] | None = None,
        x_tab_dnn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        eta_str = self.structured(x_struct).float()
        u_hat = self.encode_unstructured(image=image, text_emb=text_emb, x_tab_dnn=x_tab_dnn)

        if self.ortho_mode == "ono":
            u_eff = self.ono_cell(x_struct, u_hat)
        elif self.ortho_mode in ("pho", "none"):
            u_eff = u_hat.float()
        else:
            raise ValueError(f"Unknown ortho_mode: {self.ortho_mode}")

        eta_unstr = self.unstruct_head(u_eff).float()

        if (not self.training) and (self.ortho_mode == "pho") and (self.pho_alpha_ is not None):
            X_aug = self._augment_design(x_struct)
            shift = X_aug @ self.pho_alpha_.to(device=X_aug.device, dtype=torch.float32)
            eta_str = eta_str + shift
            eta_unstr = eta_unstr - shift

        eta_total = eta_str + eta_unstr
        return {
            "eta": eta_total,
            "eta_str": eta_str,
            "eta_unstr": eta_unstr,
            "u_eff": u_eff,
        }

    def encode_unstructured_dict(
        self,
        image: torch.Tensor | None = None,
        text_emb: torch.Tensor | dict[str, torch.Tensor] | None = None,
        x_tab_dnn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-modality latent tensors in canonical order."""
        parts: dict[str, torch.Tensor] = {}
        if image is not None and self.image_encoder is not None:
            parts["image"] = self.image_encoder(image).float()
        if text_emb is not None and self.text_encoder is not None:
            parts["text"] = self.text_encoder(text_emb).float()
        if x_tab_dnn is not None and self.tabular_mlp is not None:
            parts["tab_dnn"] = self.tabular_mlp(x_tab_dnn).float()
        if not parts:
            raise ValueError("At least one unstructured modality input must be provided.")
        return parts

    def modality_predictors(
        self,
        image: torch.Tensor | None = None,
        text_emb: torch.Tensor | dict[str, torch.Tensor] | None = None,
        x_tab_dnn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Partition bias-free unstruct_head output into exact per-modality additive predictors."""
        parts = self.encode_unstructured_dict(image=image, text_emb=text_emb, x_tab_dnn=x_tab_dnn)
        W = self.unstruct_head.weight.float()
        zetas: dict[str, torch.Tensor] = {}
        offset = 0
        for name, z_m in parts.items():
            d_m = z_m.shape[1]
            W_m = W[:, offset : offset + d_m]
            zetas[name] = z_m @ W_m.T
            offset += d_m
        return zetas

    @torch.no_grad()
    def fit_multimodal_pho(
        self,
        batches: Iterable[dict[str, torch.Tensor | dict[str, torch.Tensor] | None]],
        mode: str = "parallel",
        penalty_matrix: torch.Tensor | None = None,
        ridge_eps: float = 1e-8,
    ) -> MultiModalityPHO:
        """Fit per-modality Post-Hoc Orthogonalization across image, text, and tabular DNN streams."""
        was_training = self.training
        self.eval()
        self.pho_alpha_ = None

        batch_list = list(batches)
        if not batch_list:
            raise ValueError("batches must be non-empty.")

        first_zetas = self.modality_predictors(
            image=batch_list[0].get("image"),
            text_emb=batch_list[0].get("text_emb"),
            x_tab_dnn=batch_list[0].get("x_tab_dnn"),
        )
        modality_names = tuple(first_zetas.keys())

        use_bias = self.include_intercept_in_ortho and (self.structured.linear.bias is not None)
        n_aug = self.structured.linear.in_features + (1 if use_bias else 0)
        mm_pho = MultiModalityPHO(
            n_struct=n_aug,
            modality_names=modality_names,
            n_params=self.num_params,
            mode=mode,
            ridge_eps=ridge_eps,
        )

        for batch in batch_list:
            X_aug = self._augment_design(batch["x_struct"])
            zetas = self.modality_predictors(
                image=batch.get("image"),
                text_emb=batch.get("text_emb"),
                x_tab_dnn=batch.get("x_tab_dnn"),
            )
            mm_pho.update(X_aug, zetas)

        K_aug = None
        if penalty_matrix is not None:
            K = penalty_matrix.float()
            if use_bias:
                if K.ndim == 2:
                    K_aug = torch.zeros((n_aug, n_aug), dtype=torch.float32)
                    K_aug[1:, 1:] = K
                elif K.ndim == 3:
                    K_aug = torch.zeros((K.shape[0], n_aug, n_aug), dtype=torch.float32)
                    K_aug[:, 1:, 1:] = K
            else:
                K_aug = K

        mm_pho.solve(penalty_matrix=K_aug)
        self._multimodal_pho = mm_pho
        total_alpha = sum(mm_pho.alphas_.values()).to(self.structured.linear.weight.device)
        self.register_buffer("pho_alpha_", total_alpha)

        if was_training:
            self.train()
        return mm_pho

    @torch.no_grad()
    def decompose_modalities(
        self,
        x_struct: torch.Tensor,
        image: torch.Tensor | None = None,
        text_emb: torch.Tensor | dict[str, torch.Tensor] | None = None,
        x_tab_dnn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return exact orthogonalized per-modality predictors (eta_str, eta_image, eta_text, ...)."""
        if not hasattr(self, "_multimodal_pho") or self._multimodal_pho is None:
            raise RuntimeError("Call fit_multimodal_pho() before decompose_modalities().")
        X_aug = self._augment_design(x_struct)
        eta_str_raw = self.structured(x_struct).float()
        zetas = self.modality_predictors(image=image, text_emb=text_emb, x_tab_dnn=x_tab_dnn)
        return self._multimodal_pho.decompose(X_aug, eta_str_raw, zetas)

    def compute_loss(
        self,
        out: dict[str, torch.Tensor],
        target: torch.Tensor,
        n_train: int = 1,
        total_trials: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eta = out["eta"]
        if self.dist_family == "beta_binomial":
            if total_trials is None:
                raise ValueError("total_trials required for beta_binomial.")
            nll = self.head.nll(eta, target, total_trials)
        else:
            nll = self.head.nll(eta, target)
        return nll + self.structured.penalty_loss(n_train=n_train)
