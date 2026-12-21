"""Deep Ensemble wrapper for aleatoric vs epistemic uncertainty decomposition."""

from __future__ import annotations

import torch
import torch.nn as nn


class SSDRDeepEnsemble(nn.Module):
    """Combines M independently seeded MultimodalSSDR models via law of total variance."""

    def __init__(self, members: list[nn.Module], eps: float = 1e-6):
        super().__init__()
        if not members:
            raise ValueError("Ensemble requires at least one model member.")
        self.members = nn.ModuleList(members)
        self.eps = eps

    @torch.no_grad()
    def predict_uncertainty(
        self,
        total_trials: torch.Tensor | None = None,
        **inputs,
    ) -> dict[str, torch.Tensor]:
        means = []
        aleatoric_vars = []
        probs_list = []
        entropies_list = []

        for member in self.members:
            member.eval()
            out = member(**inputs)
            if member.dist_family == "beta_binomial":
                stats = member.head.summary_stats(out["eta"], total_trials=total_trials)
            else:
                stats = member.head.summary_stats(out["eta"])
            means.append(stats["mean"])
            aleatoric_vars.append(stats["variance"])
            if "probs" in stats:
                probs_list.append(stats["probs"])
            if "entropy" in stats:
                entropies_list.append(stats["entropy"])

        means_stack = torch.stack(means, dim=0)  # (M, B)
        aleatoric_stack = torch.stack(aleatoric_vars, dim=0)  # (M, B)

        ens_mean = means_stack.mean(dim=0)
        aleatoric_var = aleatoric_stack.mean(dim=0)
        epistemic_var = means_stack.var(dim=0, unbiased=False)
        total_var = aleatoric_var + epistemic_var

        result = {
            "mean": ens_mean,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
        }
        if probs_list:
            ens_probs = torch.stack(probs_list, dim=0).mean(dim=0)
            result["probs"] = ens_probs
            if entropies_list:
                pred_ent = -(ens_probs * torch.log(ens_probs.clamp_min(self.eps))).sum(dim=1)
                aleat_ent = torch.stack(entropies_list, dim=0).mean(dim=0)
                result["predictive_entropy"] = pred_ent
                result["aleatoric_entropy"] = aleat_ent
                result["epistemic_mi"] = (pred_ent - aleat_ent).clamp_min(0.0)
        return result
