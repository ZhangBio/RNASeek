from __future__ import annotations
import torch
from benchrna.recipes.base import Recipe, RecipeConfig
from benchrna.core.registry import register_recipe

@register_recipe("linear_probe")
class LinearProbeRecipe(Recipe):
    def configure(self, model: torch.nn.Module) -> None:
        # A backbone can itself contain modules named "head".
        model.requires_grad_(False)
        for name, child in model.named_children():
            if name in {"head", "token_head", "pair_head"}:
                child.requires_grad_(True)
