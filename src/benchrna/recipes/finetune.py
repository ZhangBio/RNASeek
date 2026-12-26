from __future__ import annotations
import torch
from benchrna.recipes.base import Recipe
from benchrna.core.registry import register_recipe

@register_recipe("finetune")
class FinetuneRecipe(Recipe):
    def configure(self, model: torch.nn.Module) -> None:
        for p in model.parameters():
            p.requires_grad = True
