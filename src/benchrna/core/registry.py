from __future__ import annotations
from typing import Callable, Dict, Type, Any

TASKS: Dict[str, Type[Any]] = {}
MODELS: Dict[str, Type[Any]] = {}
RECIPES: Dict[str, Type[Any]] = {}
METRICS: Dict[str, Callable[..., float]] = {}

def register_task(name: str):
    def deco(cls):
        TASKS[name] = cls
        return cls
    return deco

def register_model(name: str):
    def deco(cls):
        MODELS[name] = cls
        return cls
    return deco

def register_recipe(name: str):
    def deco(cls):
        RECIPES[name] = cls
        return cls
    return deco

def register_metric(name: str):
    def deco(fn):
        METRICS[name] = fn
        return fn
    return deco
