from __future__ import annotations
from typing import Literal
import torch
from transformers import AutoTokenizer, AutoModel,AutoConfig
from benchrna.models.base import BaseEncoder, ModelOutput
from benchrna.core.registry import register_model
import inspect
POOL = Literal["cls", "mean"]
def disable_dnaber2_flash_attn_for_model(encoder):
    """
    Patch DNABERT-2 remote modules so they won't call CUDA-only Triton flash-attn.
    This works even when HuggingFace inserts a hash folder in transformers_modules.
    """
    import sys
    import math
    import torch

    def _safe_flash_attn_qkvpacked_func(qkv, bias=None):
        # qkv: [B, S, 3, H, D]
        q = qkv[:, :, 0]
        k = qkv[:, :, 1]
        v = qkv[:, :, 2]

        B, S, H, D = q.shape
        q = q.permute(0, 2, 1, 3).reshape(B * H, S, D)
        k = k.permute(0, 2, 1, 3).reshape(B * H, S, D)
        v = v.permute(0, 2, 1, 3).reshape(B * H, S, D)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)

        if bias is not None and bias.dim() == 4:
            scores = scores + bias.reshape(B * H, S, S).to(scores.dtype)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.reshape(B, H, S, D).permute(0, 2, 1, 3)  # [B,S,H,D]
        return out

    # encoder's module looks like:
    # transformers_modules.zhihan1996.DNABERT-2-117M.<hash>.bert_layers
    base_mod = getattr(encoder, "__module__", "")
    if "DNABERT" not in base_mod:
        return  # not DNABERT-2 remote code

    # strip to the hashed package prefix
    # e.g. transformers_modules.zhihan1996.DNABERT-2-117M.<hash>
    prefix = ".".join(base_mod.split(".")[:4])

    # patch both flash_attn_triton and bert_layers if they exist
    for name in [f"{prefix}.flash_attn_triton", f"{prefix}.bert_layers"]:
        m = sys.modules.get(name, None)
        if m is None:
            continue
        if hasattr(m, "flash_attn_qkvpacked_func"):
            m.flash_attn_qkvpacked_func = _safe_flash_attn_qkvpacked_func


@register_model("hf_encoder")
class HFEncoder(BaseEncoder):
    def __init__(self, model_name: str, max_len: int = 1024, pooling: POOL = "mean", trust_remote_code: bool = True):
        super().__init__()
        self.max_len = max_len
        self.pooling = pooling

        # 1) tokenizer first (we need pad id from it)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)

        # ensure tokenizer has a pad token
        if self.tokenizer.pad_token is None:
            vocab = self.tokenizer.get_vocab()
            if "[PAD]" in vocab:
                self.tokenizer.pad_token = "[PAD]"
            elif self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            elif self.tokenizer.sep_token is not None:
                self.tokenizer.pad_token = self.tokenizer.sep_token
            else:
                self.tokenizer.pad_token = self.tokenizer.unk_token

        pad_id = self.tokenizer.pad_token_id

        # 2) load config first, patch pad_token_id BEFORE model init
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if not hasattr(config, "pad_token_id") or getattr(config, "pad_token_id", None) is None:
            setattr(config, "pad_token_id", pad_id)

        # 3) now load model with patched config

        try:
            self.encoder = AutoModel.from_pretrained(
                model_name,
                config=config,
                trust_remote_code=trust_remote_code,
            )

        except ValueError as e:
            msg = str(e)
            if "config_class" in msg and "not consistent" in msg:
                from transformers import BertConfig
                cfg = BertConfig.from_pretrained(model_name)
                self.encoder = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=trust_remote_code,
                    config=cfg,
                )
            else:
                raise
        disable_dnaber2_flash_attn_for_model(self.encoder)
    def tokenize(self, sequences, device):
        out = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_len,
        )
        return {k: v.to(device) for k, v in out.items()}

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:

        kwargs = {"input_ids": input_ids, "return_dict": True}

        # 仅当模型 forward 支持 attention_mask 时才传
        try:
            sig = inspect.signature(self.encoder.forward)
            if "attention_mask" in sig.parameters:
                kwargs["attention_mask"] = attention_mask
        except (ValueError, TypeError):
            # 某些 torchscript / wrapped module 取不到 signature，保守起见不传 mask
            pass

        out = self.encoder(**kwargs)
        # ✅ 兼容少数 remote_code 模型仍返回 tuple 的情况
        if hasattr(out, "last_hidden_state"):
            h = out.last_hidden_state
        elif isinstance(out, (tuple, list)) and len(out) > 0:
            h = out[0]
        else:
            raise TypeError(f"Unexpected model output type: {type(out)}")

        if self.pooling == "cls":
            emb = h[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).float()
            emb = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        return ModelOutput(embeddings=emb, token_embeddings=h)
