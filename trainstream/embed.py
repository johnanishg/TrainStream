"""A frozen input embedding kept in host RAM (wrap(embed_offload=...)).

A language model's input embedding is a lookup table: each step reads only the
rows of the tokens in the batch (512 tokens of Qwen2.5-14B: 5 MB of a 1.45 GiB
table). When it is frozen (LoRA, or any run that doesn't train it), the table
can live in pinned host RAM: a kernel gathers the batch's rows straight from
there over PCIe (trainstream._C.gather_rows_host, a zero-copy read on the
current stream, so nothing waits for the host), and the VRAM it held goes to
transformer blocks or activations instead. The values are the same bits, so
the output doesn't change.

Only a plain ``nn.Embedding`` qualifies, frozen, without ``max_norm`` (which
rewrites the table) and not shared with another module (a tied output layer
reads the whole table every step, so it must stay in VRAM).
"""

from __future__ import annotations

import types
from typing import Optional

import torch
from torch import nn

from . import _C


def candidate(model: nn.Module) -> Optional[nn.Embedding]:
    """The model's input embedding if it can live in host RAM, else None."""
    get = getattr(model, "get_input_embeddings", None)
    try:
        emb = get() if callable(get) else None
    except (NotImplementedError, AttributeError):
        emb = None
    if type(emb) is not nn.Embedding or emb.max_norm is not None or emb.sparse:
        return None
    w = emb.weight
    if w.requires_grad or w.dim() != 2 or w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    owners = sum(1 for m in model.modules() for p in m._parameters.values() if p is w)
    out = getattr(model, "get_output_embeddings", None)
    try:
        head = out() if callable(out) else None
    except (NotImplementedError, AttributeError):
        head = None
    if owners > 1 or (head is not None and getattr(head, "weight", None) is w):
        return None  # tied to the output layer
    return emb


def _forward(self, ids):
    host = self._ts_host_embedding
    if ids.is_cuda:
        return _C.gather_rows_host(host.table, ids)
    return host.table[ids.long()].to(host.device)  # host indices: an ordinary gather on the CPU


class HostEmbedding:
    """Keeps `module`'s weight in mapped pinned host RAM and routes its forward through a
    zero-copy row gather on `device`. The parameter keeps its shape and dtype with no
    storage, so state_dict() and load_state_dict() go through the host copy."""

    def __init__(self, module: nn.Embedding, device: torch.device):
        w = module.weight
        self.module, self.device = module, torch.device(device)
        self.table = _C.pinned_empty(list(w.shape), w.dtype, "param.embedding", True, False)
        self.table.copy_(w.detach())
        self.nbytes = self.table.numel() * self.table.element_size()
        with torch.no_grad():
            w.data = torch.empty(w.shape, dtype=w.dtype, device=self.device)
        w.untyped_storage().resize_(0)
        module._ts_host_embedding = self
        module.forward = types.MethodType(_forward, module)
        self._handles = [
            module._register_state_dict_hook(self._state_dict_hook),
            module._register_load_state_dict_pre_hook(self._load_pre, with_module=True),
            module.register_load_state_dict_post_hook(self._load_post),
        ]

    def _state_dict_hook(self, module, state_dict, prefix, local_metadata):
        key = prefix + "weight"
        if key in state_dict:
            state_dict[key] = self.table.clone()

    def _load_pre(self, module, state_dict, prefix, *args):
        w = module.weight
        if prefix + "weight" in state_dict and w.untyped_storage().nbytes() == 0:
            w.untyped_storage().resize_(self.nbytes)  # load_state_dict copies into it

    def _load_post(self, module, incompatible_keys):
        w = module.weight
        if w.untyped_storage().nbytes():
            self.table.copy_(w.detach())
            torch.cuda.current_stream(self.device).synchronize()  # the copy has landed before the VRAM goes
            w.untyped_storage().resize_(0)

    def remove(self) -> None:
        """Put the table back into VRAM and the module's forward back to nn.Embedding's."""
        for h in self._handles:
            h.remove()
        self._handles = []
        m = self.module
        m.__dict__.pop("forward", None)
        m.__dict__.pop("_ts_host_embedding", None)
        with torch.no_grad():
            m.weight.data = self.table.to(self.device)
        self.table = None
