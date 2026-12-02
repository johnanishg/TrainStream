"""Each transformer block's forward and backward as CUDA graphs (``wrap(cuda_graphs=...)``).

A training step of a LoRA model at a small batch launches tens of thousands of kernels
(Qwen2.5-14B, one row of 512 tokens: about 10,600), many of them a few microseconds
long. The host cannot launch them as fast as the GPU runs them, so the GPU waits between
kernels and, never fully busy, also runs at a lower clock. Here each block's forward and
its backward are recorded once as two CUDA graphs and replayed as one launch each: the
same kernels on the same memory, so results are bit-identical to the eager step.

When it engages ("auto", the default): once TrainStream has settled and runs with nothing
moving during a step: the optimizer in VRAM (resident mode), every block's weights in
VRAM (bf16; fp8 / nvfp4 multiplied on tensor cores; or nf4 / int8 packed bytes), activations
kept in VRAM (none paged or recomputed), no MoE paging, one process. The blocks' inputs must
have had the same shapes, dtypes and keyword arguments for two training steps in a row;
graphs are recorded between two steps (memory_report()["events"] says when, and how long it
took).

Weights expanded for bf16 matmuls (nf4, int8; block-scaled bytes without tensor cores): the
pager expands each block's weights before it runs, on a copy stream beside the compute, into
memory it allocates each time. A graph needs fixed addresses, so while graphs run these weights
live in two buffers of one block's size each (what the pager's window of two blocks held): the
blocks take turns, block k of them in buffer k % 2. Each block's forward graph also expands the
next block's weights into the other buffer, as a branch of the same graph that runs beside the
block's own kernels, and each backward graph the previous block's: the overlap the copy stream
gave. ParamPager.slot_holds tracks which block each buffer holds; a block about to run whose
weights are not there (after an eager forward, a forward without its backward) expands them first.

What runs eagerly instead, exactly as without graphs:
  - forwards without gradients, in eval mode, or under inference mode, torch.compile, a
    TorchFunctionMode / TorchDispatchMode or saved-tensor hooks (activation checkpointing);
  - a call whose inputs differ from the recorded ones (another shape, an attention mask
    where there was none, other keyword arguments, a KV cache that already holds tokens);
    when a new shape holds for two steps the graphs are recorded again (at most
    MAX_CAPTURES times, then they stay off);
  - a forward while the previous graphed forward's backward has not run yet (two forwards
    before one backward, as DPO does), so the activations the graphs keep are never
    overwritten before they are used;
  - anything after the model changed under the graphs: PEFT adapters switched or merged,
    parameters replaced or moved, a load_state_dict, requires_grad changed.

The graphs keep one step's activations in a memory pool of their own, as the eager step
held them anyway. One difference in the last bits: two eager forwards inside one autocast
region share autocast's cached low-precision cast of each fp32 weight, so their gradients
for it are summed in bf16; a graphed block casts its own copy and the sum happens at the
weight, in fp32. A training forward whose decoder layers would fill a Hugging Face KV
cache (use_cache=True, the default of many configs) leaves that cache empty: training
never reads it. Backward through the same graphed forward twice (retain_graph=True) after
another forward has run raises an error instead of returning wrong gradients.
"""

from __future__ import annotations

import gc
import time
import warnings
import weakref
from typing import Dict, List, Optional

import torch
import torch.utils._pytree as pytree
from torch import nn

from .paging import _tensors as _out_tensors

MAX_CAPTURES = 4  # recordings in one run (the first and each new input shape), then the graphs stay off
STABLE_STEPS = 2  # training steps with the same block inputs before they are recorded
WATCH_STEPS = 8  # steps of changing inputs after which the graphs are given up
_PRIMS = (type(None), bool, int, float, str, torch.dtype, torch.device)


class _Token:
    """Alive as long as the autograd graph of one graphed forward is: its backward may still run."""
    __slots__ = ("__weakref__",)


def _leaf_sig(x):
    if torch.is_tensor(x):
        return ("T", tuple(x.shape), x.dtype, x.device, bool(x.requires_grad))
    if isinstance(x, _PRIMS):
        return ("V", x)
    return None


def _strip_cache(i: int, kwargs: dict) -> Optional[dict]:
    """The keyword arguments without a Hugging Face KV cache that holds nothing for layer i
    yet (what a training forward with use_cache=True builds): None when the cache holds
    tokens, which the recorded graph cannot read."""
    kw = dict(kwargs)
    for name in ("past_key_values", "past_key_value"):
        cache = kw.pop(name, None)
        if cache is None:
            continue
        n = getattr(cache, "get_seq_length", None)
        if n is None:
            return None
        try:
            if int(n(i)) != 0:
                return None
        except Exception:  # noqa: BLE001 - any cache we cannot read is one we do not replace
            return None
    if "use_cache" in kw:
        kw["use_cache"] = False
    return kw


def _only_param_guards() -> bool:
    """Whether every active TorchFunctionMode is an OffloadAdamW's parameter guard: those only
    wait for host updates still in flight (none in the resident runs graphs are made for; an
    unwrapped optimizer's guard does nothing at all)."""
    try:
        from torch.overrides import _get_current_function_mode_stack
        from .optimizer import _ParamGuard
        stack = _get_current_function_mode_stack()
    except (ImportError, AttributeError):
        return False
    return bool(stack) and all(isinstance(m, _ParamGuard) for m in stack)


def _blocking_context() -> Optional[str]:
    """Why no graph may run in the current context (None: it may)."""
    if not torch.is_grad_enabled():
        return "gradients off"
    if torch.is_inference_mode_enabled():
        return "inference mode"
    if torch._C._current_graph_task_id() != -1:
        return "inside backward (a recomputation)"
    try:
        if torch.compiler.is_compiling():
            return "torch.compile"
    except AttributeError:
        pass
    if torch._C._is_torch_function_mode_enabled() and not _only_param_guards():
        return "a TorchFunctionMode"
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        if _get_current_dispatch_mode() is not None:
            return "a TorchDispatchMode"
    except ImportError:
        pass
    try:
        if torch._C._autograd._top_saved_tensors_default_hooks(True) is not None:
            return "saved-tensor hooks (activation checkpointing or offloading)"
    except (AttributeError, TypeError):
        pass
    return None


def _static_like(t: torch.Tensor) -> torch.Tensor:
    """A tensor of t's shape, dtype and (when they describe distinct elements) strides."""
    try:
        if t.is_non_overlapping_and_dense():
            s = torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device)
        else:
            s = torch.empty(t.size(), dtype=t.dtype, device=t.device)
    except AttributeError:
        s = torch.empty_like(t, memory_format=torch.contiguous_format)
    s.copy_(t.detach())
    return s


class _Graphed:
    """One block's recorded forward and backward."""

    def __init__(self, i: int):
        self.i = i
        self.fwd = torch.cuda.CUDAGraph()
        self.bwd = torch.cuda.CUDAGraph()
        self.sig = None
        self.spec = None  # the call's (args, kwargs) tree
        self.consts: List = []  # its non-tensor leaves, in leaf order (None at tensor positions)
        self.static_in: List[torch.Tensor] = []
        self.params: List[nn.Parameter] = []
        self.out_spec = None
        self.out_consts: List = []
        self.static_out: List[torch.Tensor] = []
        self.out_diff: List[bool] = []
        self.static_gout: List[Optional[torch.Tensor]] = []
        self.static_gin: List[Optional[torch.Tensor]] = []  # per input (user tensors, then params)
        self.gen = 0
        self.pending: Optional[weakref.ref] = None
        self.counted: list = []  # (stats dict, per-forward increments) seen while recording the forward
        # weights expanded for bf16 matmuls (nf4 / int8): the pager whose buffers hold them, and the
        # block whose weights each graph also expands into the other buffer while this one runs
        self.slots = None
        self.fwd_fill: Optional[int] = None
        self.bwd_fill: Optional[int] = None
        self.dropped = False
        self.shares_input = False  # static_in[0] is the previous block's static_out[0]

    def alive(self) -> bool:
        return self.pending is not None and self.pending() is not None

    def ready(self) -> None:
        """This block's weights in its buffer before a replay reads them."""
        if self.slots is None:
            return
        if self.dropped:
            raise RuntimeError(
                f"TrainStream: block {self.i} ran as a CUDA graph, and the graphs were dropped (the model or "
                f"the memory plan changed) before this backward ran. Run backward before changing the model, "
                f"or pass cuda_graphs=False to wrap().")
        self.slots.ensure(self.i)


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: _Graphed, *inputs):
        n = len(g.static_in)
        for s, x in zip(g.static_in, inputs[:n]):
            if s.data_ptr() != x.data_ptr():
                s.copy_(x)
        g.ready()
        g.fwd.replay()
        if g.fwd_fill is not None:
            g.slots.filled(g.fwd_fill)
        for d, delta in g.counted:  # what the block's Python code counts per forward (fused.FRONT_STATS)
            for k, v in delta.items():
                d[k] += v
        g.gen += 1
        tok = _Token()
        g.pending = weakref.ref(tok)
        ctx.g, ctx.gen, ctx.tok = g, g.gen, tok
        ctx.leaf = tuple(bool(x.requires_grad and x.is_leaf) for x in inputs[:n])
        outs = tuple(o.detach() for o in g.static_out)
        ctx.mark_non_differentiable(*[o for o, d in zip(outs, g.out_diff) if not d])
        return outs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        g = ctx.g
        if ctx.gen != g.gen:
            raise RuntimeError(
                f"TrainStream: block {g.i} runs as a CUDA graph, and another forward has run through it since the "
                f"forward this backward belongs to, so the activations that backward needs were overwritten "
                f"(backward through one forward twice, retain_graph=True, after a later forward). Pass "
                f"cuda_graphs=False to wrap() for this kind of training.")
        for s, gr in zip(g.static_gout, grads):
            if s is None:
                continue
            if gr is None:
                s.zero_()
            elif s.data_ptr() != gr.data_ptr():
                s.copy_(gr)
        g.ready()
        g.bwd.replay()
        if g.bwd_fill is not None:
            g.slots.filled(g.bwd_fill)
        g.pending = None
        n = len(g.static_in)
        out = list(g.static_gin)
        # Gradients autograd may keep (a parameter's .grad, a leaf input's) must not be the graph's
        # own buffers, which the next replay overwrites: copied, with one kernel for all of them.
        keep = [k for k, t in enumerate(out) if t is not None and (k >= n or ctx.leaf[k])]
        if keep:
            copies = torch._foreach_mul([out[k] for k in keep], 1.0)
            for k, c in zip(keep, copies):
                out[k] = c
        return (None,) + tuple(o.detach() if o is not None else None for o in out)


class BlockGraphs:
    """Records and replays the blocks of a wrapped model as CUDA graphs (see the module docstring)."""

    def __init__(self, session, mode):
        self.session = session
        self.mode = mode
        self.model = session.model
        self.blocks: List[nn.Module] = list(session.blocks)
        dev = torch.device(session.optimizer.device)
        self.device = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
        self.state = "watching"  # -> "captured" / "off"
        self.reason: Optional[str] = None  # why off
        self.captured: Optional[List[_Graphed]] = None
        self._orig: Dict[int, object] = {}
        self._prev_inst: Dict[int, object] = {}
        self._handles: list = []
        self._seen: Dict[int, tuple] = {}  # watching: the last training call's signature per block
        self._samples: Dict[int, list] = {}  # its tensor leaves (block 0, and any block whose inputs differ)
        self._prev = None
        self._stable = 0
        self._watched = 0
        self._fwd: Optional[str] = None  # per forward: None undecided, "" graphs may run, else why not
        self._busy = False
        self._noted: set = set()
        self._token = None
        self._ptrs = None
        self._slots = None  # the pager while graphs run with weights in its two buffers
        # per block, whether its first tensor input was the previous block's first output in the
        # last observed forward (a plain decoder stack): then the recorded graphs share that buffer
        self._out_ptr: Dict[int, Optional[int]] = {}
        self._chain: Dict[int, bool] = {}
        self.stats = dict(captures=0, capture_s=0.0, pool_bytes=0, buffer_bytes=0, replays=0, eager={})

    # -- install / remove --------------------------------------------------------------------
    def install(self) -> None:
        self._collect()
        for i, b in enumerate(self.blocks):
            self._orig[i] = b.forward
            self._prev_inst[i] = b.__dict__.get("forward")

            def fwd(*args, _i=i, **kwargs):
                return self._call(_i, args, kwargs)
            b.forward = fwd
        self._handles.append(self.model.register_forward_pre_hook(self._root_pre))
        # before the blocks' own load hooks run (they need the pager's ordinary storage back) and after
        self._handles.append(self.model._register_load_state_dict_pre_hook(
            lambda *a, **k: self.invalidate("the model loaded a state dict")))
        self._handles.append(self.model.register_load_state_dict_post_hook(
            lambda module, keys: self.invalidate("the model loaded a state dict")))
        pager = self.session.pager
        if pager is not None:
            pager.on_change = lambda why=None: self.invalidate(why or "the memory plan changed")

    def remove(self) -> None:
        self._drop()
        for i, b in enumerate(self.blocks):
            b.__dict__.pop("forward", None)
            if self._prev_inst.get(i) is not None:
                b.forward = self._prev_inst[i]  # an instance forward someone else installed before us
        self._orig.clear()
        self._prev_inst.clear()
        for h in self._handles:
            h.remove()
        self._handles.clear()
        pager = self.session.pager
        if pager is not None:
            pager.on_change = None

    def _drop(self) -> None:
        if self.captured is not None:
            for g in self.captured:
                g.dropped = True
        pager = self.session.pager
        if pager is not None:
            pager.end_graphs()  # the pager serves every block again
        self._slots = None
        if self.captured is not None:
            self.captured = None
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._token = self._ptrs = None
        self._fwd = None

    def invalidate(self, why: str) -> None:
        """The model changed under the graphs: drop them; they are recorded again once the
        blocks' inputs are steady (if TrainStream still runs in a way they allow)."""
        if self.captured is not None:
            self._drop()
            self.session.events.append(f"CUDA graphs: dropped ({why}); recorded again once inputs are steady")
        if self.state == "captured":
            self.state = "watching"
        self._prev, self._stable, self._watched = None, 0, 0

    def turn_off(self, why: str) -> None:
        if self.state == "off":
            return
        self._drop()
        self.state, self.reason = "off", why
        self.session.events.append(f"CUDA graphs: off ({why})")

    @property
    def waiting(self) -> bool:
        """Still about to record: steps are not steady yet."""
        return self.state == "watching"

    # -- per call -------------------------------------------------------------------------------
    def _root_pre(self, module, args):
        self._fwd = None
        self._out_ptr.clear()

    def _note(self, why: str) -> None:
        self.stats["eager"][why] = self.stats["eager"].get(why, 0) + 1
        if why not in self._noted and self.state == "captured":
            self._noted.add(why)
            self.session.events.append(f"CUDA graphs: a block ran eagerly ({why})")

    def _eager(self, i: int, args, kwargs):
        """Block i run as it is, outside the graphs. While graphs run with weights in the pager's
        two buffers, its weights go into its buffer first, and again before its backward."""
        slots = self._slots
        if slots is None or i not in slots._slot_of:
            return self._orig[i](*args, **kwargs)
        slots.ensure(i)
        out = self._orig[i](*args, **kwargs)
        if torch.is_grad_enabled():
            for t in _out_tensors(out):
                if t.requires_grad:
                    t.register_hook(lambda _g, i=i: self._before_backward(i))
        return out

    def _before_backward(self, i: int) -> None:
        pager = self.session.pager
        if pager is None:
            return
        if i in pager._slot_of:
            pager.ensure(i)
        elif i not in pager.graphed and i in pager.paged:
            pager._on_grad(i)  # the graphs were dropped since this forward: the pager loads the block

    def _call(self, i: int, args, kwargs):
        if self.state == "off" or self._busy:
            return self._eager(i, args, kwargs)
        if not self.blocks[i].training:
            return self._eager(i, args, kwargs)
        why = _blocking_context()
        if why is not None:
            if why != "gradients off":
                self._note(why)
            return self._eager(i, args, kwargs)
        kw = _strip_cache(i, kwargs)
        if kw is None:
            self._note("a KV cache that already holds tokens")
            return self._eager(i, args, kwargs)
        leaves, spec = pytree.tree_flatten((args, kw))
        sigs = tuple(_leaf_sig(x) for x in leaves)
        if any(s is None for s in sigs) or not any(s[0] == "T" for s in sigs):
            self._note("an input that is not a tensor or a plain value")
            return self._eager(i, args, kwargs)
        if any(s[0] == "T" and s[3] != self.device for s in sigs):
            self._note("an input on another device")
            return self._eager(i, args, kwargs)
        autocast = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        order = getattr(self.blocks[i], "_ts_sdpa_order", None)
        sig = (spec, sigs, autocast, tuple(order) if order else None)
        if self.state == "watching":
            self._observe(i, sig, leaves)
            return self._track(i, leaves, self._eager(i, args, kwargs))
        g = self.captured[i]
        if sig != g.sig:
            self._note("inputs other than the recorded ones")
            self._observe(i, sig, leaves)
            return self._track(i, leaves, self._eager(i, args, kwargs))
        if self._fwd is None or i == 0:
            self._fwd = self._forward_check()
        if self._fwd:
            self._note(self._fwd)
            return self._eager(i, args, kwargs)
        if g.alive():
            self._note("the previous forward's backward has not run yet")
            return self._eager(i, args, kwargs)
        tensors = [x for x in leaves if torch.is_tensor(x)]
        outs = _Replay.apply(g, *tensors, *g.params)
        self.stats["replays"] += 1
        if i == len(self.blocks) - 1:
            self._fwd = None
        it = iter(outs)
        flat = [next(it) if c is _TENSOR else c for c in g.out_consts]
        return pytree.tree_unflatten(flat, g.out_spec)

    def _track(self, i: int, leaves, out):
        """Note whether block i was fed the previous block's output as it is."""
        first = next((x for x in leaves if torch.is_tensor(x)), None)
        self._chain[i] = i > 0 and first is not None and self._out_ptr.get(i - 1) == first.data_ptr()
        o = next(iter(_out_tensors(out)), None)
        self._out_ptr[i] = o.data_ptr() if o is not None else None
        return out

    def _observe(self, i: int, sig, leaves) -> None:
        """Remember a training call's signature (and, for block 0 and any block whose inputs
        differ from block 0's, its tensors: values to record the graphs with)."""
        self._seen[i] = sig
        if i == 0 or (0 in self._seen and not _same_but_grad(sig, self._seen[0])):
            self._samples[i] = [x.detach() for x in leaves if torch.is_tensor(x)]
        elif i in self._samples:
            del self._samples[i]

    def _forward_check(self) -> str:
        """Once per forward: the model as it was recorded, and no graphed forward still
        waiting for its backward ("" when the graphs may run)."""
        if any(g.alive() for g in self.captured):
            return "the previous forward's backward has not run yet"
        if self._state_token() != self._token:
            return "adapters, training mode or requires_grad changed since recording"
        if self._param_ptrs() != self._ptrs:
            self.invalidate("parameters were replaced or moved")
            return "parameters were replaced or moved"
        return ""

    def _collect(self) -> None:
        """The blocks' modules, PEFT LoRA layers and parameters, listed once: the per-forward
        and per-step checks read these lists instead of walking thousands of modules."""
        self._mods = [m for b in self.blocks for m in b.modules()]
        self._inner = [m for b in self.blocks for m in b.modules() if m is not b]
        self._loras = [m for m in self._mods if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
        seen, self._plist = set(), []
        for b in self.blocks:
            for p in b.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    self._plist.append(p)

    def _state_token(self):
        # PEFT's switches, read from the layers' own attributes (its properties are slower)
        lora = [(d.get("_disable_adapters"), len(d.get("merged_adapters") or ()), str(d.get("_active_adapter")))
                for d in (m.__dict__ for m in self._loras)]
        return (torch.are_deterministic_algorithms_enabled(), tuple(m.training for m in self._mods), tuple(lora))

    def _param_ptrs(self):
        return tuple((p.data_ptr(), p.requires_grad) for p in self._plist)

    def _hooked(self) -> Optional[str]:
        for m in self._inner:
            if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
                return f"a module inside the blocks has hooks ({type(m).__name__})"
        return None

    # -- between steps ------------------------------------------------------------------------
    def after_step(self) -> None:
        """Called after each optimizer step of the resident optimizer."""
        if self.state == "off":
            return
        why = ineligible(self.session, scan=False) or self._hooked()
        if why is not None:
            self.turn_off(why)
            return
        if self.state == "captured" and not self._seen:
            self._prev, self._stable = None, 0  # every training call matched the recording
            return
        # (captured: some calls ran other inputs; the graphs stay, and those inputs are
        # recorded instead once they hold for STABLE_STEPS steps)
        sigs = dict(self._seen)
        self._seen.clear()
        self._watched += 1
        n = len(self.blocks)
        whole = len(sigs) == n
        if whole and sigs == self._prev:
            self._stable += 1
        else:
            self._stable = 1 if whole else 0
        self._prev = sigs if whole else None
        if self._stable >= STABLE_STEPS:
            if self.stats["captures"] >= MAX_CAPTURES:
                self.turn_off(f"the blocks' input shapes changed {MAX_CAPTURES} times; pad or pack batches to "
                              f"fixed lengths to use graphs")
                return
            self._capture(sigs)
        elif self._watched >= WATCH_STEPS and self.state == "watching":
            eager = self.stats["eager"]
            if eager and not whole:
                most = max(eager, key=eager.get)
                self.turn_off(f"the blocks' training calls ran eagerly for {WATCH_STEPS} steps: {most}")
            else:
                self.turn_off(f"the blocks' inputs were not the same in {STABLE_STEPS} steps in a row within "
                              f"{WATCH_STEPS} steps (pad or pack batches to fixed lengths to use graphs)")

    def _capture(self, sigs: Dict[int, tuple]) -> None:
        self._drop()
        self._watched = 0
        self._collect()
        chain = dict(self._chain)
        why = ineligible(self.session)
        if why is not None:
            self.turn_off(why)
            return
        dev = self.device
        pager = self.session.pager
        fwd_fill: Dict[int, int] = {}
        bwd_fill: Dict[int, int] = {}
        if pager is not None:
            # the blocks' small frozen weights stay in VRAM for good, expanded tensor-core weights
            # go (the recorded backward expands them itself), weights expanded for bf16 matmuls get
            # two alternating buffers, and the pager leaves the blocks alone
            pager.prepare_graphs()
            # With the buffers, the k-th such block runs from buffer k % 2. A step runs the blocks
            # forward, then backward: each block's forward graph also expands the next block into
            # the other buffer, each backward graph the previous one, as the pager prefetched them.
            # At both turns the other buffer already holds the right block (the last forward's
            # neighbour, then the first two blocks for the next step), so those graphs expand nothing.
            order = pager.slot_order
            for k in range(1, len(order) - 1):
                fwd_fill[order[k]] = order[k + 1]
                bwd_fill[order[k]] = order[k - 1]
        slots = pager if pager is not None and pager.slot_order else None
        side = torch.cuda.Stream(dev) if slots is not None else None
        n = len(self.blocks)
        t0 = time.perf_counter()
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(dev)
        graphed: List[_Graphed] = []
        stream = torch.cuda.Stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        pool = torch.cuda.graph_pool_handle()
        self._busy = True
        where = "preparing"
        set_stale = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        quiet = None
        # No garbage collection while recording: an object it frees there (an earlier model's
        # optimizer engine or pinned memory, say) may make CUDA calls a recording cannot contain.
        # torch.cuda.graph collects before each recording; whatever is left waits until after.
        collecting = gc.isenabled()
        gc.disable()
        try:
            if set_stale is not None:
                set_stale(True)
            from torch.nn.attention import sdpa_kernel
            from . import fused, hooks, lowp
            counters = [fused.FRONT_STATS, hooks.CHUNK_STATS]  # process-wide counts the blocks' code keeps
            saved_counts = [dict(d) for d in counters]
            for i in range(n):
                spec, lsigs, autocast, order = sigs[i]
                src = self._samples.get(i, self._samples[0])
                g = _Graphed(i)
                g.sig, g.spec = sigs[i], spec
                it = iter(src)
                g.static_in, g.consts = [], []
                for s in lsigs:
                    if s[0] == "T":
                        t = _static_like(next(it))
                        t.requires_grad_(s[4])
                        g.static_in.append(t)
                        g.consts.append(_TENSOR)
                    else:
                        g.consts.append(s[1])
                seen, g.params = set(), []
                for p in self.blocks[i].parameters():
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        g.params.append(p)
                if slots is not None and i in slots._slot_of:
                    g.slots, g.fwd_fill, g.bwd_fill = slots, fwd_fill.get(i), bwd_fill.get(i)
                graphed.append(g)

            def record(g, graph, fill, body):
                """Record body() as `graph`; with a fill, block `fill`'s expansion into its buffer
                runs beside it, on a stream of its own inside the same graph."""
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    if fill is not None:
                        side.wait_stream(stream)
                        with torch.cuda.stream(side):
                            slots.fill_slot(fill)
                    out = body()
                    if fill is not None:
                        stream.wait_stream(side)
                return out

            def run(g):
                it = iter(g.static_in)
                flat = [next(it) if c is _TENSOR else c for c in g.consts]
                a, k = pytree.tree_unflatten(flat, g.spec)
                return self._orig[g.i](*a, **k)

            def contexts(g):
                _, _, (ac_on, ac_dtype), order = g.sig
                cms = [torch.enable_grad(), torch.autocast("cuda", dtype=ac_dtype, enabled=ac_on, cache_enabled=False)]
                if order:
                    cms.append(sdpa_kernel(list(order), set_priority=True))
                return cms

            def enter(cms):
                for cm in cms:
                    cm.__enter__()

            def leave(cms):
                for cm in reversed(cms):
                    cm.__exit__(None, None, None)

            def grads_of(g, outs):
                req_out = [o for o in outs if torch.is_tensor(o) and o.requires_grad]
                req_in = [x for x in g.static_in + g.params if x.requires_grad]
                return req_out, req_in

            quiet = warnings.catch_warnings()
            quiet.__enter__()
            # the adapters' AccumulateGrad nodes were made on the training stream; recording runs on
            # a stream of its own and redirects them (set_override_stale_capture_stream above)
            warnings.filterwarnings("ignore", message="The AccumulateGrad node's stream", category=UserWarning)
            with torch.cuda.stream(stream):
                untouched = {}  # blocks that leave their first input as it is (it may be shared)
                for g in graphed:  # warm-up: lazy initialization stays out of the recordings
                    where = f"warm-up of block {g.i}"
                    if g.slots is not None:
                        g.slots.ensure(g.i)
                    v0 = g.static_in[0]._version
                    for _ in range(2):
                        cms = contexts(g)
                        enter(cms)
                        try:
                            outs = pytree.tree_leaves(run(g))
                            req_out, req_in = grads_of(g, outs)
                            if req_out and req_in:
                                torch.autograd.grad(req_out, req_in, [torch.zeros_like(o) for o in req_out],
                                                    allow_unused=True)
                        finally:
                            leave(cms)
                        del outs
                    untouched[g.i] = g.static_in[0]._version == v0
                lowp._CACHE.clear()
                stream.synchronize()
                for g in graphed:  # forwards in the order they run ...
                    where = f"forward of block {g.i}"
                    # A block fed the previous block's output as it is reads it where that block's
                    # graph wrote it: no buffer of its own, no copy per call (_Replay copies only
                    # when it is given something else, e.g. after an eager block)
                    prev = graphed[g.i - 1] if g.i > 0 else None
                    if prev is not None and chain.get(g.i) and untouched.get(g.i) and prev.static_out \
                            and _same_buffer(prev.static_out[0], g.static_in[0]):
                        g.static_in[0] = prev.static_out[0]
                        g.shares_input = True
                    cms = contexts(g)
                    enter(cms)
                    counts_before = [dict(d) for d in counters]
                    try:
                        out = record(g, g.fwd, g.fwd_fill, lambda: run(g))
                    finally:
                        leave(cms)
                    for d, b in zip(counters, counts_before):
                        delta = {k: d[k] - b[k] for k in d if d[k] != b[k]}
                        if delta:
                            g.counted.append((d, delta))
                    flat, g.out_spec = pytree.tree_flatten(out)
                    if not all(torch.is_tensor(o) or isinstance(o, _PRIMS) for o in flat):
                        raise RuntimeError(f"block {g.i} returns something other than tensors and plain values")
                    g.static_out = [o for o in flat if torch.is_tensor(o)]
                    g.out_consts = [_TENSOR if torch.is_tensor(o) else o for o in flat]
                    g.out_diff = [bool(o.requires_grad) for o in g.static_out]
                    lowp._CACHE.clear()
                for g in reversed(graphed):  # ... then the backwards, last block first
                    where = f"backward of block {g.i}"
                    req_out, req_in = grads_of(g, g.static_out)
                    g.static_gout = [torch.empty_like(o) if o.requires_grad else None for o in g.static_out]
                    nxt = graphed[g.i + 1] if g.i + 1 < n else None
                    if nxt is not None and nxt.shares_input and g.static_gout and g.static_gout[0] is not None \
                            and nxt.static_gin and nxt.static_gin[0] is not None \
                            and _same_buffer(nxt.static_gin[0], g.static_gout[0]):
                        g.static_gout[0] = nxt.static_gin[0]  # the gradient where the next block's graph wrote it
                    grads = None
                    if req_out and req_in:
                        cms = contexts(g)
                        enter(cms)
                        try:
                            grads = record(g, g.bwd, g.bwd_fill, lambda: torch.autograd.grad(
                                req_out, req_in, [s for s in g.static_gout if s is not None], allow_unused=True))
                        finally:
                            leave(cms)
                    it = iter(grads or ())
                    g.static_gin = [next(it) if x.requires_grad and grads is not None else None
                                    for x in g.static_in + g.params]
                lowp._CACHE.clear()
            torch.cuda.current_stream(dev).wait_stream(stream)
            torch.cuda.synchronize(dev)
            for d, s in zip(counters, saved_counts):  # warm-up and recording are not training work
                d.update(s)
        except Exception as exc:  # noqa: BLE001 - a block that cannot be recorded runs eagerly, as before
            self._busy = False
            graphed = None
            _clear_capture_error(dev)
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            msg = f"{type(exc).__name__}: {exc}".splitlines()[0][:240]
            self.turn_off(f"recording failed ({where}): {msg}")
            return
        finally:
            self._busy = False
            if collecting:
                gc.enable()
            if set_stale is not None:
                set_stale(False)
            if quiet is not None:
                quiet.__exit__(None, None, None)
        self.captured = graphed
        self._slots = slots
        self._token = self._state_token()
        self._ptrs = self._param_ptrs()
        self._samples.clear()
        self.state = "captured"
        dt = time.perf_counter() - t0
        pool_bytes = max(0, torch.cuda.memory_allocated(dev) - before)
        self.stats["captures"] += 1
        self.stats["capture_s"] += dt
        self.stats["pool_bytes"] = pool_bytes
        self.stats["buffer_bytes"] = slots.slot_bytes if slots is not None else 0
        lead = next(s for s in sigs[0][1] if s[0] == "T")
        held = ""
        if slots is not None:
            kinds = sorted({qw.kind for i in slots.slot_order for _, qw in slots._fill[i]})
            held = (f"; {'/'.join(kinds)} weights of {len(slots.slot_order)} blocks expanded into "
                    f"{len(slots._slot_bufs)} buffers of {slots.slot_bytes / len(slots._slot_bufs) / 2**30:.2f} GiB, "
                    f"the next block's beside each graph")
        self.session.events.append(
            f"CUDA graphs: {n} blocks recorded, forward and backward ({dt:.1f} s; {pool_bytes / 2**30:.2f} GiB held "
            f"for one step's activations{held}), for inputs {list(lead[1])} {str(lead[2]).replace('torch.', '')}: "
            f"each block now runs as one graph launch each way")

    def describe(self) -> dict:
        return dict(mode=self.mode, state=self.state, reason=self.reason, blocks=len(self.blocks),
                    captures=self.stats["captures"], capture_s=round(self.stats["capture_s"], 3),
                    pool_bytes=self.stats["pool_bytes"], buffer_bytes=self.stats["buffer_bytes"],
                    replays=self.stats["replays"], eager=dict(self.stats["eager"]))


class _TensorSlot:
    def __repr__(self):
        return "<tensor>"


_TENSOR = _TensorSlot()


def _same_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether one recorded graph's tensor can stand in for another's static buffer."""
    return (a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and a.stride() == b.stride()
            and a.requires_grad == b.requires_grad)


def _same_but_grad(a, b) -> bool:
    """Two call signatures that differ at most in which tensors require grad."""
    if a[0] != b[0] or a[2:] != b[2:] or len(a[1]) != len(b[1]):
        return False
    return all(x[:4] == y[:4] if x[0] == "T" == y[0] else x == y for x, y in zip(a[1], b[1]))


def _clear_capture_error(dev) -> None:
    """A capture that failed (a host sync inside it, say) leaves CUDA's last error set to
    "operation failed due to a previous error during capture": the next kernel launch would
    report it. Launch one here, so it is reported (and cleared) now instead of in training."""
    for _ in range(3):
        try:
            torch.ones(1, device=dev).add_(1).sum().item()
            return
        except Exception:  # noqa: BLE001 - the stale error, read and cleared by this launch
            continue
    torch.ones(1, device=dev).add_(1).sum().item()  # a real fault: let it surface


def available() -> bool:
    return torch.cuda.is_available() and hasattr(torch.cuda, "CUDAGraph")


def ineligible(session, scan: bool = True) -> Optional[str]:
    """Why the blocks cannot run as graphs in the session's current setup (None: they can).
    scan=False skips the walks over every weight and module (BlockGraphs checks module hooks
    from a list it keeps, and any change of the weights reaches it through the pager)."""
    opt = session.optimizer
    if not available():
        return "CUDA graphs are unavailable"
    if not session.blocks:
        return "no repeated block stack"
    if not opt.resident:
        return "the optimizer runs on the host (gradients and updates cross PCIe during the step)"
    if opt._dp is not None:
        return "data parallel"
    # (Hugging Face's is_gradient_checkpointing walks every module: checked when recording; turned
    # on later, its checkpointed calls run under saved-tensor hooks, without gradients or inside
    # backward, which all run eagerly)
    if scan and getattr(session.model, "is_gradient_checkpointing", False):
        return "the model uses gradient checkpointing"
    act = session.activations
    if act is not None and (act.offload or act.recompute or act.phase != "fixed"):
        return "activations are paged or recomputed"
    if session.expert_pagers:
        return "MoE experts are paged"
    pager = session.pager
    if pager is not None and pager.remote:
        return "blocks stream from host RAM"
    from torch.nn.modules import module as _mod
    if _mod._global_forward_hooks or _mod._global_forward_pre_hooks or _mod._global_backward_hooks:
        return "global module hooks are registered"
    for b in (session.blocks if scan else ()):
        for m in b.modules():
            if m is b:
                continue
            if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or \
                    getattr(m, "_backward_pre_hooks", None):
                return f"a module inside the blocks has hooks ({type(m).__name__})"
    return None
