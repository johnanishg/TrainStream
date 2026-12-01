"""wrap(cuda_graphs=...): each block's forward and backward recorded as CUDA graphs once a
run settles in resident mode (trainstream/graphs.py). Every check trains two copies of a
tiny LoRA model the same way, one with graphs and one without, and wants the same bits."""

import copy

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

import trainstream  # noqa: E402
from trainstream import graphs, lowp  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEV = "cuda"


def tiny_lora(seed=0, layers=3):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    base = LlamaForCausalLM(cfg).to(DEV).to(torch.bfloat16)
    model = peft.get_peft_model(base, peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=TARGETS))
    for n, p in model.named_parameters():  # non-zero B, so every gradient path is exercised
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    return model


def wrapped(model, graphs_on, **kw):
    params = [p for p in model.parameters() if p.requires_grad]
    kw.setdefault("profile", False)
    return trainstream.wrap(model, torch.optim.AdamW(params, lr=1e-3), cuda_graphs=graphs_on, **kw)


def batches(seed=1, rows=2, seq=64, n=12):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (rows, seq), generator=g).to(DEV) for _ in range(n)]


def step(model, opt, ids, **fw):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids, **fw).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    return loss.item()


def trained(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def same(a, b):
    return all(torch.equal(a[n], b[n]) for n in a)


def report(model):
    return trainstream.memory_report(model)["graphs"]


def pair(script, quantize="none", **kw):
    """Run `script(model, opt)` on a graphed and an eager copy; returns both results and the
    graphed model's report (the copies are unwrapped)."""
    ref = tiny_lora()
    out = {}
    for on in (False, True):
        m, opt = wrapped(copy.deepcopy(ref), on, quantize=quantize, **kw)
        try:
            res = script(m, opt)
            out[on] = (res, trained(m), report(m) if on else None,
                       list(trainstream.wrapper.unwrap_session(m).events))
        finally:
            trainstream.unwrap(m)
    return out


def kinds():
    out = ["none"]
    for k in ("fp8", "nvfp4"):
        if lowp.native_supported(k, DEV):
            out.append(k)
    return out


@pytest.mark.parametrize("quantize", kinds())
def test_graphed_training_is_bit_identical(quantize):
    data = batches()
    out = pair(lambda m, opt: [step(m, opt, ids) for ids in data], quantize=quantize)
    (l0, w0, _, _), (l1, w1, rep, events) = out[False], out[True]
    assert rep["state"] == "captured" and rep["captures"] == 1, (rep, events)
    assert rep["replays"] >= 3 * 6  # recorded after step 4: the later steps replay every block
    assert not rep["eager"], rep
    assert l0 == l1
    assert same(w0, w1)
    assert any("blocks recorded" in e for e in events)


def test_a_new_input_shape_runs_eagerly_then_is_recorded():
    data = batches(seq=64, n=7) + batches(seed=2, seq=32, n=6)

    def script(m, opt):
        return [step(m, opt, ids) for ids in data]
    out = pair(script)
    (l0, w0, _, _), (l1, w1, rep, events) = out[False], out[True]
    assert l0 == l1 and same(w0, w1)
    assert rep["captures"] == 2, (rep, events)  # the 64-token inputs, then the 32-token ones
    assert rep["eager"].get("inputs other than the recorded ones", 0) >= 3


@pytest.mark.parametrize("shared_autocast", [False, True])
def test_two_forwards_before_one_backward(shared_autocast):
    data = batches(n=14)

    def script(m, opt):
        losses = [step(m, opt, ids) for ids in data[:6]]  # recorded by now
        for k in range(6, 14, 2):  # DPO-style: two forwards, then one backward through both
            if shared_autocast:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a = m(input_ids=data[k], labels=data[k]).loss
                    b = m(input_ids=data[k + 1], labels=data[k + 1]).loss
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a = m(input_ids=data[k], labels=data[k]).loss
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    b = m(input_ids=data[k + 1], labels=data[k + 1]).loss
            (a + 0.5 * b).backward()
            opt.step()
            opt.zero_grad()
            losses += [a.item(), b.item()]
        return losses
    out = pair(script)
    (l0, w0, _, _), (l1, w1, rep, _) = out[False], out[True]
    assert rep["eager"].get("the previous forward's backward has not run yet", 0) > 0
    assert rep["replays"] > 0
    if not shared_autocast:
        assert l0 == l1 and same(w0, w1)
    else:
        # Eager forwards in one autocast region share its cached bf16 cast of each fp32 adapter
        # weight, so their two gradients meet in bf16; a graphed block casts its own and the
        # sum happens in fp32 at the weight: the same up to rounding, not the same bits.
        assert l0 == pytest.approx(l1, rel=1e-3)
        # (Adam moves a weight by about lr per step whatever the gradient's size: 4 such steps)
        assert max((w0[n] - w1[n]).abs().max().item() for n in w0) <= 4 * 1e-3 * 1.01


@pytest.mark.parametrize("set_to_none", [True, False])
def test_gradient_accumulation_sums_every_micro_batch(set_to_none):
    data = batches(n=16)

    def script(m, opt):
        losses = []
        for k in range(0, 16, 2):
            for ids in data[k:k + 2]:  # two micro-batches into the same .grad
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(input_ids=ids, labels=ids).loss
                (loss / 2).backward()
                losses.append(loss.item())
            opt.step()
            opt.zero_grad(set_to_none=set_to_none)
        return losses
    out = pair(script)
    (l0, w0, _, _), (l1, w1, rep, _) = out[False], out[True]
    assert rep["state"] == "captured" and rep["replays"] > 0
    assert l0 == l1 and same(w0, w1)


def test_eval_and_no_grad_forwards_run_eagerly():
    data = batches(n=10)

    def script(m, opt):
        out = []
        for ids in data:
            out.append(step(m, opt, ids))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(m(input_ids=ids).logits.float().sum().item())
            m.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(m(input_ids=ids).logits.float().sum().item())
            m.train()
        return out
    out = pair(script)
    (r0, w0, _, _), (r1, w1, rep, _) = out[False], out[True]
    assert rep["replays"] > 0
    assert r0 == r1 and same(w0, w1)


def test_switched_off_adapters_are_not_replayed():
    data = batches(n=10)

    def script(m, opt):
        out = [step(m, opt, ids) for ids in data[:6]]
        with m.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):  # with gradients on
            out.append(m(input_ids=data[6], labels=data[6]).loss.item())
        out += [step(m, opt, ids) for ids in data[7:]]
        return out
    out = pair(script)
    (r0, w0, _, _), (r1, w1, rep, _) = out[False], out[True]
    assert r0 == r1 and same(w0, w1)
    assert rep["eager"].get("adapters, training mode or requires_grad changed since recording", 0) > 0
    assert rep["replays"] > 0  # replayed again once the adapters were back


def test_load_state_dict_drops_the_graphs_and_they_come_back():
    data = batches(n=14)

    def script(m, opt):
        out = [step(m, opt, ids) for ids in data[:7]]
        sd = {k: v.clone() for k, v in m.state_dict().items() if "lora_A" in k}
        m.load_state_dict({k: v * 0.5 for k, v in sd.items()}, strict=False)
        out += [step(m, opt, ids) for ids in data[7:]]
        return out
    out = pair(script)
    (r0, w0, _, _), (r1, w1, rep, events) = out[False], out[True]
    assert r0 == r1 and same(w0, w1)
    assert any("dropped (the model loaded a state dict)" in e for e in events), events
    assert rep["captures"] == 2 and rep["state"] == "captured"


def test_backward_through_an_overwritten_forward_raises():
    m, opt = wrapped(tiny_lora(), True)
    try:
        data = batches(n=8)
        for ids in data[:6]:
            step(m, opt, ids)
        assert report(m)["state"] == "captured"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = m(input_ids=data[6], labels=data[6]).loss
        a.backward(retain_graph=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            b = m(input_ids=data[7], labels=data[7]).loss  # replays: a's backward already ran
        b.backward()
        with pytest.raises(RuntimeError, match="CUDA graph"):
            a.backward()  # a's activations were overwritten by b's forward
    finally:
        trainstream.unwrap(m)


def test_a_kv_cache_in_training_forwards():
    data = batches(n=10)

    def script(m, opt):
        out = [step(m, opt, ids, use_cache=True) for ids in data]
        return out
    out = pair(script)
    (r0, w0, _, _), (r1, w1, rep, _) = out[False], out[True]
    assert rep["replays"] > 0 and not rep["eager"], rep
    assert r0 == r1 and same(w0, w1)


def test_unwrap_restores_the_blocks():
    m, opt = wrapped(tiny_lora(), True)
    blocks = list(trainstream.wrapper.unwrap_session(m).blocks)
    for ids in batches(n=6):
        step(m, opt, ids)
    assert report(m)["state"] == "captured"
    trainstream.unwrap(m)
    assert all("forward" not in b.__dict__ for b in blocks)
    ids = batches(n=1)[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.isfinite(m(input_ids=ids).logits).all()


def test_off_settings_and_why():
    m, opt = wrapped(tiny_lora(), False)
    try:
        for ids in batches(n=5):
            step(m, opt, ids)
        assert "graphs" not in trainstream.memory_report(m)
        assert all("forward" not in b.__dict__ for b in trainstream.wrapper.unwrap_session(m).blocks)
    finally:
        trainstream.unwrap(m)
    # the optimizer on the host: never resident, so no graphs (True also warns)
    m, opt = wrapped(tiny_lora(), True, offload=True)
    try:
        with pytest.warns(UserWarning, match="cannot run as CUDA graphs"):
            for ids in batches(n=5):
                step(m, opt, ids)
        rep = report(m)
        assert rep["state"] == "off" and "host" in rep["reason"]
    finally:
        trainstream.unwrap(m)


def test_nf4_blocks_stay_eager():
    m, opt = wrapped(tiny_lora(), "auto", quantize="nf4")
    try:
        for ids in batches(n=6):
            step(m, opt, ids)
        rep = report(m)
        assert rep["state"] == "off" and "nf4" in rep["reason"], rep
    finally:
        trainstream.unwrap(m)


def test_gradient_checkpointing_stays_eager():
    model = tiny_lora()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    m, opt = wrapped(model, "auto")
    try:
        for ids in batches(n=6):
            step(m, opt, ids)
        rep = report(m)
        assert rep["state"] != "captured" and rep["replays"] == 0, rep
    finally:
        trainstream.unwrap(m)


def test_a_block_that_cannot_be_recorded_keeps_training_eagerly():
    data = batches(n=10)

    def script(m, opt):
        mlp = trainstream.wrapper.unwrap_session(m).blocks[1].mlp
        plain = type(mlp).forward

        def syncing(self, x):  # a host sync inside a block: CUDA graph capture refuses it
            if float(x.detach().float().abs().max()) < 0:
                raise AssertionError
            return plain(self, x)
        mlp.forward = syncing.__get__(mlp)
        try:
            return [step(m, opt, ids) for ids in data]
        finally:
            del mlp.forward
    out = pair(script)
    (l0, w0, _, _), (l1, w1, rep, events) = out[False], out[True]
    assert rep["state"] == "off" and rep["reason"].startswith("recording failed"), rep
    assert l0 == l1 and same(w0, w1)


def test_bad_setting():
    with pytest.raises(ValueError, match="cuda_graphs"):
        wrapped(tiny_lora(), "yes")


def test_ineligible_lists_hooks_inside_blocks():
    m, opt = wrapped(tiny_lora(), "auto")
    try:
        s = trainstream.wrapper.unwrap_session(m)
        h = s.blocks[0].mlp.register_forward_hook(lambda mod, a, o: None)
        for ids in batches(n=5):
            step(m, opt, ids)
        rep = report(m)
        assert rep["state"] == "off" and "hooks" in rep["reason"], rep
        h.remove()
    finally:
        trainstream.unwrap(m)
    assert graphs.available()
