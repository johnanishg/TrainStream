"""wrap(embed_offload=...): a frozen input embedding kept in pinned host RAM, its rows
gathered on the GPU straight from there (trainstream/embed.py)."""

import copy

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

import trainstream  # noqa: E402
from trainstream import _C, embed  # noqa: E402

DEV = "cuda"


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 64), (torch.float32, 48), (torch.float16, 7)])
def test_gather_rows_host_matches_index_select(dtype, width):
    table = _C.pinned_empty([1000, width], dtype, "test", True, False)
    table.copy_(torch.randn(1000, width).to(dtype))
    ids = torch.randint(0, 1000, (3, 37), device=DEV)
    got = _C.gather_rows_host(table, ids)
    assert got.device.type == "cuda" and got.shape == (3, 37, width) and got.dtype == dtype
    assert torch.equal(got.cpu(), table[ids.cpu()])  # width 7 in fp16: 14-byte rows, the unaligned path
    assert _C.gather_rows_host(table, ids[:0]).shape == (0, 37, width)


def test_gather_rows_host_needs_a_mapped_pinned_table():
    with pytest.raises(RuntimeError):
        _C.gather_rows_host(torch.zeros(4, 4), torch.zeros(2, dtype=torch.long, device=DEV))


def tiny(tied=False, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=tied)
    m = LlamaForCausalLM(cfg).to(DEV)
    m.get_input_embeddings().weight.requires_grad_(False)
    return m


def wrapped(model, **kw):
    params = [p for p in model.parameters() if p.requires_grad]
    return trainstream.wrap(model, torch.optim.AdamW(params, lr=1e-3), profile=False, **kw)


def test_candidate_rules():
    pytest.importorskip("transformers")
    assert embed.candidate(tiny()) is not None
    assert embed.candidate(tiny(tied=True)) is None  # the output layer reads the whole table
    m = tiny()
    m.get_input_embeddings().weight.requires_grad_(True)
    assert embed.candidate(m) is None  # trained: its gradient needs it on the GPU


def test_offloaded_embedding_gives_the_same_bits_and_round_trips():
    pytest.importorskip("transformers")
    ids = torch.randint(0, 512, (2, 33), device=DEV)
    ref = tiny()
    ref_w = ref.get_input_embeddings().weight.detach().clone()
    other = copy.deepcopy(ref)
    model, opt = wrapped(ref, embed_offload=True)
    base, _ = wrapped(other, embed_offload=False)
    try:
        session = trainstream.wrapper.unwrap_session(model)
        assert session.config["embed_offload"] is True
        assert any("input embedding" in e for e in session.events)
        emb = model.get_input_embeddings()
        assert emb.weight.untyped_storage().nbytes() == 0  # no VRAM for the table
        assert trainstream.memory_report(model)["embedding"]["rows"] == 512
        with torch.no_grad():
            assert torch.equal(model(ids).logits, base(ids).logits)
        # training through it: gradients reach the rest of the model as before
        model(ids, labels=ids).loss.backward()
        opt.step()
        opt.zero_grad()
        # state_dict reads the host copy; load_state_dict writes it
        sd = model.state_dict()
        assert torch.equal(sd["model.embed_tokens.weight"].cpu(), ref_w.cpu())
        new_w = torch.randn_like(ref_w)
        model.load_state_dict({"model.embed_tokens.weight": new_w}, strict=False)
        assert emb.weight.untyped_storage().nbytes() == 0
        assert torch.equal(emb(ids).cpu(), new_w[ids].cpu())
    finally:
        trainstream.unwrap(model)
        trainstream.unwrap(base)
    w = model.get_input_embeddings().weight
    assert w.is_cuda and torch.equal(w.cpu(), new_w.cpu())  # back in VRAM with its values
    assert "forward" not in model.get_input_embeddings().__dict__


def test_auto_leaves_the_embedding_alone_when_everything_fits():
    pytest.importorskip("transformers")
    model, _ = wrapped(tiny())
    try:
        assert trainstream.wrapper.unwrap_session(model).config["embed_offload"] is False
        assert model.get_input_embeddings().weight.untyped_storage().nbytes() > 0
    finally:
        trainstream.unwrap(model)


def test_a_model_on_the_cpu_never_puts_the_table_in_vram():
    pytest.importorskip("transformers")
    m = tiny().cpu()
    model, _ = wrapped(m, embed_offload=True, device=DEV)
    try:
        ids = torch.randint(0, 512, (1, 9), device=DEV)
        with torch.no_grad():
            out = model(ids).logits
        assert out.is_cuda and torch.isfinite(out).all()
        assert model.get_input_embeddings().weight.untyped_storage().nbytes() == 0
    finally:
        trainstream.unwrap(model)
