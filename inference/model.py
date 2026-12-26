"""A Llama-family model in plain PyTorch, with a KV cache split into slots (one slot per running request).

Weights: SmolLM2-135M-Instruct (Apache 2.0), downloaded once, pinned to one revision and checked by hash.
"""
import hashlib
import json
import os
import struct
import urllib.request
from dataclasses import dataclass

import torch
import torch.nn.functional as F

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
WEIGHTS_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "inference", "smollm2-135m")


@dataclass
class Config:
    vocab: int = 49152
    dim: int = 576
    layers: int = 30
    heads: int = 9          # query heads
    kv_heads: int = 3       # GQA: every 3 query heads share one key/value head, so the cache is 3x smaller
    ffn: int = 1536
    theta: float = 100000.0
    eps: float = 1e-5

    @property
    def head_dim(self):
        return self.dim // self.heads


def download():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name in ("model.safetensors", "tokenizer.json"):
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            continue
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", path + ".part")
        if name == "model.safetensors":
            with open(path + ".part", "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
                    raise RuntimeError("the downloaded weights do not match the expected hash")
        os.replace(path + ".part", path)
    return MODEL_DIR


def read_safetensors(path):
    """The format is 8 bytes of header length, a JSON header, then raw tensors."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = bytearray(f.read())
    kinds = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    out = {}
    for name, t in header.items():
        if name != "__metadata__":
            a, b = t["data_offsets"]
            dtype = kinds[t["dtype"]]
            out[name] = torch.frombuffer(data, dtype=dtype, offset=a, count=(b - a) // dtype.itemsize).reshape(t["shape"])
    return out


def random_weights(c, seed=0):
    """A tiny untrained model, so the tests need no download."""
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.1
    w = {"model.embed_tokens.weight": r(c.vocab, c.dim), "model.norm.weight": torch.ones(c.dim)}
    kv = c.kv_heads * c.head_dim
    for i in range(c.layers):
        p = f"model.layers.{i}."
        w |= {p + "input_layernorm.weight": torch.ones(c.dim), p + "post_attention_layernorm.weight": torch.ones(c.dim),
              p + "self_attn.q_proj.weight": r(c.dim, c.dim), p + "self_attn.k_proj.weight": r(kv, c.dim),
              p + "self_attn.v_proj.weight": r(kv, c.dim), p + "self_attn.o_proj.weight": r(c.dim, c.dim),
              p + "mlp.gate_proj.weight": r(c.ffn, c.dim), p + "mlp.up_proj.weight": r(c.ffn, c.dim),
              p + "mlp.down_proj.weight": r(c.dim, c.ffn)}
    return w


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Model:
    def __init__(self, config, weights, slots=1, max_len=1024, device="cpu", dtype=torch.float32):
        self.c, self.slots, self.max_len, self.device, self.dtype = config, slots, max_len, device, dtype
        w = {k: v.to(device=device, dtype=dtype) for k, v in weights.items()}
        self.embed, self.norm = w["model.embed_tokens.weight"], w["model.norm.weight"]
        names = ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        self.blocks = [[w[f"model.layers.{i}.{n}.weight"] for n in names] for i in range(config.layers)]
        freq = config.theta ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
        angle = torch.outer(torch.arange(max_len).float(), freq).repeat(1, 2)
        self.cos, self.sin = angle.cos().to(device, dtype), angle.sin().to(device, dtype)
        shape = (slots, config.kv_heads, max_len, config.head_dim)
        self.keys = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.layers)]
        self.values = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.layers)]

    @property
    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.keys + self.values)

    @torch.inference_mode()
    def forward(self, tokens, first_slot, start, last):
        """Run tokens [B, T] through slots first_slot..first_slot+B, row b beginning at position start[b].

        Returns the logits [B, vocab] at index last[b] of each row. Prefill is B=1, T=prompt; decode is B=slots, T=1.
        Rows may be padded on the right: padding lands past the request's end in the cache, where the mask hides it
        until real tokens overwrite it.
        """
        c, (B, T) = self.c, (len(tokens), len(tokens[0]))
        # Look only at the filled part of the cache, rounded up: the GPU compiles a new graph for every new shape.
        span = min(self.max_len, (max(start) + T + 63) // 64 * 64)
        tok = torch.tensor(tokens, device=self.device)
        pos = torch.tensor(start, device=self.device)[:, None] + torch.arange(T, device=self.device)
        mask = (torch.arange(span, device=self.device) <= pos[..., None])[:, None]      # [B, 1, T, span]
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        where = pos[:, None, :, None].expand(B, c.kv_heads, T, c.head_dim)
        rows = slice(first_slot, first_slot + B)
        x = F.embedding(tok, self.embed)
        for i, (n1, wq, wk, wv, wo, n2, gate, up, down) in enumerate(self.blocks):
            h = F.rms_norm(x, (c.dim,), n1, c.eps)
            q = F.linear(h, wq).view(B, T, c.heads, -1).transpose(1, 2)
            k = F.linear(h, wk).view(B, T, c.kv_heads, -1).transpose(1, 2)
            v = F.linear(h, wv).view(B, T, c.kv_heads, -1).transpose(1, 2)
            K, V = self.keys[i][rows], self.values[i][rows]                             # views, not copies
            K.scatter_(2, where, rotate(k, cos, sin))
            V.scatter_(2, where, v)
            share = c.heads // c.kv_heads
            a = F.scaled_dot_product_attention(rotate(q, cos, sin), K[:, :, :span].repeat_interleave(share, 1),
                                               V[:, :, :span].repeat_interleave(share, 1), attn_mask=mask)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, c.dim), wo)
            h = F.rms_norm(x, (c.dim,), n2, c.eps)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        x = x[torch.arange(B, device=self.device), torch.tensor(last, device=self.device)]
        return F.linear(F.rms_norm(x, (c.dim,), self.norm, c.eps), self.embed)          # output shares the embedding


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(slots=8, max_len=1024, device=None):
    device = device or best_device()
    weights = read_safetensors(os.path.join(download(), "model.safetensors"))
    return Model(Config(), weights, slots, max_len, device, torch.float32 if device == "cpu" else torch.float16)


def load_tokenizer():
    from tokenizers import Tokenizer        # pip install 'tokenizers<1': 1.0 removed encode and decode
    return Tokenizer.from_file(os.path.join(download(), "tokenizer.json"))


def chat(text):
    return ("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
