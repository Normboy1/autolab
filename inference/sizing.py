"""The interview arithmetic: memory, throughput and latency of an LLM on a GPU, before renting one.

    .venv/bin/python -m inference.sizing
"""
from dataclasses import dataclass

GiB = 2**30


@dataclass
class LLM:
    name: str
    params: float
    layers: int
    kv_heads: int
    head_dim: int

    def weights(self, bytes_per_param=2):
        return self.params * bytes_per_param

    def kv_per_token(self, bytes_per_value=2):
        return 2 * self.layers * self.kv_heads * self.head_dim * bytes_per_value    # 2: one key and one value


@dataclass
class Hardware:
    name: str
    memory: float           # bytes
    bandwidth: float        # bytes per second
    count: int = 1


SMOL = LLM("SmolLM2 135M", 134.5e6, 30, 3, 64)
L8 = LLM("Llama 3 8B", 8.03e9, 32, 8, 128)
L70 = LLM("Llama 3 70B", 70.6e9, 80, 8, 128)
H100 = Hardware("H100", 80e9, 3.35e12)
H100x4 = Hardware("4x H100", 80e9, 3.35e12, 4)


def max_requests(m, hw, context, usable=0.9):
    """How many requests of this length fit beside the weights. 10% is left for everything else."""
    return max(0, int((hw.memory * hw.count * usable - m.weights()) // (m.kv_per_token() * context)))


def decode_floor(m, hw, batch, context):
    """The fastest possible decode step: every weight and every cached token is read once from memory."""
    return (m.weights() + batch * context * m.kv_per_token()) / (hw.bandwidth * hw.count)


def main():
    context = 8192
    print(f"FP16, {context} tokens per request. Step times are lower limits from memory bandwidth; real ones are longer.\n")
    print(f"{'model':14}{'hardware':10}{'weights':>9}{'KV/token':>10}{'KV/request':>12}{'fit':>5}{'batch 1':>10}{'full batch':>12}{'tokens/s':>10}")
    for m, hw in ((L8, H100), (L70, H100), (L70, H100x4)):
        n = max_requests(m, hw, context)
        row = (f"{m.name:14}{hw.name:10}{m.weights() / GiB:7.1f} G{m.kv_per_token() / 1024:8.0f} K"
               f"{m.kv_per_token() * context / GiB:10.2f} G{n:5}")
        if n:
            full = decode_floor(m, hw, n, context)
            row += f"{decode_floor(m, hw, 1, context) * 1e3:7.1f} ms{full * 1e3:9.1f} ms{n / full:10.0f}"
        else:
            row += "   the weights alone do not fit"
        print(row)


if __name__ == "__main__":
    main()
