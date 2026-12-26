"""No PyTorch needed."""
from inference.sizing import H100, L8, L70, SMOL, decode_floor, max_requests


def test_kv_cache_sizes_worked_out_by_hand():
    assert L8.kv_per_token() == 128 * 1024          # 2 x 32 layers x 8 heads x 128 x 2 bytes
    assert L70.kv_per_token() == 320 * 1024
    assert SMOL.kv_per_token() == 22.5 * 1024


def test_capacity_and_speed_limits():
    assert max_requests(L70, H100, 8192) == 0       # 141 GB of weights on an 80 GB card
    n = max_requests(L8, H100, 8192)
    assert L8.weights() + n * 8192 * L8.kv_per_token() <= 0.9 * H100.memory
    assert decode_floor(L8, H100, n, 8192) < n * decode_floor(L8, H100, 1, 8192)     # why batching pays
