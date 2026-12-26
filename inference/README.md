# Inference: an LLM serving engine from scratch

A small version of what vLLM does, in plain PyTorch: a real language model, a KV cache, continuous batching and streaming over HTTP.
The model is SmolLM2-135M-Instruct. It is small enough for a laptop, and has the same Llama architecture with grouped-query attention
as the 8B and 70B models.

```
.venv/bin/python -m pip install torch "tokenizers<1"
.venv/bin/python -m inference.sizing        # memory and speed limits on paper, no download
.venv/bin/python -m inference.bench         # the measurements below (downloads 269 MB once)
.venv/bin/python -m inference.server        # then, in another terminal:
curl -N localhost:8100/generate -d '{"prompt": "Why is the sky blue?"}'
```

## Read it in this order

1. [sizing.py](sizing.py): how much memory a request needs, and how fast a GPU could possibly be.
2. [model.py](model.py): the model. `forward` is the part to understand: one function does both prefill and decode.
3. [engine.py](engine.py): the scheduler. `step` decides who runs next.
4. [server.py](server.py): streaming, refusing work when full, and freeing the slot when a client leaves.
5. [bench.py](bench.py): the measurements.

## Measured on an Apple M4 (GPU, FP16, 16 slots)

One run of each. Expect the numbers to move somewhat from run to run.

**The KV cache** avoids running the whole text again for every token, so it helps more as the answer grows.

| New tokens | Without cache | With cache | Speedup |
|---|---|---|---|
| 32 | 0.48 s | 0.19 s | 2.5x |
| 128 | 2.52 s | 0.74 s | 3.4x |
| 256 | 6.80 s | 1.52 s | 4.5x |

**Batching** gives far more total throughput, and each user waits a little longer per token.

| Batch | Tokens/s | Time per token |
|---|---|---|
| 1 | 175 | 5.7 ms |
| 4 | 503 | 8.0 ms |
| 8 | 908 | 8.8 ms |
| 16 | 1101 | 14.5 ms |

**Continuous batching** lets a new request join while others are running. Static batching makes it wait for the whole batch to finish.
Same 100 requests, arriving at random times:

| Requests/s | Policy | Tokens/s | First token, P50 | First token, P99 | Per token, P99 |
|---|---|---|---|---|---|
| 2 | static | 120 | 123 ms | 1243 ms | 13.5 ms |
| 2 | continuous | 120 | 28 ms | 63 ms | 12.5 ms |
| 4 | static | 236 | 493 ms | 2009 ms | 22.2 ms |
| 4 | continuous | 239 | 26 ms | 45 ms | 12.8 ms |
| 8 | static | 293 | 3460 ms | 6811 ms | 65.2 ms |
| 8 | continuous | 442 | 32 ms | 66 ms | 29.2 ms |

With 100 requests, P99 is the second-worst one, so treat it as a rough figure.

## Watch it

`.venv/bin/python -m inference.record` runs each part for real and draws a short video of it from the measured times, in
`runs/inference/recordings/`. It needs ffmpeg and Pillow.

## Is it correct?

- Against Hugging Face's own implementation, on five prompts: on the CPU in FP32, logits agree to within 0.0001 and all five answers
  are identical. On the GPU in FP16, four are identical and one takes a different word at token 40.
- The [tests](tests/test_engine.py) check that 12 requests sharing 3 reused slots get exactly the answers each would get alone, with no cache.

## Limits

- Greedy decoding only, no sampling.
- Every slot reserves its full length in memory, even for a short request. vLLM's paged attention fixes this.
- Prefill runs one whole prompt at a time, and everyone else waits for it.
- Load tests call the engine directly, so they leave out HTTP and tokenizing.

## Next

1. **Prefix cache:** all chat requests start with the same system prompt. Compute it once and copy it into each slot.
2. **Chunked prefill:** split long prompts so they do not hold up other users' tokens.
3. **Quantization:** INT8 weights; measure the speed and what it does to the answers.
4. **Recommender + LLM under 250 ms:** movie recommendations from MovieLens, a streamed explanation, and a fallback when it runs late.
