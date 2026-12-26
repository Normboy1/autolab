"""The scheduler: decides, before every step of the model, which requests run.

continuous  a waiting request takes a slot as soon as one is free, while the others keep generating
static      the next batch starts only when every request of the last one has finished
"""
import time
from collections import deque
from dataclasses import dataclass, field

EOS = 2                 # <|im_end|>
PREFILL_BUCKET = 32     # prompts are padded to a multiple of this, so the GPU sees few different shapes


class Full(Exception):
    """The waiting line is full. Refusing now is better than answering after the user has left."""


@dataclass(eq=False)
class Request:
    prompt: list
    max_new: int = 128
    ignore_eos: bool = False
    on_token: object = None             # called with each new token
    arrived: float = 0.0
    out: list = field(default_factory=list)
    times: list = field(default_factory=list)       # when each token came out
    cancelled: bool = False
    done: bool = False

    @property
    def ttft(self):                     # time to first token: queueing + prefill
        return self.times[0] - self.arrived

    @property
    def tpot(self):                     # time per output token after the first
        return (self.times[-1] - self.times[0]) / max(1, len(self.times) - 1)


class Engine:
    def __init__(self, model, policy="continuous", max_waiting=1000):
        if policy not in ("continuous", "static"):
            raise ValueError(policy)
        self.model, self.policy, self.max_waiting = model, policy, max_waiting
        self.running = [None] * model.slots
        self.waiting = deque()
        self.steps = self.slot_steps = 0        # slot_steps / steps = average number of requests per decode

    def submit(self, r):
        if not r.prompt or r.max_new < 1 or len(r.prompt) + r.max_new > self.model.max_len:
            raise ValueError(f"prompt + output must fit in {self.model.max_len} tokens, with at least one of each")
        if len(self.waiting) >= self.max_waiting:
            raise Full
        r.arrived = r.arrived or time.perf_counter()
        self.waiting.append(r)
        return r

    @property
    def busy(self):
        return bool(self.waiting) or any(self.running)

    def _emit(self, slot, token):
        r = self.running[slot]
        stop = token == EOS and not r.ignore_eos
        if not stop:
            r.out.append(token)
            r.times.append(time.perf_counter())
            if r.on_token:
                r.on_token(token)
        if stop or len(r.out) >= r.max_new:
            r.done, self.running[slot] = True, None

    def _prefill(self, slot, r):
        n = len(r.prompt)
        width = min(self.model.max_len, -(-n // PREFILL_BUCKET) * PREFILL_BUCKET)
        logits = self.model.forward([r.prompt + [0] * (width - n)], slot, [0], [n - 1])
        self.running[slot] = r
        self._emit(slot, int(logits.argmax(-1)))

    def step(self):
        """Admit what the policy allows, then generate one token for every running request."""
        for i, r in enumerate(self.running):
            if r and r.cancelled:
                r.done, self.running[i] = True, None
        if self.policy == "continuous" or not any(self.running):
            for slot in [i for i, r in enumerate(self.running) if r is None]:
                while self.waiting and self.waiting[0].cancelled:
                    self.waiting.popleft().done = True
                if not self.waiting:
                    break
                self._prefill(slot, self.waiting.popleft())
        active = [i for i, r in enumerate(self.running) if r]
        if not active:
            return
        n = active[-1] + 1      # empty slots below the highest active one run too, on a dummy token nobody reads
        rows = self.running[:n]
        tokens = [[r.out[-1] if r else 0] for r in rows]
        start = [len(r.prompt) + len(r.out) - 1 if r else 0 for r in rows]
        best = self.model.forward(tokens, 0, start, [0] * n).argmax(-1).tolist()
        self.steps += 1
        self.slot_steps += len(active)
        for i in active:
            self._emit(i, best[i])

    def run(self):
        while self.busy:
            self.step()


def generate_without_cache(model, prompt, max_new):
    """What the KV cache saves us from: run the whole text again for every new token."""
    ids = list(prompt)
    for _ in range(max_new):
        width = min(model.max_len, -(-len(ids) // PREFILL_BUCKET) * PREFILL_BUCKET)
        ids.append(int(model.forward([ids + [0] * (width - len(ids))], 0, [0], [len(ids) - 1]).argmax(-1)))
    return ids[len(prompt):]
