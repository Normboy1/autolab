"""The real tokenizer. Skipped until the model has been downloaded."""
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
from inference import model as M  # noqa: E402


@pytest.mark.skipif(not os.path.exists(os.path.join(M.MODEL_DIR, "tokenizer.json")), reason="model not downloaded")
def test_text_survives_a_round_trip():
    tok = M.load_tokenizer()
    assert tok.decode(tok.encode("Why is the sky blue? 🚂 é").ids) == "Why is the sky blue? 🚂 é"
    assert tok.encode(M.chat("hi")).ids[0] == 1        # <|im_start|> is one token, not eleven characters
