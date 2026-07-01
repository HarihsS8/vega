# vega

A compact sequence language model implementation with a BERT-style encoder-decoder structure that can also generate text in a transformer-like, autoregressive way.

## Overview

This repository contains a simple SLM in [slm/bert_encoder_decoder.py](slm/bert_encoder_decoder.py) that demonstrates:

- a token embedding layer
- an encoder path
- a decoder path
- a vocabulary projection layer
- simple autoregressive text generation

It is intentionally lightweight and dependency-free so it can run in a minimal environment.

## Usage

### Forward pass

```python
from slm import BertEncoderDecoderSLM

model = BertEncoderDecoderSLM(vocab_size=32, hidden_size=16, num_layers=2)
source_ids = [1, 2, 3, 4]
target_ids = [5, 6, 7]

logits = model(source_ids, target_ids)
print(logits)
```

### Text generation

```python
from slm import BertEncoderDecoderSLM

model = BertEncoderDecoderSLM(vocab_size=16, hidden_size=8, num_layers=1)
prompt = [1, 2, 3]

generated = model.generate(prompt, max_new_tokens=5)
print(generated)
```

## Testing

Run the test suite with:

```bash
pytest -q
```

## Project Structure

- [slm/bert_encoder_decoder.py](slm/bert_encoder_decoder.py) - main model implementation and generation logic
- [slm/__init__.py](slm/__init__.py) - package export
- [tests/test_bert_encoder_decoder.py](tests/test_bert_encoder_decoder.py) - forward-pass and generation regression tests
