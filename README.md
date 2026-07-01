# vega

A compact sequence language model implementation with a BERT-style encoder-decoder structure.

## Overview

This repository contains a simple SLM in [slm/bert_encoder_decoder.py](slm/bert_encoder_decoder.py) that demonstrates:

- a token embedding layer
- an encoder path
- a decoder path
- a vocabulary projection layer

It is intentionally lightweight and dependency-free so it can run in a minimal environment.

## Usage

```python
from slm import BertEncoderDecoderSLM

model = BertEncoderDecoderSLM(vocab_size=32, hidden_size=16, num_layers=2)
source_ids = [1, 2, 3, 4]
target_ids = [5, 6, 7]

logits = model(source_ids, target_ids)
print(logits)
```

## Testing

Run the test suite with:

```bash
pytest -q
```

## Project Structure

- [slm/bert_encoder_decoder.py](slm/bert_encoder_decoder.py) - main model implementation
- [slm/__init__.py](slm/__init__.py) - package export
- [tests/test_bert_encoder_decoder.py](tests/test_bert_encoder_decoder.py) - basic regression test
