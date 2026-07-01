import math
from typing import List


class BertEncoderDecoderSLM:
    """A minimal sequence language model with BERT-style encoder-decoder blocks."""

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 2):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = Embedding(vocab_size, hidden_size)
        self.encoder_layers = [TransformerBlock(hidden_size) for _ in range(num_layers)]
        self.decoder_layers = [TransformerBlock(hidden_size) for _ in range(num_layers)]
        self.output_projection = Linear(hidden_size, vocab_size)

    def __call__(self, source_ids: List[int], target_ids: List[int]):
        source_emb = self.embedding(source_ids)
        target_emb = self.embedding(target_ids)

        encoded = self._encode(source_emb)
        decoded = self._decode(target_emb, encoded)
        return self.output_projection(decoded)

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 8):
        generated = list(prompt_ids)
        for _ in range(max_new_tokens):
            context = generated[-self.vocab_size:] if self.vocab_size else generated
            logits = self(context[:-1], context[1:]) if len(context) > 1 else self([], generated)
            next_token = self._argmax(logits[-1])
            generated.append(next_token)
        return generated

    def _encode(self, embeddings):
        state = embeddings
        for layer in self.encoder_layers:
            state = layer(state)
        return state

    def _decode(self, embeddings, memory):
        state = embeddings
        for layer in self.decoder_layers:
            state = layer(state, memory=memory)
        return state

    def _argmax(self, logits):
        return max(range(len(logits)), key=lambda i: logits[i])


class Embedding:
    def __init__(self, vocab_size: int, hidden_size: int):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.weights = [[(i + j) % vocab_size for j in range(hidden_size)] for i in range(vocab_size)]

    def __call__(self, token_ids):
        return [[self.weights[token_id][dim] / max(self.hidden_size, 1) for dim in range(self.hidden_size)] for token_id in token_ids]


class Linear:
    def __init__(self, in_features: int, out_features: int):
        self.in_features = in_features
        self.out_features = out_features

    def __call__(self, vectors):
        result = []
        for vector in vectors:
            row = []
            for _ in range(self.out_features):
                row.append(sum(v * (i + 1) for i, v in enumerate(vector)) % self.out_features)
            result.append(row)
        return result


class TransformerBlock:
    def __init__(self, hidden_size: int):
        self.hidden_size = hidden_size

    def __call__(self, x, memory=None):
        if memory is None:
            return self._self_attention(x)
        return self._cross_attention(x, memory)

    def _self_attention(self, x):
        return [[self._scale(v) for v in row] for row in x]

    def _cross_attention(self, x, memory):
        result = []
        for row in x:
            result.append([self._scale(v + m) for v, m in zip(row, memory[0])])
        return result

    def _scale(self, value):
        return value / math.sqrt(self.hidden_size)
