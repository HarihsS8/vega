from slm.bert_encoder_decoder import BertEncoderDecoderSLM


def test_forward_shapes():
    model = BertEncoderDecoderSLM(vocab_size=8, hidden_size=8, num_layers=1)
    source = [1, 2, 3]
    target = [4, 5]

    logits = model(source, target)

    assert len(logits) == len(target)
    assert all(len(row) == 8 for row in logits)


def test_generate_text():
    model = BertEncoderDecoderSLM(vocab_size=16, hidden_size=8, num_layers=1)
    prompt = [1, 2, 3]

    generated = model.generate(prompt, max_new_tokens=3)

    assert len(generated) == len(prompt) + 3
    assert all(isinstance(token, int) for token in generated)
    assert all(0 <= token < 16 for token in generated)
