from slm.bert_encoder_decoder import BertEncoderDecoderSLM


def test_forward_shapes():
    model = BertEncoderDecoderSLM(vocab_size=8, hidden_size=8, num_layers=1)
    source = [1, 2, 3]
    target = [4, 5]

    logits = model(source, target)

    assert len(logits) == len(target)
    assert all(len(row) == 8 for row in logits)
