import torch
from transformers import M2M100Config, M2M100ForConditionalGeneration

from src.train_lora import collate, translation_loss


def test_chunked_loss_equals_the_standard_loss():
    torch.manual_seed(0)
    config = M2M100Config(
        vocab_size=50, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
    )
    model = M2M100ForConditionalGeneration(config).eval()
    batch = collate(config.pad_token_id)(
        [{"input_ids": [5, 6, 7, 2], "labels": [8, 9, 2]}, {"input_ids": [10, 2], "labels": [11, 12, 13, 14, 2]}]
    )
    logits = model(**batch).logits
    expected = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), batch["labels"].flatten(), ignore_index=-100, label_smoothing=0.1
    )
    assert torch.allclose(translation_loss(model, batch, 0.1, chunk=3), expected, atol=1e-5)
