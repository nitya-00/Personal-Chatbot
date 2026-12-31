"""Optional offline TrOCR pooler check with a locally supplied model path.

Set JOURNAL_CHAT_TEST_MODEL_DIR to an already-downloaded model directory to run.
Only a generated synthetic image is used; no project data or network is used.
"""

import os
import socket
import unittest
from unittest.mock import patch


class SyntheticPoolerTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("JOURNAL_CHAT_TEST_MODEL_DIR"), "Local model directory not supplied")
    def test_pooler_perturbation_does_not_change_vit_decoder_output(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("Network disabled")), \
             patch.object(socket.socket, "connect_ex", side_effect=RuntimeError("Network disabled")), \
             patch.object(socket, "create_connection", side_effect=RuntimeError("Network disabled")):
            import torch
            from PIL import Image, ImageDraw, ImageFont
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            torch.manual_seed(101)
            torch.set_num_threads(4)
            model_path = os.environ["JOURNAL_CHAT_TEST_MODEL_DIR"]
            processor = TrOCRProcessor.from_pretrained(model_path, local_files_only=True)
            model, info = VisionEncoderDecoderModel.from_pretrained(model_path, local_files_only=True, output_loading_info=True)
            model.eval()
            self.assertEqual(type(model.encoder).__name__, "ViTModel")
            self.assertEqual(set(info["missing_keys"]), {"encoder.pooler.dense.weight", "encoder.pooler.dense.bias"})
            self.assertFalse(info["unexpected_keys"])

            image = Image.new("RGB", (700, 100), "white")
            ImageDraw.Draw(image).text((10, 15), "A synthetic notebook test.", fill="black", font=ImageFont.load_default(size=52))
            pixels = processor(images=image, return_tensors="pt").pixel_values
            decoder_ids = torch.tensor([[model.generation_config.decoder_start_token_id]])
            calls = []
            hook = model.encoder.pooler.register_forward_hook(lambda module, inputs, output: calls.append(1))
            try:
                with torch.no_grad():
                    before = model(pixel_values=pixels, decoder_input_ids=decoder_ids, use_cache=False).logits.clone()
                    generated_before = model.generate(pixels, max_new_tokens=32)
                    model.encoder.pooler.dense.weight.fill_(1000.0)
                    model.encoder.pooler.dense.bias.fill_(1000.0)
                    after = model(pixel_values=pixels, decoder_input_ids=decoder_ids, use_cache=False).logits.clone()
                    generated_after = model.generate(pixels, max_new_tokens=32)
            finally:
                hook.remove()
            self.assertGreater(len(calls), 0)
            self.assertTrue(torch.equal(before, after))
            self.assertTrue(torch.equal(generated_before, generated_after))


if __name__ == "__main__":
    unittest.main()
