import unittest

import torch

from benchmark_rave_streaming import compare_audio, full_latent, stream_decode


class CumulativeDecoder:
    def __init__(self):
        self.previous = 0

    def decode(self, z, from_forward):
        assert from_forward
        out = torch.cumsum(z.sum(dim=1, keepdim=True), dim=-1) + self.previous
        self.previous = out[..., -1:].clone()
        return out


class StreamingTests(unittest.TestCase):
    def test_noise_generated_once_and_streaming_preserves_decoder_state(self):
        z = torch.ones(1, 2, 12)
        latent = full_latent(z, 4, seed=111)
        self.assertTrue(torch.equal(latent, full_latent(z, 4, seed=111)))
        self.assertEqual(latent.shape, (1, 4, 12))
        reference = CumulativeDecoder().decode(latent, True)
        streamed, durations = stream_decode(CumulativeDecoder(), latent, 3)
        self.assertEqual(len(durations), 4)
        self.assertLess(compare_audio(reference, streamed)["relative_error"], 1e-6)
        with self.assertRaises(ValueError):
            compare_audio(reference, streamed[..., :-1])
        with self.assertRaises(ValueError):
            full_latent(z, 1)


if __name__ == "__main__":
    unittest.main()
