import unittest

import numpy as np
from PIL import Image, ImageDraw

from ufi_chopstick_reconstruct import reconstruct_chopsticks


def fragmented_pair() -> tuple[np.ndarray, np.ndarray]:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    mask_image = Image.new("L", (96, 96), 0)
    # Draw into a PIL mask, then erase internal gaps to simulate segmentation.
    pil_mask = ImageDraw.Draw(mask_image)
    pil_mask.line([(12, 24), (82, 42)], fill=255, width=5)
    pil_mask.line([(12, 40), (82, 58)], fill=255, width=5)
    mask = np.asarray(mask_image, dtype=np.uint8) > 0
    mask[24:45, 42:48] = False
    mask[40:61, 60:66] = False
    noodle = np.zeros_like(mask)
    noodle[36:70, 44:52] = True
    return image, mask, noodle


class ChopstickReconstructionTests(unittest.TestCase):
    def test_fragmented_pair_is_repairable_or_valid(self):
        image, raw_mask, noodle = fragmented_pair()
        reconstruction = reconstruct_chopsticks(image, raw_mask, noodle)
        self.assertIn(reconstruction.status, {"VALID", "REPAIRABLE"})
        self.assertIsNotNone(reconstruction.instance_1)
        self.assertIsNotNone(reconstruction.instance_2)
        self.assertGreater(reconstruction.pair_confidence, 0.0)
        self.assertTrue(np.any(reconstruction.instance_1.inferred_mask))

    def test_blob_pair_is_rejected(self):
        raw_mask = np.zeros((64, 64), dtype=bool)
        raw_mask[12:28, 12:28] = True
        raw_mask[36:52, 36:52] = True
        reconstruction = reconstruct_chopsticks(None, raw_mask)
        self.assertEqual(reconstruction.status, "INVALID")
        self.assertTrue(any("not_elongated" in reason for reason in reconstruction.rejection_reasons))

    def test_one_fragment_is_rejected(self):
        raw_mask = np.zeros((32, 32), dtype=bool)
        raw_mask[12:16, 4:28] = True
        reconstruction = reconstruct_chopsticks(None, raw_mask)
        self.assertEqual(reconstruction.status, "INVALID")
        self.assertIn("fewer_than_two_fragments", reconstruction.rejection_reasons)


if __name__ == "__main__":
    unittest.main()
