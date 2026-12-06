import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_pair_epoch_study as study


class PairEpochStudyTests(unittest.TestCase):
    def test_queue_reports_every_fold_after_all_its_candidates(self):
        candidates = [(8, 1), (8, 2), (8, 3), (16, 1), (16, 2)]

        def train(number, candidate, folder):
            return number, candidate

        def evaluate(number, results, folder):
            self.assertCountEqual(results, [(number, candidate) for candidate in candidates])
            return [number]

        with patch.object(study, "train_candidate", train), patch.object(study, "evaluate_fold", evaluate):
            with ThreadPoolExecutor(3) as pool:
                self.assertCountEqual(study.run_queue(pool, candidates, None), range(1, 6))

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        def small_encoder(**kwargs):
            return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                       torch.nn.Linear(3, 5))

        with TemporaryDirectory() as tmp, patch.object(study, "resnet18", small_encoder):
            root = Path(tmp)
            pairs = []
            for i in range(8):
                rgb, sar = [root / f"{i}-{s}.png" for s in ("rgb", "sar")]
                Image.new("RGB", (8, 8), (20*i, 60, 30)).save(rgb)
                Image.new("L", (8, 8), 255-20*i).save(sar)
                pairs.append((i, rgb, sar))
            expected = study.pretrain(pairs, "fixture", 4, 3, root / "full")
            first, = study.pretrain(pairs, "fixture", 4, 1, root / "restart")
            digest = study.h.file_sha256(first)
            state = torch.load(first.with_name("epoch-1.pt"), weights_only=True)
            self.assertTrue(all("momentum_buffer" in s for s in state["optimizer"]["state"].values()))
            first.unlink()
            actual = study.pretrain(pairs, "fixture", 4, 3, root / "restart")
            self.assertEqual(study.h.file_sha256(actual[0]), digest)
            for a, b in zip(actual, expected, strict=True):
                self.assertEqual(study.h.file_sha256(a), study.h.file_sha256(b))


if __name__ == "__main__":
    unittest.main()
