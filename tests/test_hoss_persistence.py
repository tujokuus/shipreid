"""Exercise the training loop's on-disk commit boundaries without a long training job."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn

from shipreid import hoss_training as hoss


class SaveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.local = Path(tmp.name)
        self.net = nn.Linear(1, 1, bias=False)
        self.net.weight.data.zero_()
        self.fit = pd.DataFrame([dict(ship=i, sar=s, name=f"{i}_{int(s)}.tif")
                                 for i in range(10) for s in (False, True)])
        self.protocols = {"All-to-all": (["90_query.tif"], ["90_gallery.tif"])}
        self.trained = []

        def train(net, fit, pixels, opt, device, seed, ships):
            self.trained.append(seed)
            net.weight.data.fill_(seed)
            return 1.

        def evaluate(net, protocols, *args):
            return [dict(protocol=name, candidates=1, queries=1, mAP=net.weight.item(),
                         **{"Rank-1": 100., "Rank-5": 100.}) for name in protocols]

        for attr, value in (("ReIDModel", lambda *args: self.net), ("train_epoch", train),
                            ("evaluate", evaluate)):
            mock = patch.object(hoss, attr, value)
            mock.start()
            self.addCleanup(mock.stop)

    def run_model(self):
        return hoss.run_split(self.local, "resnet18", "official", self.fit, self.protocols, {},
                              epochs=2, seed=42, device="cpu", ships_per_batch=2,
                              learning_rate=.01, data_hash="fixture")

    def test_interrupted_commit_preserves_the_old_best_and_resumes(self):
        save = hoss.atomic_write

        def interrupt(path, writer):
            if path.name == "progress.pt" and (path.parent / "epoch-2.pt").exists():
                raise InterruptedError
            save(path, writer)

        with patch.object(hoss, "atomic_write", interrupt), self.assertRaises(InterruptedError):
            self.run_model()
        folder, = (self.local / "four_model_runs/resnet18").iterdir()
        progress = torch.load(folder / "progress.pt", weights_only=True)
        self.assertEqual(progress["best_epoch"], 1)
        self.assertEqual(torch.load(folder / "epoch-1.pt", weights_only=True)["weight"].item(), 43)
        self.assertFalse((folder / "result.json").exists())
        result = self.run_model()
        self.assertEqual(self.trained, [43, 44, 44])
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(torch.load(folder / "best.pt", weights_only=True)["weight"].item(), 44)
        self.assertEqual(json.loads((folder / "result.json").read_text(encoding="utf-8")), result)
        self.assertEqual(hoss.file_sha256(folder / "metrics.csv"), result["metrics_sha256"])
        self.assertFalse((folder / "progress.pt").exists())
        (folder / "metrics.csv").unlink()
        (folder / "progress.pt").touch()
        (folder / "epoch-1.pt").touch()
        self.assertEqual(self.run_model(), result)
        self.assertFalse((folder / "progress.pt").exists())
        self.assertFalse((folder / "epoch-1.pt").exists())
        self.assertEqual(self.trained, [43, 44, 44])
        self.assertEqual(hoss.file_sha256(folder / "metrics.csv"), result["metrics_sha256"])

    def test_failed_final_write_reuses_the_finished_epochs(self):
        with patch.object(hoss, "save_json", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            self.run_model()
        result = self.run_model()
        self.assertEqual(self.trained, [43, 44])
        folder = self.local / "four_model_runs/resnet18" / result["run_dir"]
        (folder / "best.pt").write_bytes(b"damaged")
        self.run_model()
        self.assertEqual(self.trained, [43, 44, 43, 44])
        self.assertEqual(torch.load(folder / "best.pt", weights_only=True)["weight"].item(), 44)
        self.protocols = {"All-to-all": (["91_query.tif"], ["91_gallery.tif"])}
        self.assertNotEqual(self.run_model()["run_dir"], folder.name)

    def test_early_stopping_restores_best_weights_after_interruption(self):
        def peak_at_epoch_three(*args):
            self.trained.append(1)
            self.net.weight.data.fill_(20 - abs(len(self.trained) - 3))
            return 1.

        def run():
            return hoss.run_split(self.local, "resnet18", "official", self.fit, self.protocols, {},
                                  epochs=60, patience=10, seed=42, device="cpu", ships_per_batch=2,
                                  learning_rate=.01, data_hash="fixture")

        with patch.object(hoss, "train_epoch", peak_at_epoch_three):
            with patch.object(hoss, "save_json", side_effect=OSError), self.assertRaises(OSError):
                run()
            result = run()
        self.assertEqual(len(self.trained), 13)
        self.assertEqual(len(result["history"]), 13)
        self.assertEqual(result["history"][-1]["val_map"], 10.)
        self.assertEqual(result["best_epoch"], 3)
        self.assertEqual(result["metrics"][0]["mAP"], 20.)
        folder = self.local / "four_model_runs/resnet18" / result["run_dir"]
        self.assertEqual(torch.load(folder / "best.pt", weights_only=True)["weight"].item(), 20.)

    def test_two_callers_share_one_committed_run(self):
        entered, release = Event(), Event()
        train = hoss.train_epoch

        def pause(*args):
            entered.set()
            self.assertTrue(release.wait(10))
            return train(*args)

        with patch.object(hoss, "train_epoch", pause), ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.run_model)
            self.assertTrue(entered.wait(10))
            second = pool.submit(self.run_model)
            release.set()
            self.assertEqual(first.result(timeout=20), second.result(timeout=20))
        self.assertEqual(self.trained, [43, 44])


if __name__ == "__main__":
    unittest.main()
