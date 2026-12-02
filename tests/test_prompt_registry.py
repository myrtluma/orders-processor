from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from app.optimization.registry import digest, write_json, load_artifact, apply_active


class PromptRegistryTests(unittest.TestCase):
    def test_artifact_integrity(self):
        extractor = SimpleNamespace(
            prompt="base", prompt_name="orders", provider=SimpleNamespace(model="test")
        )
        artifact = {
            "dataset": "free_form",
            "mode": "raw",
            "model": "test",
            "base_sha256": digest("base"),
            "prompt": "optimized",
            "prompt_sha256": digest("optimized"),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            write_json(path, artifact)
            self.assertEqual(
                load_artifact(path, extractor, "free_form", "raw"), artifact
            )
            with self.assertRaises(ValueError):
                load_artifact(path, extractor, "free_form", "normalized")
            artifact["prompt"] = "tampered"
            write_json(path, artifact)
            with self.assertRaises(ValueError):
                load_artifact(path, extractor, "free_form", "raw")

    def test_activation(self):
        extractor = SimpleNamespace(
            prompt="base", prompt_name="orders", provider=SimpleNamespace(model="test")
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            active = root / "active.json"
            target = root / "artifact.json"
            write_json(
                target,
                {
                    "dataset": "free_form",
                    "mode": "raw",
                    "model": "test",
                    "base_sha256": digest("base"),
                    "prompt": "optimized",
                    "prompt_sha256": digest("optimized"),
                },
            )
            write_json(active, {"free_form": {"mode": "raw", "artifact": target.name}})
            with (
                patch("app.optimization.registry.ROOT", root),
                patch("app.optimization.registry.ACTIVE", active),
            ):
                apply_active(extractor, "free_form", "normalized")
                self.assertEqual(extractor.prompt, "base")
                apply_active(extractor, "free_form", "raw")
                self.assertEqual(extractor.prompt, "optimized")


if __name__ == "__main__":
    unittest.main()
