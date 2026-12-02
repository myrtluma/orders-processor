"""Regression tests for the shared registry file writer."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.configuration.files import write_json


class AtomicJsonTests(unittest.TestCase):
    def test_roundtrip_and_replacement(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "nested" / "registry.json"
            write_json(target, {"version": 1})
            write_json(target, {"version": 2, "name": "Модель"})
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")),
                {"version": 2, "name": "Модель"},
            )
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_serialization_failure_keeps_previous_file(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "registry.json"
            write_json(target, {"version": 1})
            with self.assertRaises(TypeError):
                write_json(target, {"bad": object()})
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")), {"version": 1}
            )
            self.assertEqual(list(target.parent.iterdir()), [target])
