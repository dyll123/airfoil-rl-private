"""Checks for interfaces that must work without any external experiment files."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_v5_1_call_efficiency import load_archive
from scripts.compile_requirement_v5_deepseek import load_domain
from scripts import v5_1_evaluation_core as core


class PublicWorkflowTests(unittest.TestCase):
    def test_incompatible_protocol_cannot_enable_api_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "protocol.json"
            path.write_text('{"protocol_state":"draft"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen"):
                load_domain(path)
            path.write_text(json.dumps(dict(protocol_state="frozen", baseline=dict(cl=.75, area=.08))),
                            encoding="utf-8")
            self.assertEqual(load_domain(path).baseline_area, .08)

    def test_archive_rejects_a_valid_payload_from_a_different_start(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = [dict(slot_id="0000", condition=dict(condition_id="test"))]
            manifest = dict(version=core.VERSION, mode="evaluate", plan=plan)
            manifest["binding"] = core.digest(manifest)
            core.atomic_json(root / "evaluation_manifest.json", manifest)
            start = dict(slot_id="0000", condition_id="test")
            core.save_record(root / "starts/0000.json", start, manifest["binding"])
            for seed in core.SEEDS:
                row = dict(**start, seed=seed, status="completed")
                binding = core.digest([manifest["binding"], core.digest(start)])
                core.save_record(root / f"trajectories/0000__seed{seed}.json", row, binding)
            records, _ = load_archive(root)
            self.assertEqual(len(records), len(core.SEEDS))
            path = root / "trajectories/0000__seed1.json"
            wrapper = core.read_json(path)
            wrapper["binding"] = "different-start"
            core.atomic_json(path, wrapper)
            with self.assertRaisesRegex(ValueError, "binding"):
                load_archive(root)
