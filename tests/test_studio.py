import unittest
from unittest.mock import Mock

from bench.catalog import catalog
from bench.studio import Studio


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.model = catalog()["A"]
        self.row = {"path": self.model.relative_path, "format": "gguf", "modelKey": "key",
                    "quantization": {"name": "Q4_K_M"}}
        self.studio = Studio(Mock())
        self.loaded = []
        self.studio.listing = lambda action: self.loaded if action == "ps" else [self.row]
        self.studio.models = lambda: [{"loaded_instances": [
            {"id": self.loaded[0]["identifier"], "config": {
                "context_length": 4096, "parallel": 1, "speculative_draft_mtp": False,
                "speculative_draft_simple": False}}
        ]}]
        self.studio.cli = Mock(side_effect=self.respond)

    def respond(self, *args, **kwargs):
        if "--estimate-only" in args:
            return "Estimated Total Memory: 10 GiB"
        if args[0] == "unload":
            self.assertEqual(args[1], self.loaded[0]["identifier"])
            self.loaded.pop(0)
        else:
            self.loaded.append({**self.row, "identifier": args[args.index("--identifier") + 1]})

    def test_releases_only_our_instance_on_failure(self):
        record = {}
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.studio.loaded(self.model, record) as instance:
                self.assertEqual(record["instance_id"], instance)
                self.loaded.append({"identifier": "unrelated"})
                raise RuntimeError("interrupted")
        self.assertEqual(self.loaded, [{"identifier": "unrelated"}])
        self.assertTrue(record["released"])

    def test_preserves_existing_instance(self):
        self.loaded.append({"identifier": "personal"})
        with self.assertRaisesRegex(RuntimeError, "Another instance"):
            with self.studio.loaded(self.model, {}):
                self.fail()
        self.studio.cli.assert_not_called()

    def test_wrong_weights_fail_before_chat(self):
        self.loaded.append({**self.row, "identifier": "fake", "path": "other.gguf"})
        with self.assertRaisesRegex(ValueError, "GGUF path"):
            self.studio.inspect(self.model, "fake")

    def test_mismatched_settings_fail_closed(self):
        self.studio.models = lambda: [{"loaded_instances": [
            {"id": self.loaded[0]["identifier"], "config": {"context_length": 512}}
        ]}]
        with self.assertRaisesRegex(ValueError, "context"):
            with self.studio.loaded(self.model, {}):
                self.fail()
        self.assertFalse(self.loaded)
