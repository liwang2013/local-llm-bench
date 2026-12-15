from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bench.memory import find_worker, MemorySampler


class MemoryTests(unittest.TestCase):
    @patch("bench.memory.shutil.which", return_value="/usr/sbin/lsof")
    @patch("bench.memory.command", return_value="101\n102")
    @patch("bench.memory.psutil.Process")
    def test_ambiguous_pid(self, process, *_):
        process.return_value.name.return_value = "llama-server"
        with self.assertRaisesRegex(RuntimeError, "unique"):
            find_worker(Path("fake.gguf"))

    def test_peak_includes_periodic_samples(self):
        worker = Mock(pid=10)
        middle = Event()

        def snapshot():
            if worker.memory_info.call_count == 2:
                middle.set()
                return SimpleNamespace(rss=300)
            return SimpleNamespace(rss=100)

        worker.memory_info.side_effect = snapshot
        with MemorySampler(worker, interval=0.005) as sampler:
            self.assertTrue(middle.wait(1))
        summary = sampler.summary()
        self.assertEqual(summary["peak_rss_bytes"], 300)
        self.assertGreaterEqual(len(summary["samples"]), 3)
        self.assertFalse(sampler.thread.is_alive())

    def test_stop_on_exception(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with MemorySampler(Mock()) as sampler:
                raise RuntimeError("interrupted")
        self.assertFalse(sampler.thread.is_alive())
