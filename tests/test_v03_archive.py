import json
import os
import tempfile
import unittest

from storage.archive import ArchiveStore


class ArchiveStoreTests(unittest.TestCase):
    def test_append_flush_and_read(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory, flush_threshold=100)
            archive.append("organisms", {"id": "a", "cause": "starvation"})
            archive.append("organisms", {"id": "b", "cause": "error"})
            records = archive.read("organisms")
            self.assertEqual([record["id"] for record in records], ["a", "b"])
            self.assertTrue(os.path.exists(os.path.join(directory, "organisms.jsonl")))

    def test_separate_kinds_are_separate_files(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory)
            archive.append("species", {"signature": "graph:abc"})
            archive.append("genealogy", {"event": "birth"})
            self.assertEqual(len(archive.read("species")), 1)
            self.assertEqual(len(archive.read("genealogy")), 1)

    def test_disabled_archive_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory, enabled=False)
            self.assertFalse(archive.append("organisms", {"id": "x"}))
            self.assertEqual(archive.read("organisms"), [])
            self.assertFalse(os.path.exists(os.path.join(directory, "organisms.jsonl")))

    def test_corrupt_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory)
            archive.append("organisms", {"id": "good"})
            archive.flush()
            with open(os.path.join(directory, "organisms.jsonl"), "a", encoding="utf-8") as handle:
                handle.write("not json\n")
                handle.write(json.dumps({"id": "second"}) + "\n")
            ids = [record.get("id") for record in archive.read("organisms")]
            self.assertEqual(ids, ["good", "second"])

    def test_archived_at_is_added(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory)
            archive.append("species", {"signature": "x"})
            record = archive.read("species")[0]
            self.assertIn("archived_at", record)


if __name__ == "__main__":
    unittest.main()
