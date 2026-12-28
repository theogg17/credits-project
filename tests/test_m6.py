"""Set HELOC_INTEGRATION=1 only for a migrated, disposable PostgreSQL database."""
import os
import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from risk.data import TARGET
from risk.warehouse import EXPECTED, digest, engine, persist, prepare


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = prepare()

    def test_partition_and_target_isolation(self):
        batch = self.batch
        self.assertEqual(Counter(label for _, label, _ in batch.features), EXPECTED)
        self.assertTrue(all(TARGET not in row and len(row) == 23 for _, _, row in batch.features))
        self.assertEqual([i for i, _, _ in batch.predictions],
                         [i for i, label, _ in batch.features if label == "test"])

    def test_content_identity(self):
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))
        self.assertNotEqual(self.batch.run, digest([self.batch.snapshot, "v2", self.batch.artifact]))


@unittest.skipUnless(os.getenv("HELOC_INTEGRATION") == "1", "Requires disposable PostgreSQL")
class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = engine()
        cls.batch = prepare()

    def setUp(self):
        self.conn = self.db.connect()
        self.addCleanup(self.conn.close)
        tx = self.conn.begin()
        self.addCleanup(tx.rollback)
        self.assertEqual(self.conn.scalar(text("SELECT count(*) FROM heloc.snapshot")), 0)

    def test_retry_and_history(self):
        self.assertTrue(persist(self.conn, self.batch))
        self.assertFalse(persist(self.conn, self.batch))
        with patch("risk.warehouse.MODEL_VERSION", "test-release"):
            newer = prepare()
            self.assertTrue(persist(self.conn, newer))
        for table, expected in [("snapshot", 1), ("feature", 10459), ("outcome", 10459),
                                ("model_run", 2), ("prediction", 3948)]:
            self.assertEqual(self.conn.scalar(text(f"SELECT count(*) FROM heloc.{table}")), expected)

    def test_wrong_partition_rolls_back(self):
        batch = self.batch
        i = next(i for i, label, _ in batch.features if label == "train")
        with self.assertRaises(IntegrityError), self.conn.begin_nested():
            persist(self.conn, replace(batch, predictions=[(i, .5, 600.)]))
        self.assertEqual(self.conn.scalar(text("SELECT count(*) FROM heloc.snapshot")), 0)

    def test_detect_existing_drift(self):
        persist(self.conn, self.batch)
        self.conn.execute(text("UPDATE heloc.prediction SET probability=0.5"))
        with self.assertRaisesRegex(ValueError, "Stored evidence"):
            persist(self.conn, self.batch)
