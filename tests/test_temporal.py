"""Boundary tests use synthetic loans. Aggregate checks require no SBA download."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from risk.temporal import AS_OF, INPUTS, cohort, comparison, load_sba, split


def fixture():
    return pd.DataFrame(
        [
            dict(
                AsOfDate=AS_OF,
                ApprovalDate="2013-09-30",
                FirstDisbursementDate="2013-10-01",
                GrossApproval=20000,
                NaicsCode="123456",
                FixedorVariableInterestInd="V",
                ProcessingMethod="General",
                InitialInterestRate=5.0,
                LoanStatus="CHGOFF",
                RevolverStatus="N",
                GrossChargeOffAmount=100,
                ChargeOffDate=date,
                BorrName="not a predictor",
            )
            for date in ("2015-09-30", "2015-10-01", "2015-10-02")
        ]
    )


class TemporalTests(unittest.TestCase):
    def test_anniversary_and_allowlist(self):
        x, timeline, _ = cohort(fixture())
        self.assertEqual(list(x), INPUTS)
        self.assertEqual(timeline.event.tolist(), [1, 0, 0])
        self.assertEqual(timeline.ready.iloc[0], pd.Timestamp("2015-12-30"))
        self.assertEqual(x.NaicsCode.iloc[0], "12")

    def test_quarantine(self):
        d = fixture()
        d.loc[0, "ChargeOffDate"] = None
        d.loc[1, "FirstDisbursementDate"] = "2013-09-01"
        d.loc[2, "FirstDisbursementDate"] = None
        _, _, counts = cohort(d)
        self.assertEqual(counts, dict(inconsistent_event=1, before_approval=1, missing_funding=1))

    def test_right_censoring_and_exempt(self):
        d = fixture()
        d["LoanStatus"] = "EXEMPT"
        d["GrossChargeOffAmount"] = 0
        d["ChargeOffDate"] = None
        d.loc[0, "FirstDisbursementDate"] = "2026-01-01"
        _, timeline, counts = cohort(d)
        self.assertEqual(counts["immature"], 1)
        self.assertEqual(timeline.event.tolist(), [0, 0])

    def test_strict_gap(self):
        timeline = pd.DataFrame(
            dict(
                funded=pd.to_datetime(["2014-07-02", "2014-07-03", "2016-10-01", "2017-10-01"]),
                ready=pd.to_datetime(["2016-09-30", "2016-10-01", "2018-12-30", "2019-12-30"]),
            )
        )
        train, test = split(timeline, 2017)
        self.assertEqual(train.tolist(), [0])
        self.assertEqual(test.tolist(), [2])

    def test_corrupt_source(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            path.write_bytes(b"wrong snapshot")
            with self.assertRaises(ValueError):
                load_sba(path)

    def test_saved_evidence(self):
        folder = Path("reports/m9")
        meta = json.loads((folder / "run.json").read_text())
        self.assertEqual(sum(meta["disposition"].values()), meta["rows"])
        windows = pd.read_csv(folder / "splits.csv")
        self.assertTrue((windows.last_ready < windows.test_start).all())
        monthly = pd.read_csv(folder / "monthly.csv")
        annual = pd.read_csv(folder / "annual.csv")
        for row in annual.query("model != 'Prevalence'").itertuples():
            block = monthly[(monthly.fy == row.fy) & (monthly.model == row.model)]
            self.assertEqual(block.n.sum(), row.n)
            self.assertEqual(block.events.sum(), row.events)
            self.assertAlmostEqual(np.average(block.loss, weights=block.n), row.log_loss)
        for key, value in comparison(monthly).items():
            self.assertAlmostEqual(meta["refit_minus_frozen"][key], value)
