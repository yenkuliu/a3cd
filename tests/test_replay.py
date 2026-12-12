"""Regression checks for the fitted policy and the information available at each close."""
import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from a3cd_router.backtest import ledger, period_summary
from a3cd_router.policy import ExpertBank, route
from preparation.panel import score_group
from training.dataset import dataset
from training.panel import backtest_window


ROOT = Path(__file__).resolve().parents[1]


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        bank = ExpertBank.load(ROOT / "checkpoints")
        panel, roles = dataset()
        cls.frame = backtest_window(panel, "2024-01-02", "2026-11-27")
        cls.config = bank.config
        cls.raw_votes = bank.votes(cls.frame, roles)
        cls.routing = route(cls.frame, cls.raw_votes, cls.config)
        cls.account = ledger(cls.frame, cls.routing.votes, cls.config["fee"])

    def test_fitted_allocation_path(self):
        actions = np.rint(2 * self.account.target).to_numpy(dtype=np.uint8)
        self.assertEqual(hashlib.sha256(actions.tobytes()).hexdigest(),
                         "8e07bcc12aab764bcaba64fb91579d60df7e33704653f8a2b19d918e78c3f2de")

    def test_continuous_and_calendar_returns(self):
        periods = period_summary(self.account)
        self.assertEqual(periods.loc["continuous", "sessions"], 729)
        self.assertAlmostEqual(periods.loc["continuous", "net_return"], 0.8206883967871341, places=9)
        self.assertEqual(periods.loc["2026", "sessions"], 227)
        self.assertAlmostEqual(periods.loc["2026", "net_return"], 0.09612986868785067, places=9)

    def test_unsettled_trade_cannot_change_current_vote(self):
        altered = self.frame.copy()
        changed = len(altered) // 2
        changed_exit = altered.exit_date.iloc[changed]
        altered.iloc[changed, altered.columns.get_loc("risky_return")] = -0.85
        recomputed = route(altered, self.raw_votes, self.config)
        before_settlement = altered.date < changed_exit
        np.testing.assert_array_equal(recomputed.votes[before_settlement], self.routing.votes[before_settlement])

    def test_cutoff_uses_last_available_news_version(self):
        article = {"title": "The central bank cut interest rates.", "published_at": "2026-04-06T08:00:00-04:00"}
        group = score_group(pd.Timestamp("2026-04-06"), [article])
        self.assertEqual(group["lex_policy"], -0.5)
        with self.assertRaises(ValueError):
            score_group("2026-04-06", [dict(article, updated_at="2026-04-06T12:01:00-04:00")])
