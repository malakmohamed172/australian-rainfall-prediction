import sys
import unittest
from pathlib import Path

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import date_to_season


class DateToSeasonTests(unittest.TestCase):
    def test_maps_months_to_australian_seasons(self) -> None:
        self.assertEqual(date_to_season(pd.Timestamp("2024-01-15")), "Summer")
        self.assertEqual(date_to_season(pd.Timestamp("2024-04-15")), "Autumn")
        self.assertEqual(date_to_season(pd.Timestamp("2024-07-15")), "Winter")
        self.assertEqual(date_to_season(pd.Timestamp("2024-10-15")), "Spring")


if __name__ == "__main__":
    unittest.main()
