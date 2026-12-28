"""Exercise notebook functions without running file reads or survey models."""

import ast
import json
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / "scripts/v0_rj_regressions.ipynb"
cells = json.loads(path.read_text())["cells"]
code = "".join(cells[5]["source"])
namespace = {"np": np, "pd": pd, "N_ITER": 500}
for node in ast.parse(code).body:
    if isinstance(node, ast.FunctionDef):
        exec(ast.get_source_segment(code, node), namespace)

compute = namespace["compute_treatment_probs"]
tail = namespace["ri_pval"]


class TestRJ(unittest.TestCase):
    def setUp(self):
        self.gp = pd.DataFrame(
            {
                "gp_lgd_code": ["1", "2"],
                "reserved_women_2005": [1, 1],
                "reserved_women_2010": [1, 0],
            }
        )
        self.links = pd.DataFrame(
            {
                "v001": [7, 7],
                "gp_lgd_code": ["1", "2"],
                "gp_prob": [0.3, 0.7],
            }
        )

    def test_dose(self):
        result = compute(self.gp, self.links)
        self.assertEqual(result.values.tolist(), [[7, 0.7, 0.3]])

    def test_histories(self):
        for gp in (
            self.gp.iloc[:1],
            self.gp.iloc[[0, 0, 1]],
            self.gp.assign(reserved_women_2010=[1, np.nan]),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                compute(gp, self.links)

    def test_invalid_links(self):
        for weights in ([0.3, np.nan], [-1, 2], [0.3, 0.4]):
            with self.subTest(), self.assertRaises(ValueError):
                compute(self.gp, self.links.assign(gp_prob=weights))

    def test_strata(self):
        with self.assertRaises(ValueError):
            namespace["permute_gp_assignments"](
                self.gp.assign(subdistrict_lgd=[1, np.nan])
            )

    def test_bootstrap(self):
        with self.assertRaises(ValueError):
            namespace["wcb_ci"]([1] * 499)

    def test_tail(self):
        self.assertEqual(tail(3, [1] * 500), 1 / 501)
        self.assertEqual(tail(3, [-3] + [1] * 499), 2 / 501)

    def test_failed_fits(self):
        for draws in ([1] * 499, [np.nan] * 500):
            with self.subTest(), self.assertRaises(ValueError):
                tail(3, draws)

    def test_labels(self):
        raw = pd.DataFrame({"v024": [29], "v025": [2]})
        labels = {"v024": {29: "Rajasthan"}, "v025": {2: "rural"}}
        reads = 0
        for node in ast.walk(ast.parse("".join(cells[2]["source"]))):
            if not isinstance(node, ast.Call):
                continue
            if ast.unparse(node.func) == "pd.read_stata":
                reads += 1
                options = {
                    k.arg: ast.literal_eval(k.value)
                    for k in node.keywords
                    if k.arg != "columns"
                }
                data = BytesIO()
                raw.to_stata(data, write_index=False, value_labels=labels)
                data.seek(0)
                frame = pd.read_stata(data, **options)
                selected = frame.query("v024 == 29 and v025 == 2")
                self.assertEqual(len(selected), 1)
        self.assertEqual(reads, 2)
