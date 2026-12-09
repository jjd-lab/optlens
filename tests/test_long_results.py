"""Long tool results: rows that repeat an earlier row's terms, and relaxations with many changes (M17).
Run from the repo root: python -m unittest tests.test_long_results"""
import unittest

import numpy as np
import scipy.sparse as sp

import optlens as od
from optlens.session import RELAX_SHOWN, Session, Version, _conflict_rows

PRODUCTS = ("cola", "lime", "tea")


def model(weeks: int, need: float, odd_week: int | None = None) -> od.ModelData:
    """ship[p,w] for each product and week; cap[w]: the week's shipments <= 10; need[w]: >= need. In odd_week the
    cap row counts tea at 3, so its terms differ from the other weeks'."""
    cols = [f"ship[{p},{w}]" for w in range(1, weeks + 1) for p in PRODUCTS]
    rows, names, lo, hi = [], [], [], []
    for fam, lo_v, hi_v in (("cap", -od.INF, 10.0), ("need", need, od.INF)):
        for w in range(1, weeks + 1):
            r = np.zeros(len(cols))
            for k, p in enumerate(PRODUCTS):
                r[cols.index(f"ship[{p},{w}]")] = 3.0 if (fam, w, p) == ("cap", odd_week, "tea") else 1.0 + k * 0.5
            rows.append(r)
            names.append(f"{fam}[{w}]")
            lo.append(lo_v)
            hi.append(hi_v)
    return od.ModelData(
        name="lanes", minimize=True, obj=np.ones(len(cols)), obj_offset=0.0, A=sp.csr_matrix(np.array(rows)),
        row_lo=np.array(lo), row_hi=np.array(hi), col_lb=np.zeros(len(cols)), col_ub=np.full(len(cols), 100.0),
        is_int=np.zeros(len(cols), bool), col_names=tuple(cols), row_names=tuple(names))


class TestLongResults(unittest.TestCase):
    def test_rows_repeating_an_earlier_rows_terms_say_so_and_keep_their_own_limit(self):
        md = model(4, 3.0, odd_week=3)
        md = md.set_row_bounds("cap[2]", hi=8.0)
        out = Session({"v0": Version(md, None, "original")}).query_constraints(family="cap")
        lines = out.splitlines()
        self.assertEqual(lines[0], "4 constraints match")
        self.assertIn("cap[1]: 1 ship[cola,1] +1.5 ship[lime,1] +2 ship[tea,1] <= 10", lines[1])
        self.assertTrue(lines[2].startswith("cap[2]: same terms as cap[1] with this row's indices, <= 8 | activity"), lines[2])
        self.assertIn("cap[3]: 1 ship[cola,3] +1.5 ship[lime,3] +3 ship[tea,3] <= 10", lines[3])  # its own terms
        self.assertTrue(lines[4].startswith("cap[4]: same terms as cap[1] with this row's indices, <= 10"), lines[4])

    def test_conflict_rows_collapse_within_a_family_only(self):
        md = model(2, 12.0)
        out = _conflict_rows(md, ["cap[1]", "need[1]", "cap[2]", "need[2]"])
        self.assertEqual(out[2], "cap[2]: same terms as cap[1] with this row's indices, <= 10")
        self.assertEqual(out[3], "need[2]: same terms as need[1] with this row's indices, >= 12")
        self.assertNotIn("same terms", out[1])  # need[1] has cap[1]'s terms but is another family

    def test_rows_are_collapsed_only_when_reading_back_the_index_gives_the_rows_terms(self):
        # f[2]'s term y[1,2] becomes f[1]'s y[1,1] when 2 is read as 1, but f[1]'s y[1,1] read with 2 is y[2,2]
        md = od.ModelData(
            name="t", minimize=True, obj=np.ones(3), obj_offset=0.0,
            A=sp.csr_matrix(np.eye(3)),
            row_lo=np.full(3, -od.INF), row_hi=np.full(3, 5.0), col_lb=np.zeros(3), col_ub=np.full(3, 9.0),
            is_int=np.zeros(3, bool), col_names=("y[1,1]", "y[1,2]", "y[3,3]"), row_names=("f[1]", "f[2]", "f[3]"))
        out = _conflict_rows(md, ["f[1]", "f[2]", "f[3]"])
        self.assertEqual(out[1], "f[2]: 1 y[1,2] <= 5")
        self.assertEqual(out[2], "f[3]: same terms as f[1] with this row's indices, <= 5")  # y[3,3] for y[1,1]

    def test_a_relaxation_with_many_changes_is_shown_by_family(self):
        weeks = RELAX_SHOWN + 10
        s = Session({"v0": Version(model(weeks, 12.0), None, "original")})
        out = s.feasibility_relaxation(only_families=["need"])  # one family, so the split cannot vary by solver
        self.assertIn("shown by family", out)
        self.assertRegex(out, rf"need: {weeks} changes, total {2 * weeks}, each 1\.99\d* to 2(\.0\d*)?; largest:")
        self.assertLess(len(out.splitlines()), 20)
        full = s.feasibility_relaxation(only_families=["need"], all_changes=True)
        self.assertEqual(sum("(minimal change " in ln for ln in full.splitlines()), weeks)


if __name__ == "__main__":
    unittest.main()
