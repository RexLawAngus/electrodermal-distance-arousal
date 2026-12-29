"""Recompute fixed and screened contrasts from item/window summaries."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1] / "data"
target = pd.read_csv(root / "main.csv").set_index("study")
for study in ("ASM", "CASE"):
    if study == "ASM":
        a = pd.read_csv(root / "ASM_results/items.csv").query(
            'sample == "all" and metric == "stored" and presentation in [1, 2]'
        ).copy()
        assert len(a) == 48 and a.item.nunique() == 24
        assert a.groupby("item").matching_pairs.nunique().max() == 1
        w = np.full(len(a), 1/48)
        b, m, q = a.ref, a.same, a.matching_pairs / (346*345/2)
    else:
        a = pd.read_csv(root / "CASE_results/windows.csv")
        assert len(a) == 114 and a.film.nunique() == 8
        w = 1/(8*a.groupby("film").film.transform("size"))
        b, m, q = a.D0, a.D1, a.matched/a.valid_pairs
    v = w*q/(w@q)
    d = w@b
    values = dict(D0=d, D1=w@m, G=100*(1-w@m/d), pooled=100*(1-v@m/d),
                  C=100*(1-v@b/d), L=100*(v@(b-m))/d)
    p = pd.read_csv(root / (study+"_results/permutation.csv")).G_pct
    values["p"] = (1+(p.abs()>=abs(values["G"])).sum())/(1+len(p))
    for k, val in values.items():
        np.testing.assert_allclose(val, target.loc[study,k], atol=1e-9, rtol=0)
    print(study, {k: round(float(vv), 5) for k,vv in values.items()})


