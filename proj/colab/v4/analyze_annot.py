"""Аналіз етапу 2 (реалістичний шум, гіпотеза H4) за збереженими результатами двох моделей.

Запуск із кореня репозиторію:  py colab/v4/analyze_annot.py
Сім'я Холма: {R4, R5} x {C+D, S, margin} x 2 моделі = 12 перевірок, поріг ефекту 0,01
(plans/PLAN_STEP_16_rework_experiments.md, розділ «Етап 2»).
"""
import glob
from pathlib import Path

import pandas as pd

from analyze_confirm import holm, paired, verdict

ROOT = Path('tests/results')
RUNS = {'DistilBERT': ROOT / 'v4_annot_distil_20261128', 'ukr-RoBERTa': ROOT / 'v4_annot_ukr_20261129'}
OUT = ROOT / 'v4_annot_summary'
METHODS = ['random', 'loss', 'margin_proxy', 'dynamics_only', 'semantic_only', 'proposed_adaptive', 'r4', 'r5', 'cleanlab_oof']


def main():
    OUT.mkdir(exist_ok=True)
    aps, rows = [], []
    for model, run in RUNS.items():
        det = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(run / '*' / 'detection.csv')))], ignore_index=True)
        det = det[det.budget_frac == 0.15]
        assert det.seed.nunique() == 5 and not det.duplicated(['seed', 'method']).any()
        # нормований приріст над випадковим вибором, (AP − фактична частка шуму) / (1 − частка), за кожним seed
        det = det.assign(gain=(det.AP - det.noise_rate) / (1 - det.noise_rate))
        g = det.groupby('method')[['AP', 'gain']].mean().loc[METHODS]
        g['AP_std'] = det.groupby('method').AP.std().loc[METHODS]
        aps.append(g.assign(model=model, noise_rate=det.groupby('seed').noise_rate.first().mean()).reset_index())
        pv = det.pivot_table(index='seed', columns='method', values='AP')
        for new in ('r4', 'r5'):
            for base in ('dynamics_only', 'semantic_only', 'margin_proxy'):
                rows.append({'model': model, 'method': new, 'base': base, **paired(pv[new] - pv[base])})
    ap = pd.concat(aps, ignore_index=True)[['model', 'method', 'AP', 'AP_std', 'gain', 'noise_rate']]
    h4 = pd.DataFrame(rows)
    h4['p_holm'] = holm(h4.p)
    h4['verdict'] = h4.apply(verdict, axis=1)
    ap.round(6).to_csv(OUT / 'ap_by_model.csv', index=False)
    h4.round(6).to_csv(OUT / 'h4_ap_contrasts.csv', index=False)
    print(ap.round(4).to_string(index=False))
    print(f"\n== H4: сім'я Холма з {len(h4)} перевірок ==")
    print(h4.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
