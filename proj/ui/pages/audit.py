from pathlib import Path

import pandas as pd
import streamlit as st

from cleantext import audit as au
from cleantext.runs import list_runs, load_run
from ui.help import tip
from ui.theme import note, page_head, section

NUM3 = lambda label: st.column_config.NumberColumn(label, format="%.3f")


def audit():
    page_head("Реальні помилки розмітки", "Експертний аудит",
              "Сліпа стратифікована вибірка для двох експертів, перевірка узгодженості та оцінка методів на реальних "
              "помилках. Ризик і ранг методу експертам не показуються.")
    runs = list_runs()
    if not runs:
        st.info("Немає збережених запусків. Спершу виконайте експеримент (краще без штучного шуму, η = 0).")
        return
    names = {r["path"]: f"{r['name']} · {r['dataset']} · {r['noise']} η={r['rate']:.2f}" for r in runs}
    path = st.selectbox("Запуск для аудиту", list(names), format_func=names.get, key="audit_run", help=tip("audit_run"))
    run = load_run(path)
    audit_dir = Path(path) / "audit"
    if run.train is None:
        note("У запуску немає збережених текстів (save_texts = False): аудит неможливий.", "warn")
        return
    t_build, t_agree, t_metrics = st.tabs(["1. Вибірка", "2. Узгодженість", "3. Метрики на реальних помилках"])

    with t_build:
        c1, c2 = st.columns(2)
        n = c1.number_input("Розмір вибірки", 20, len(run.train), min(400, len(run.train)), 20, key="audit_n", help=tip("audit_n"))
        seed = c2.number_input("Seed відбору", 0, 10**6, 42, key="audit_seed", help=tip("audit_seed"))
        st.caption("Страти за рангом R: перші 10 % (50 % вибірки), 10–30 % (25 %), решта, зокрема випадкові "
                   "низькоризикові (25 %). Усередині страти квоти пропорційні класам.")
        if st.button("Сформувати вибірку", type="primary", icon=":material/fact_check:", help=tip("btn_audit_build")):
            risk = run.arrays.get("score_proposed")
            df = pd.DataFrame({"id": run.train["id"].to_numpy(), "text": run.train.text.to_numpy(),
                               "observed_label": [run.labels[v] for v in run.arrays["noisy_y"]]})
            extra = {k[6:]: v for k, v in run.arrays.items() if k.startswith("score_") and k != "score_proposed"}
            blind, key = au.build_audit_sample(df, risk, int(n), int(seed), extra_scores=extra, z=run.arrays.get("z"))
            au.save_audit(blind, key, audit_dir)
            note(f"Записано {len(blind)} текстів у <span class='mono'>{audit_dir}</span>.", "ok")
        blind_path = audit_dir / "audit_blind.csv"
        if blind_path.exists():
            st.download_button("Сліпий файл для експертів (CSV)", blind_path.read_bytes(), "audit_blind.csv", "text/csv",
                               icon=":material/download:", help=tip("btn_audit_blind"))
            st.caption("Ключ `audit_key.csv` лишається в теці запуску й експертам не передається. "
                       "Інструкція для експертів: spec/ANNOTATION_GUIDE.md.")

    key_path = audit_dir / "audit_key.csv"
    with t_agree:
        if not key_path.exists():
            st.info("Спершу сформуйте вибірку.")
        else:
            key = pd.read_csv(key_path, encoding="utf-8-sig")
            fa = st.file_uploader("Розмітка експерта A (CSV)", type="csv", key="audit_a", help=tip("audit_upload"))
            fb = st.file_uploader("Розмітка експерта B (CSV)", type="csv", key="audit_b", help=tip("audit_upload"))
            fj = st.file_uploader("Узгоджені розбіжності (CSV: audit_id, decision), необов'язково", type="csv",
                                  key="audit_j", help=tip("audit_upload"))
            if fa and fb:
                a, ea = au.import_annotations(pd.read_csv(fa, encoding="utf-8-sig", dtype=str).fillna(""), run.labels, key.audit_id)
                b, eb = au.import_annotations(pd.read_csv(fb, encoding="utf-8-sig", dtype=str).fillna(""), run.labels, key.audit_id)
                for name, errs in (("A", ea), ("B", eb)):
                    if errs:
                        note(f"Експерт {name}: " + "; ".join(errs[:8]) + (" …" if len(errs) > 8 else ""), "warn")
                if not ea and not eb:
                    ag = au.agreement(a, b)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Cohen's κ", f"{ag['kappa']:.3f}")
                    m2.metric("Частка узгодження", f"{ag['observed_agreement']:.1%}")
                    m3.metric("PABAK", f"{ag['pabak']:.3f}")
                    st.dataframe(ag["matrix"])
                    note("За сильного дисбалансу рішень κ малоінформативний – дивіться також частку узгодження й PABAK.", "info")
                    adj = pd.read_csv(fj, encoding="utf-8-sig", dtype=str).fillna("") if fj else None
                    final = au.final_decisions(a, b, adj)
                    st.session_state["audit_final"] = final
                    st.caption("Рішення: " + ", ".join(f"{k} – {v}" for k, v in final.status.value_counts().items()))
                    dis = ag["disagreements"]
                    if len(dis):
                        st.download_button("Розбіжності для узгодження (CSV)", dis.to_csv(index=False).encode("utf-8-sig"),
                                           "disagreements.csv", "text/csv", icon=":material/download:", help=tip("btn_audit_disagree"))

    with t_metrics:
        final = st.session_state.get("audit_final")
        if final is None or not key_path.exists():
            st.info("Спершу завантажте розмітку двох експертів на вкладці «Узгодженість».")
            return
        strict = st.toggle("Суворий варіант: помилка = лише «явно некоректна»", True, key="audit_strict", help=tip("audit_strict"))
        key = pd.read_csv(key_path, encoding="utf-8-sig")
        methods = [c[5:] for c in key.columns if c.startswith("rank_")]
        r = au.audit_metrics(key, final, strict=strict, methods=methods)
        m1, m2, m3 = st.columns(3)
        m1.metric("Розмічено (без «недостатньо»)", r["n_labelled"])
        m2.metric("Оцінка частки реальних помилок", f"{r['estimated_real_error_rate']:.1%}")
        m3.metric("Оцінка кількості в train", f"{r['estimated_real_errors']:.0f}")
        section("Точність у стратах (без поправки)")
        st.dataframe(r["by_stratum"], hide_index=True, column_config={"precision": NUM3("частка помилок")})
        section("Методи на реальних помилках", "Оцінки Хаєка із зважуванням 1/π; перші K найризикованіших у всьому train")
        if len(r["methods"]):
            st.dataframe(r["methods"], hide_index=True, column_config={
                "fraction": st.column_config.NumberColumn("K, частка", format="%.2f"),
                "precision_at_K": NUM3("Precision@K"), "recall_at_K": NUM3("Recall@K")})
        if "real_error_rate_by_synthetic_flag" in r:
            st.caption("Частка реальних помилок серед штучно змінених (1) і незмінених (0) міток: "
                       + ", ".join(f"{k} – {v:.1%}" for k, v in r["real_error_rate_by_synthetic_flag"].items()))
        note("Експертів-людей під час розробки немає: на реальних анотаціях модуль ще не перевірявся, лише на синтетичних.", "info")
