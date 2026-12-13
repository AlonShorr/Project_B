# t13 – מדיניות וקטורי α (הרצת פתרון של POMDP ב-runner)

קבצים: `AlphaPolicy` ב-`lidar_sim/policies.py`, ‏`read_policy_xml` / `write_policy_xml` / `qmdp_alpha_vectors` ב-`lidar_sim/pomdp_io.py`, ‏`lidar_sim/test_alpha_policy.py` (בדיקות), הרשומה `policy.params.alpha` ב-`configs/default.yaml`.

---

## 1. מה זה עושה

פותר POMDP כמו SARSOP מחזיר קובץ `.policy`: קבוצה של וקטורי α. לכל וקטור `Γ_k` יש פעולה `act[k]`, ולכל אמונה `b`:

$$\pi(b) = act\big[\arg\max_k \; \Gamma_k \cdot b\big], \qquad V(b) \approx \max_k \Gamma_k \cdot b$$

‏`AlphaPolicy` קוראת את הקובץ, מעדכנת אמונה בכל צעד (עדכון בייס של §3.4, אותו `BayesFilter` ש-Project A משתמש בו), ובוחרת פעולה לפי הנוסחה. היא נרשמת כמדיניות `alpha`, כך שהיא רצה דרך אותו `runner.py` כמו כל מדיניות אחרת (t13.1), ונותנת את אותו CSV.

## 2. איך מריצים

הדרך הקצרה היא `scripts/solve_sarsop.sh small/m5_a`, שמייצא ופותר בבת אחת (t12, ‏`t12_sarsop.md`). ידנית:

```bash
python build_pomdp.py --maze small/m5_a --out results/pomdp/m5_a.pomdp
pomdpsol results/pomdp/m5_a.pomdp --precision 0.01 --timeout 3600 -o results/pomdp/m5_a.policy
python runner.py --set maze.name=small/m5_a --policy alpha \
    --set policy.params.alpha.pomdp_file=results/pomdp/m5_a.pomdp \
    --set policy.params.alpha.policy_file=results/pomdp/m5_a.policy \
    --n-runs 500 --out results/alpha_m5_a.csv
```

## 3. פרטים שחשוב לדעת

- **המודל של האמונה הוא המודל שבקובץ.** ‏T, ‏C ו-Z נקראים מה-`.pomdp` שנפתר, לא נבנים מחדש מה-config. כך המדיניות תמיד מעדכנת אמונה עם המודל שהיא נפתרה בשבילו. כשמריצים אותה על סביבה עם רעש אחר (למשל MuJoCo, ‏m4), ההבדל מופיע כ-`n_fallbacks`, וזה בדיוק מה שאנחנו רוצים למדוד.
- **מיפוי תצפיות.** בקובץ יש רק התצפיות שאפשר לראות במבוך (t10, סעיף 2.3). ‏`<name>.obs.json` שליד הקובץ ממפה כל תצפית בקובץ לקוד של `sensing.py`. קוד שלא בקובץ הוא תצפית בלתי אפשרית לפי המודל, ונספר כ-fallback כמו כל תצפית בלתי אפשרית.
- **ההתחלה.** הקובץ מתחיל במצב `init` (t10, סעיף 2.8). הרובוט מתחיל מיד אחריו: מ-`b₀` אחרי התיקון עם התצפית של ה-reset. הרכיבים של `init` ו-`term` באמונה הם 0.
- **שמירה מפני מבוך לא נכון.** ‏`reset` משווה את ה-hash של המבוך (קירות ותאי מטרה) ל-hash שנשמר ב-`.obs.json`, ונכשל אם הם שונים.
- **ה-hash של הניסוי.** הנתיבים לקבצים הם חלק מ-`policy.params.alpha`, ולכן נכנסים ל-`config_hash` ול-sidecar. λ ו-γ כתובים בראש קובץ ה-`.pomdp`.
- **פורמט הקובץ.** ‏`read_policy_xml` קורא את ה-XML של APPL: ‏`<Vector action="a" obsValue="0">…</Vector>` וגם `<SparseVector>` עם `<Entry>i v</Entry>`. ‏`obsValue` שונה מ-0 שייך למודלים מפורקים (MOMDP) ולא נתמך.

## 4. בדיקה בלי פותר: QMDP

הבדיקות משתמשות בוקטורים של QMDP (Littman et al. 1995): פותרים את ה-MDP עם תצפית מלאה על אותם T ו-R, ולוקחים וקטור אחד לכל פעולה, `Γ_a(s) = Q_MDP(s, a)`. זו מדיניות α תקינה (חלשה יותר מ-SARSOP), אז היא בודקת את כל השרשרת: ייצוא, קריאת `.policy`, עדכון אמונה ובחירת פעולה ב-runner. ‏`qmdp_alpha_vectors` ו-`write_policy_xml` מייצרים אותה.

תוצאה ראשונית, 500 ריצות לכל מבוך, config ברירת המחדל (`λ = 50`, ‏`γ = 0.999`):

| מבוך | מדיניות | הצלחות | התנגשויות | T ממוצע (הצלחות) | `-(T + λ·fail)` | ‏V(init) של QMDP |
|---|---|---|---|---|---|---|
| m5_a | QMDP | 500 | 0 | 2.92 | ‎-2.92 | ‎-2.90 |
| m5_a | Project A | 500 | 0 | 2.93 | ‎-2.93 | |
| m5_b | QMDP | 500 | 0 | 4.20 | ‎-4.20 | ‎-3.96 |
| m5_b | Project A | 499 | 1 | 4.32 | ‎-4.42 | |
| m5_c | QMDP | 497 | 3 | 7.09 | ‎-7.37 | ‎-7.21 |
| m5_c | Project A | 499 | 1 | 7.50 | ‎-7.60 | |

אין הכרזות שגויות ואין fallbacks. הערך של QMDP ב-`init` גבוה מהציון שנמדד בכל המבוכים, כמצופה: QMDP מניח שאחרי צעד אחד הכול ידוע, ולכן הוא חסם עליון אופטימי. ההבדלים בין המדיניות קטנים ב-5×5, כי במבוכים האלה הלוקליזציה מהירה. אלה מספרים ראשוניים בלבד, בלי רווחי סמך; ההשוואה עם SARSOP נמצאת ב-`t12_sarsop.md`, והחזית ב-t14.

## 5. הבדיקה מול SARSOP

נעשה ב-t12 (`t12_sarsop.md`, סעיף 4.2): עם `.policy` אמיתי של SARSOP, 1,000 ריצות לכל מבוך 5×5 ו-10×10, והציון הממוצע נופל בתוך רווח הסמך של החסמים של SARSOP בכל המבוכים. אין fallbacks ואין הכרזות שגויות.
