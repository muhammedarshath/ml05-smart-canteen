# ML-05 Smart Canteen Food Waste Planner

Forecasts next-service demand per menu item and recommends prep quantities that balance waste cost vs lost-sales cost.
Cybernaut mini project ML-05. Team/Student ID: ____  Mentor: ____

## Setup
```
pip install -r requirements.txt
```
## Run (in order, from the project folder)
```
python src/01_generate_data.py      # synthetic data (seed 42) -> data/
python src/02_eda_reconcile.py      # FR-01 reconciliation, censored days, 3 plots
python src/03_train_evaluate.py     # baselines + ridge/RF, holdout results, saves model.joblib
python src/04_simulate_policies.py  # FR-04 three-policy costs
python tests/test_acceptance.py     # AT-01..AT-03 evidence
python src/planner_cli.py --date 2026-12-14 --event 1
python src/planner_cli.py --date 2026-12-14 --override I2=200 --shortage-mult 2
python src/planner_cli.py --closure 2026-11-20 --reason "strike"   # then re-run 03
python src/planner_cli.py --dashboard                              # outputs/dashboard.html
python src/make_report.py                                          # final_report.pdf
```
## Edit for your own variant (mentor-assigned)
Item list and cost matrix: `ITEMS` in `src/common.py` (unit_cost, price, shelf_life_days, shortage_penalty, max_prep).
## Real data
Fill `data/spot_counts_TEMPLATE.csv` with 2 real observed days (never invent them). Document one real surprising day.
## Limits
Synthetic data; 80% intervals under-cover on holdout (about 0.5); lunch slot only; no food-safety judgments.
## AI-usage disclosure
This project was built with assistance from Claude (Anthropic) for code and structure. The student must be able to reproduce and explain all code.
## Sources
Marschak/Arrow-Harris-Marschak newsvendor model (1951); Kaplan & Meier (1958); Hyndman & Athanasopoulos, FPP3 (2021); Pedregosa et al., scikit-learn (2011).

## Web app and deployment (optional)
`app.py` is a Streamlit manager dashboard (date, event/rain/exam, shortage multiplier, overrides).
Local: `pip install -r requirements.txt` then `streamlit run app.py`.
Cloud: push the folder to GitHub, then on share.streamlit.io choose the repo, branch main, main file `app.py`.
Keep `model.joblib`, `data/` and `outputs/` in the repo. `requirements_report.txt` is only for plots/report.
