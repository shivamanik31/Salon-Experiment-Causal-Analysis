"""
Salon Experiment & Causal Analysis
Beginner-friendly analysis script.

Run:
    pip install -r requirements.txt
    python analyze.py

The included CSV is SYNTHETIC practice data. Replace it with the official
internship dataset before claiming these results are real.
"""
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest
import math
from pathlib import Path

DATA = Path("data/salon_appointments_synthetic.csv")
df = pd.read_csv(DATA)

# 1) Prepare the experiment data (the post period is the test period).
test = df[df["quarter"] == "Post"].copy()
test["no_show"] = (test["status"] == "No-show").astype(int)
test["revenue_per_booking"] = test["total_revenue"]  # no-shows count as zero

# 2) Check that treatment and control have similar sample sizes (SRM).
counts = test["ab_group"].value_counts()
print("\\nGROUP COUNTS\\n", counts)
chi2, srm_p = stats.chisquare([counts.get("Treatment", 0),
                               counts.get("Control", 0)])
print("SRM chi-square p-value:", round(srm_p, 4))

# 3) Main metric: average revenue per booking.
treatment = test.loc[test.ab_group == "Treatment", "revenue_per_booking"]
control = test.loc[test.ab_group == "Control", "revenue_per_booking"]
difference = treatment.mean() - control.mean()
test_result = stats.ttest_ind(treatment, control, equal_var=False)
se = math.sqrt(treatment.var(ddof=1)/len(treatment) +
               control.var(ddof=1)/len(control))
ci_low, ci_high = difference - 1.96*se, difference + 1.96*se
print("\\nREVENUE PER BOOKING")
print("Treatment mean:", round(treatment.mean(), 2))
print("Control mean:", round(control.mean(), 2))
print("Difference:", round(difference, 2))
print("95% confidence interval:", (round(ci_low, 2), round(ci_high, 2)))
print("Welch t-test p-value:", round(test_result.pvalue, 5))

# 4) Guardrail: no-show rate.
no_t = test.loc[test.ab_group == "Treatment", "no_show"]
no_c = test.loc[test.ab_group == "Control", "no_show"]
z, p_no_show = proportions_ztest([no_t.sum(), no_c.sum()],
                                  [len(no_t), len(no_c)])
print("\\nNO-SHOW RATE")
print("Treatment:", round(no_t.mean()*100, 2), "%")
print("Control:", round(no_c.mean()*100, 2), "%")
print("Two-proportion test p-value:", round(p_no_show, 5))

# 5) Retention: identified clients with 2+ completed visits in test period.
known = test[test.client_id.notna()]
client_list = known[["client_id", "ab_group"]].drop_duplicates()
visits = (known[known.status == "Completed"]
          .groupby(["client_id", "ab_group"]).size()
          .rename("visits").reset_index())
retention = client_list.merge(visits, on=["client_id", "ab_group"], how="left")
retention["visits"] = retention["visits"].fillna(0)
retention["retained"] = (retention["visits"] >= 2).astype(int)
print("\\nRETENTION RATE\\n", retention.groupby("ab_group").retained.mean())

# 6) Difference-in-Differences for the separate historical change.
means = df.groupby(["historical_change_region", "quarter"]).total_revenue.mean().unstack()
did = ((means.loc[1, "Post"] - means.loc[1, "Pre"]) -
       (means.loc[0, "Post"] - means.loc[0, "Pre"]))
print("\\nDIFFERENCE-IN-DIFFERENCES estimate:", round(did, 2))

# 7) Power analysis: 5% significance, 80% power, $40 MDE, $250 SD.
required_n = math.ceil(TTestIndPower().solve_power(
    effect_size=40/250, power=0.80, alpha=0.05, ratio=1))
print("\\nREQUIRED SAMPLE SIZE per group:", required_n)

# 8) Segment view: check results by service.
print("\\nREVENUE BY SERVICE AND GROUP")
print(test.groupby(["service_name", "ab_group"]).total_revenue.mean().round(2))

print("\\nDone. See report/README for interpretation and limitations.")
