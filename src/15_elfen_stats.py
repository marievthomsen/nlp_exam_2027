
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Results"/"ELFEN"/"full_results.csv"
RESULTS_PATH = ROOT / "Results"/"ELFEN"

SPEAKER = "speaker_id"    # speaker ID column in the results file
REFERENCE = "dreng"         # gender the other one is compared with
OTHER = "pige"
FEATURES = ["avg_dominance", "avg_arousal", "mtld"]

df = pd.read_csv(DATA_PATH,
                 usecols=[SPEAKER, "gender", "group", *FEATURES])
df = df[df["gender"].isin([REFERENCE, OTHER])]

rows = []
for feature in FEATURES:
    data = df.dropna(subset=[feature, SPEAKER, "group"])
    print(f"\nFitting {feature} on {len(data)} speeches...", flush=True)

    # fit on a standardised score (mean 0, SD 1), which is numerically much more stable
    sd = data[feature].std()
    data = data.assign(z=(data[feature] - data[feature].mean()) / sd)

    model = smf.mixedlm(
        f"z ~ C(gender, Treatment('{REFERENCE}')) + C(group)",
        data=data,
        groups=data[SPEAKER],  # random intercept per speaker
    )
    fit = model.fit(reml=True, method="powell")  # the default optimiser failed in testing

    term = f"C(gender, Treatment('{REFERENCE}'))[T.{OTHER}]"
    low, high = fit.conf_int().loc[term]
    speaker_var = fit.cov_re.iloc[0, 0]
    if not fit.converged or pd.isna(low):
        print(f"WARNING: the model for {feature} did not fit properly, do not use it")
    rows.append({
        "feature": feature,
        "speeches": len(data),
        "speakers": data[SPEAKER].nunique(),
        f"difference ({OTHER} - {REFERENCE})": fit.params[term] * sd,
        "ci_low": low * sd,
        "ci_high": high * sd,
        "p_value": fit.pvalues[term],
        "standardised": fit.params[term],
        # share of the remaining variation that is between speakers
        "icc": speaker_var / (speaker_var + fit.scale),
        "converged": fit.converged,
    })

table = pd.DataFrame(rows)
table.to_csv(RESULTS_PATH /"full_mixed_model.csv", index=False)
print()
print(table.set_index("feature").T.to_string())