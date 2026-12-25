# AccountPulse Track A predictive models

The Track A release scores the 60-day win probability and AP-EV from pre-assignment features on the fictitious Maven benchmark. The original decision remains RETAIN_BASELINE.

## Files and integrity

The four XGBoost models and numeric preprocessing and calibration parameters come from the scorer identified by SHA-256 `e5328b5a588a7e9abab60dd898a8782b4af67cd69790ff61801f8dd9f423caba` in the [freeze manifest](FREEZE_MANIFEST.yaml). This export excludes the original Python object, benchmark rows, account identifiers, alternative estimators and training runtime. Source data are available from [Maven Analytics](https://mavenanalytics.io/data-playground/crm-sales-opportunities).

Download [accountpulse-weights-v1.zip](https://github.com/ReviveCoding/AccountPulse/releases/download/tracka-weights-v1/accountpulse-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/AccountPulse/releases/download/tracka-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/accountpulse-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.12 with NumPy and CPU XGBoost. The first command after installation exercises the saved imputers and returns a probability of 0.25 and AP-EV near 77.325.

~~~sh
python -m pip install numpy xgboost==3.4.1
python infer_tracka.py weights
python infer_tracka.py weights --rows opportunities.json
~~~

`opportunities.json` is a JSON array of objects. The `categorical` and `numeric` arrays in `preprocessing.json` list the fields used at engagement. Build the historical priors with [the Track A feature code](src/accountpulse/tracka_data.py). Missing values use the saved training defaults. The probabilities are calibrated with the frozen isotonic map. AP-EV combines bin-specific timing, win probability and conditional value, discounted at days 15 and 45.

For the study comparison follow the [research protocol](docs/RESEARCH_PROTOCOL.md) and the Maven replay instructions in the README with the original source package. Keep the 403 locked opportunities, original tie handling, realized-value denominator and 10% capacity. The score represents predictive ranking on the fictitious benchmark.

## Verification scope

On 64 generated feature rows the 71 encoded columns matched the frozen preprocessing pipeline exactly. Maximum absolute differences from the original predictors were below 1e-8 for probability and 3e-14 for AP-EV. The original locked study reported 24.2% value capture at 10% capacity for AP-EV and 29.2% for the business heuristic. The locked evaluation was not rerun.
