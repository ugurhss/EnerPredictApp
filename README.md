# Smart Office Energy Forecasting

A reproducible daily energy forecasting assignment using the **UCI Appliances Energy Prediction** dataset. Run the analysis, generate the report, and execute the tests with **Docker**. No local Python installation or ServBay setup is required.

[Project report (PDF, Turkish)](output/Akilli_Ofis_Enerji_Proje_Raporu.pdf) · [HTML report](output/rapor.html) · [Dataset attribution](DATA_SOURCE.md)

## Where to find the report, code, and data

- **Read the final assignment report:** [PDF report in Turkish](output/Akilli_Ofis_Enerji_Proje_Raporu.pdf).
- **Open the alternative report format:** [HTML report](output/rapor.html); download it together with [the charts](output/figures/) to view it locally.
- **Find the main analysis and model code:** [src/analysis.py](src/analysis.py).
- **Find the report generation code:** [src/report.py](src/report.py).
- **Find the next-day prediction code:** [src/predict.py](src/predict.py).
- **Find the original downloaded dataset:** [energydata_complete.csv](data/raw/energydata_complete.csv).
- **Check the source, license, and download details:** [DATA_SOURCE.md](DATA_SOURCE.md) and [download_metadata.json](data/raw/download_metadata.json).
- **Find the data download script:** [src/download.py](src/download.py).
- **Inspect the daily dataset and feature definitions:** [daily.csv](output/tables/daily.csv) and [feature_dictionary.csv](output/tables/feature_dictionary.csv).
- **Inspect the model comparison and final results:** [experiments.csv](output/tables/experiments.csv), [test_metrics.csv](output/tables/test_metrics.csv), and [test_predictions.csv](output/tables/test_predictions.csv).
- **Inspect the error case studies and charts:** [cases.csv](output/tables/cases.csv) and [output/figures/](output/figures/).
- **Find the tests:** [tests/test_analysis.py](tests/test_analysis.py).
- **Find the Docker setup:** [Dockerfile](Dockerfile) and [compose.yaml](compose.yaml).

The report was generated from this project's Python analysis of the downloaded **UCI Appliances Energy Prediction data**, following the supplied assignment PDF. It is not a report downloaded or copied from the internet. The separate Building Data Genome 2 office-data exploration is outside the final assignment report and this repository.

## Quick start

Install and start Docker with Docker Compose v2, then run:

```sh
git clone https://github.com/ugurhss/akilli-ofis-enerji-tahmini.git
cd akilli-ofis-enerji-tahmini
docker compose build
docker compose run --rm analysis
```

**Docker validation:** the project owner confirmed that Docker execution works on another device. This is owner-reported verification; no operating system or device specifications were supplied.

The image uses Python 3.11 and installs the pinned packages from `requirements.txt`. The original CSV is included. Internet access is needed to build the image; the analysis runs offline once the image is available.

Generated files are saved to the **`output/` directory on your computer** through a bind mount:

- `output/Akilli_Ofis_Enerji_Proje_Raporu.pdf`: complete assignment report.
- `output/rapor.html`: browser-readable report; keep `output/figures/` alongside it.
- `output/tables/`: daily data, feature dictionaries, experiments, metrics, predictions, and case studies.
- `output/figures/`: exploratory, prediction, error, and feature-importance charts.
- `output/model.joblib`: locally generated forecasting bundle.
- `output/manifest.json`: data provenance, checksum, and actual runtime package versions.

Each complete run replaces the generated results in `output/`. The raw data mount is read-only during analysis.

## Run tests

```sh
docker compose run --rm analysis python -m pytest -q tests/test_analysis.py
```

The nine tests cover Wh-to-kWh conversion, incomplete-day handling, future-information leakage, calendar-aligned lag and rolling features, duplicate/off-grid timestamps, training-only preprocessing, chronological splits, and prediction publication checks. The repository includes the saved outputs needed by the tests; running the analysis regenerates them.

## Historical next-day prediction

```sh
docker compose run --rm analysis python src/predict.py \
  --csv data/raw/energydata_complete.csv \
  --date 2016-05-27
```

This example uses only measurements available through **26 May 2016** and ignores partial measurements from the target day. The saved baseline predicts **9.32 kWh**. It is a historical demonstration, not a live forecast.

Prediction stops when required historical measurements are missing, timestamps are invalid, physical checks fail, or inputs fall outside the saved reference feature ranges. The optional residual-based interval in the JSON output is not a guaranteed error bound or an assignment acceptance threshold. Only load model bundles from trusted sources.

## Rebuild the report without retraining

```sh
docker compose run --rm analysis python -c "from pathlib import Path; import sys; sys.path.insert(0, 'src'); from report import build_report; build_report(Path.cwd())"
```

## Without Compose

The same project can be run directly with Docker. Use these commands from the repository root:

```sh
docker build -t office-energy .
docker run --rm -v "$(pwd)/output:/app/output" office-energy
docker run --rm -v "$(pwd)/output:/app/output" office-energy \
  python -m pytest -q tests/test_analysis.py
```

The `$(pwd)` syntax above is for a POSIX shell. Docker Compose is the simpler option across operating systems. On Linux, generated files may be owned by the container's user; add `--user "$(id -u):$(id -g)"` to `docker compose run` when you need files to retain your host user ownership.

## Method and results

The dataset contains **19,735 ten-minute measurements**, producing **136 complete daily records** and **129 feature-ready records**. The chronological split contains **86 training days, 21 validation days, and 22 final-test days**.

The target is `daily_energy_kwh = sum(Appliances) / 1000`. The source measurements are already interval energy in Wh, so no additional time multiplier is applied. Lighting is a separate predictor and is not added to the target. Incomplete daily targets are not filled with zeros.

Compared approaches:

- **Baseline:** consumption on the same weekday of the previous week (`lag_7`).
- **Additional naive method:** consumption on the previous day (`lag_1`).
- **Ridge:** a small regularization search with history, weather, and lighting feature ablations.
- **Random Forest:** a limited search over tree depth and minimum leaf size.

Features include calendar information, past consumption, strictly historical rolling summaries, previous-day weather and lighting, and the measured indoor/outdoor temperature difference. Same-day realized measurements never enter a next-day forecast. Imputation and scaling are fitted inside training pipelines.

Model selection considers validation MAE, RMSE, high-consumption-day errors, explainability, and operational simplicity. Dominated candidates are removed; a simpler non-dominated method is preferred. There is no invented weighted success score, required percentage gain, or operational error acceptance threshold.

The selected weekly baseline has a saved final-test **MAE of 3.57 kWh**, **RMSE of 5.42 kWh**, and **WAPE of 26.16%**. High-consumption-day underprediction is reported explicitly. High/low groups use training-set quartiles for descriptive error analysis; they are not building capacity limits.

During the earlier report revision, validation comparisons were updated and the selected baseline and test dates remained unchanged. Previously calculated results for that baseline were preserved. That previously inspected period is not presented as a new, unseen test. A normal Docker analysis run reproduces the full experiment; it does not tune models using final-test results.

## Scope and limitations

The required UCI source describes a **Belgian house**, not a measured office. The report retains the assignment's office planning context while making this source limitation explicit. Its approximately 4.5-month observation period does not establish annual generalization or production readiness for a real office.

The Turkish report follows the assignment's fourteen sections, includes the data dictionary and reproducibility details, and ends with the requested one-page human-supervised agent transition plan. Recommendations are labeled as recommendations. The application does not control equipment or make financial decisions automatically.

## Repository structure

```text
Dockerfile
compose.yaml
requirements.txt
DATA_SOURCE.md
data/raw/
  energydata_complete.csv
  download_metadata.json
src/
  analysis.py
  report.py
  predict.py
  download.py
tests/
  test_analysis.py
output/
  tables/
  figures/
  Akilli_Ofis_Enerji_Proje_Raporu.pdf
  rapor.html
.github/workflows/docker.yml
```

The [GitHub Actions workflow](.github/workflows/docker.yml) is configured to build the Docker image and run the analysis, tests, and historical prediction with container networking disabled. The Docker build context excludes local environments, credentials, temporary files, and separate exploratory datasets.

## Data source and license

Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G). [Official dataset page](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction).

The dataset is distributed under **CC BY 4.0**. It was downloaded on **7 December 2026 (Europe/Istanbul)**. The original CSV is retained unchanged; derived daily tables and features are documented in the report. See [DATA_SOURCE.md](DATA_SOURCE.md) for the checksum and redistribution attribution.
