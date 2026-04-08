# drift-detector

Production-quality data drift detection for ML models. Detects when your production data distribution shifts away from training data — before it silently degrades model performance.

## Features

- **5 statistical tests**: Kolmogorov-Smirnov, Population Stability Index (PSI), Chi-squared, Jensen-Shannon divergence, Wasserstein distance
- **Auto test selection**: continuous features use KS + PSI + Wasserstein + JS; categorical use Chi-squared + PSI
- **Prediction drift monitoring**: regression (KS + Wasserstein) and classification (Chi-squared + PSI)
- **Severity levels**: `none` / `warning` / `critical` with actionable recommendations
- **Windowed monitoring**: `BatchWindow` and `SlidingWindow` for streaming data
- **CLI**: `drift-detector run`, `drift-detector batch`, `drift-detector summary`
- **CI-friendly exit codes**: `0` = no drift, `1` = warning, `2` = critical

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.9. Dependencies: `numpy`, `pandas`, `scipy`, `click`, `rich`, `pyyaml`.

## Quick Start

### Python API

```python
from drift_detector import DriftMonitor

monitor = DriftMonitor()
monitor.fit(train_df, prediction_col="score")

report = monitor.detect(production_df)

print(report.severity)            # Severity.CRITICAL
print(report.drifted_features)    # ['age', 'income', 'employment']
print(report.to_json())           # full structured JSON report
```

### CLI

```bash
# Single batch comparison
drift-detector run \
  --reference train.csv \
  --current   prod_sample.csv \
  --prediction-col score \
  --output report.json

# Process a directory of batches
drift-detector batch \
  --reference train.csv \
  --data-dir  /data/daily/ \
  --output-dir /reports/

# Pretty-print a saved report
drift-detector summary report.json
```

## Statistical Tests

| Test | Type | Best for |
|---|---|---|
| Kolmogorov-Smirnov | p-value | Continuous; large samples (n > 500) |
| Population Stability Index | threshold | Continuous + categorical; operational monitoring |
| Chi-squared | p-value | Categorical frequency comparison |
| Jensen-Shannon divergence | threshold | Small samples; symmetric drift measure |
| Wasserstein distance | threshold (σ-normalized) | Continuous; sensitive to tail/magnitude shifts |

### Severity thresholds

**PSI**: `< 0.10` → none, `0.10–0.20` → warning, `≥ 0.20` → critical  
**KS / Chi-squared**: `p < 0.05` → warning, `p < 0.01` → critical  
**Wasserstein**: `> 0.1σ` → warning, `> 0.3σ` → critical  
**Jensen-Shannon**: `> 0.10` → warning, `> 0.20` → critical

## Configuration

Override defaults via YAML or dict:

```python
from drift_detector import DriftMonitor, MonitorConfig

config = MonitorConfig.from_yaml("config/default.yaml")
# or
config = MonitorConfig.from_dict({"ks_alpha": 0.01, "psi_bins": 20})

monitor = DriftMonitor(config=config)
```

```yaml
# config/default.yaml
psi_bins: 10
psi_thresholds:
  warning: 0.10
  critical: 0.20
ks_alpha: 0.05
chi2_alpha: 0.05
wasserstein_thresholds:
  warning: 0.1
  critical: 0.3
js_thresholds:
  warning: 0.10
  critical: 0.20
tests_continuous: [ks, psi, wasserstein, js]
tests_categorical: [chi2, psi]
```

## Windowed / Streaming Monitoring

```python
from drift_detector import DriftMonitor, BatchWindow, SlidingWindow

monitor = DriftMonitor()
monitor.fit(train_df)

# Batch: flush every 500 rows
window = BatchWindow(size=500)
for row in stream:
    batch = window.push(row)
    if batch is not None:
        report = monitor.detect(batch)

# Sliding: always use last 500 rows
window = SlidingWindow(size=500)
for row in stream:
    report = monitor.detect(window.push(row))
```

## Running Tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Project Structure

```
src/drift_detector/
├── stats/              # Statistical test implementations
│   ├── ks.py           # Kolmogorov-Smirnov
│   ├── psi.py          # PSI (continuous + categorical)
│   ├── chi2.py         # Chi-squared
│   ├── js_divergence.py
│   └── wasserstein.py
├── detectors/          # Per-feature and prediction detectors
├── monitor.py          # DriftMonitor — main API
├── report.py           # DriftReport, Severity
├── window.py           # BatchWindow, SlidingWindow
├── config.py           # MonitorConfig
└── cli.py              # CLI entry point
```

## Demo

```bash
python examples/demo.py
```

Simulates a loan application model under an economic downturn scenario with significant distribution shift across all features.
