# Zenodo Tomato Dataset

The active real-data path uses the [2023-2025 Tomato dataset](https://doi.org/10.5281/zenodo.17217565), licensed CC BY 4.0. Cite He, Gong, and Zhang (2025) when using the data.

## Loading

The dashboard loads the dataset automatically. To use the same loader from Python:

```python
from config.settings import paths
from digital_twin.sensor_simulator import SensorSimulator

df = SensorSimulator.load_from_zenodo_tomato(data_dir=paths.raw_data_dir)
print(df.shape)
```

The full ZIP is 28.3 GB. The loader uses HTTP byte-range requests and caches only selected raw growth CSVs, sensor workbooks, and the joined result under `data/raw/zenodo_tomato/`; it does not download the full archive.

## Join Rules

- Growth targets come only from raw measured growth files. Files under `growth_index(after interpolation)` are not used as targets.
- Sensor features are the mean readings in the seven days before each plant-height measurement: `[measurement date - 7 days, measurement date)`. Readings on or after the target date are excluded.
- Plant-to-sensor groups use the crop-to-process mapping in the archive README. The loader uses process1, process2, process5, and process6, the groups available consistently in the sensor workbooks.
- Ambiguous plant identifiers, unsupported groups, missing measured plant heights, and windows without sensor records are excluded rather than filled with generated or constant values.
- Light is reported as light intensity; the dataset unit is not asserted to be PAR.

## Verified Build

The verified local build contains 1,221 matched records across 141 plant-season IDs:

| Year | Matched rows | Plant-season IDs | Observed growth dates |
| --- | ---: | ---: | ---: |
| 2023 | 432 | 48 | 9 |
| 2024 | 405 | 45 | 9 |
| 2025 | 384 | 48 | 8 |

Other raw growth rows are omitted when a documented sensor group is unavailable or the plant ID cannot be mapped confidently. Some 2024 growth records also have missing height measurements and are excluded. The resulting dataset is useful for real-data exploration, but each plant still has only 8-9 observed growth targets.

The processed table includes `sensor_window_start`, `sensor_window_days`, `sensor_observation_count`, `sensor_group`, and year-qualified `plant_id` fields to make the join auditable.

## Held-Out-Season Evaluation

To reproduce the exploratory run in a new output directory:

```bash
python -m evaluation.run_zenodo_experiment --output-dir results/my_zenodo_run --sequence-length 3 --epochs 35 --batch-size 32 --seed 42
```

The output directory must not already exist. The run saves the fitted preprocessing state, model checkpoints, test predictions, metrics, plots, split details, input checksum, settings, and library versions.

The current three-season run fits scalers and models using 2023 observations, uses 2024 for LSTM checkpoint selection, and evaluates once on 2025. Each sample uses the previous three observations from the same plant-season to predict its next observed height. The intervals between observations vary. Linear regression, random forest, and last-observed height are baselines. The random forest uses 200 trees, fixed defaults and the experiment seed; its parameters are recorded in the experiment metadata. No training scaler is fit on validation or test rows, and missing values are rejected rather than filled from future observations.

This remains an exploratory evaluation: plant observations within a season and sensor group are correlated, only three seasons are available, and the number of observations per plant is small. The process mapping and sensor assignment should be verified with the dataset authors, particularly where raw identifiers have prefixes not explicitly described in the README. Confirm height and light units before reporting values as centimetres or PAR. This protocol does not validate the reinforcement-learning controller.

## Citation

He, Y., Gong, Y., & Zhang, X. (2025). *2023-2025 Tomato dataset* (Version 1.0). Zenodo. https://doi.org/10.5281/zenodo.17217565