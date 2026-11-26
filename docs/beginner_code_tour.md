# Beginner Code Tour

This guide explains the important Python pages in the project and the order in which to read them. You do not need to understand every formula before running the project.

For a complete file-by-file list of functions, classes, scripts, and tests, see the [Python Cheat Sheet](python_cheat_sheet.md).

## What the project does

The project models a greenhouse in software. It creates or loads sensor readings, stores each reading as a digital-twin state, prepares time-series data, trains prediction models, evaluates them, and displays the results in a Streamlit dashboard.

```mermaid
flowchart LR
    A[Sensor data] --> B[DigitalTwinState]
    B --> C[GreenhouseDigitalTwin]
    C --> D[DataPreprocessor]
    D --> E[LSTM model]
    D --> F[Linear Regression baseline]
    E --> G[Evaluation]
    F --> G
    B --> H[Plant growth and dashboard]
    G --> H
```

The arrows describe the normal direction of data flow. The dashboard reads saved data and results; it does not normally train the models itself.

## Read the project in this order

### 1. `main.py`: the complete pipeline

Start with `run_pipeline()`. It is the best map of the whole project.

1. `SensorSimulator` creates synthetic data or loads the real Mendeley dataset.
2. Each row becomes a `DigitalTwinState` object.
3. `GreenhouseDigitalTwin.update_state()` stores the states in memory and SQLite.
4. `Evaluator.run_experiments()` preprocesses the data, trains both models, and calculates metrics.
5. Optional RL training runs only when `--train-rl` is supplied.

Try this first:

```powershell
python main.py --days 2 --epochs 2
```

The small values make the first run easier to inspect.

### 2. `config/settings.py` and `config/config.py`: project settings

These files collect paths and default settings in dataclasses. Other modules import `paths`, `sim_config`, and `model_config` instead of repeating folder names or model parameters.

When you need to change a default, check these files before editing many modules.

### 3. `digital_twin/state.py`: one greenhouse moment

`DigitalTwinState` is a dataclass. It holds one timestamp and the values observed at that time:

- `temperature`: degrees Celsius
- `humidity`: relative humidity percentage
- `co2`: parts per million
- `light_intensity`: PAR light in micromoles per square metre per second
- `plant_height`: centimetres
- `step`: the row or time-step number

Its `to_dict()`, `to_json()`, and `from_dict()` methods make the state easy to save or pass between modules.

### 4. `digital_twin/sensor_simulator.py`: where readings come from

`SensorSimulator.generate_dataset()` creates example greenhouse telemetry. Use it for development because it is local and reproducible when a seed is provided.

`load_from_mendeley()` converts the real tomato dataset into the columns expected by the rest of the project. If you add a sensor, this is one of the places that must know how to create or load the new column.

### 5. `digital_twin/environment.py`: simulated climate changes

This module contains the rules for how greenhouse conditions change over time. It is the physics-inspired part of the simulator. Read it after you understand the shape of a `DigitalTwinState`.

### 6. `digital_twin/twin.py`: the state manager

`GreenhouseDigitalTwin` keeps:

- `current_state`: the newest state
- `history`: states seen during the current run
- SQLite table `twin_telemetry`: persisted history when a database path is configured

`update_state()` is the main method. It updates memory and optionally writes the same state to SQLite.

### 7. `models/preprocess.py`: turning rows into learning examples

`DataPreprocessor` performs four simple jobs:

1. Sort rows by timestamp.
2. Fill missing sensor values.
3. Scale values to the range 0 to 1.
4. Build sliding windows of past observations.

For `sequence_length=24`, one training example uses 24 earlier rows to predict the next plant height. The LSTM receives a 3-D array:

```text
(number of examples, 24 time steps, number of features)
```

The linear-regression baseline receives the same window flattened into 2-D:

```text
(number of examples, 24 * number of features)
```

This is why the project has two input shapes: the models expect different representations of the same history.

### 8. `models/lstm_model.py` and `models/linear_regression_model.py`: two predictors

`LSTMModel` is the sequence model. It reads the order of observations in each window and is intended to learn time-dependent patterns.

`LinearRegressionModel` is the simpler baseline. It receives the flattened window and predicts from a weighted sum of its values.

The baseline is important: a complex model is only useful if it performs better than a simple, understandable alternative.

### 9. `models/trainer.py` and `models/predictor.py`: using trained models

`trainer.py` coordinates fitting and saving models. `predictor.py` provides prediction helpers for one step or a future horizon after a model has been trained.

### 10. `plant/plant.py`: simplified biology

`PlantGrowthModel` converts temperature, humidity, CO2, and light into stress or growth factors. It also tracks growing degree days and prevents growth from exceeding a maximum height.

This is a simplified research model, not a complete botanical simulation. Change it when you want to experiment with crop-growth assumptions.

### 11. `plant/lsystem.py` and `plant/renderer.py`: drawing the plant

`lsystem.py` creates a string using Lindenmayer replacement rules. `renderer.py` interprets that string as drawing commands and creates the Plotly figure shown in the dashboard.

The L-System is a visual representation. It is separate from the machine-learning prediction model.

### 12. `evaluation/`: measuring results

- `metrics.py` calculates MAE, RMSE, R2, and timing values.
- `comparison.py` places model results side by side.
- `plots.py` creates saved figures.
- `evaluator.py` runs the complete experiment and connects preprocessing, training, prediction, and metrics.

If you want to understand the reported numbers, read `evaluator.py` first, then `metrics.py`.

### 13. `optimization/env.py` and `optimization/agent.py`: optional RL experiment

`GreenhouseEnv` follows the Gymnasium interface:

- `reset()` starts an episode.
- `step(action)` changes the simulated climate and returns observation, reward, and stop flags.
- `observation_space` describes what the agent can see.
- `action_space` describes the controls it can use.

`RLAgent` trains a PPO agent in that environment. This path is optional and is only used with `python main.py --train-rl`.

### 14. `dashboard/app.py`: the interactive viewer

Streamlit reruns this file whenever a sidebar control changes. The page:

1. Loads a dataset with `get_real_sensor_data()`.
2. Selects one row with the timeline slider.
3. Converts that row into a `DigitalTwinState`.
4. Shows metric cards.
5. Renders four tabs using the component files below.

The dashboard components have one job each:

- `metrics_cards.py`: current sensor and plant values
- `twin_view.py`: telemetry history charts
- `lsystem_view.py`: procedural plant drawing
- `model_eval_view.py`: saved model metrics and figures
- `rl_view.py`: saved reinforcement-learning results

### 15. `tests/`: examples of expected behavior

Tests are small examples of how modules are supposed to be used. Start with:

- `tests/test_digital_twin.py` for state and persistence
- `tests/test_simulator.py` for generated data
- `tests/test_preprocess.py` for window shapes
- `tests/test_models.py` for predictions
- `tests/test_evaluation.py` for metrics

Run them with:

```powershell
pytest tests/
```

## Common beginner tasks

### Change the simulation duration

Use `--days` with `main.py` or edit the defaults in the configuration files.

### Add a new sensor

Update the state dataclass, the simulator or real-data loader, the preprocessor feature list, any relevant database insert/query code, and the dashboard metrics view. Add a focused test before changing the model.

### Change the model input history

Pass a different `sequence_length` through the configuration or evaluator. Remember that it changes both the LSTM input shape and the flattened linear-regression input size.

### Change what the dashboard displays

Keep `dashboard/app.py` responsible for page layout and controls. Put chart or metric details in the relevant file under `dashboard/components/`.

## A useful debugging habit

When a value looks wrong, follow it in this order:

`dashboard/app.py` -> `DigitalTwinState` -> source DataFrame -> `SensorSimulator` or loader.

For a model result, follow:

`evaluator.py` -> `preprocess.py` -> model file -> `metrics.py`.
