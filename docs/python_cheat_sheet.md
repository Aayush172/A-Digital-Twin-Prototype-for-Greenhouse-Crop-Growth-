# Python Cheat Sheet: Every Project File

This is a file-by-file reference for beginners. A Python file is often called a
module. A module can define functions and classes, or it can run instructions
from top to bottom like a script.

## First: how to read a function

```python
def function_name(input_value: int) -> str:
    return str(input_value)
```

- `def` starts a function definition.
- `input_value` is an argument supplied by the caller.
- `-> str` documents the expected return type.
- `return` sends a result back to the caller.
- A class groups data and functions. A method is a function inside a class.
- A name beginning with `_` is an internal helper. It is still useful to read,
  but other modules normally call the public methods instead.

## The complete flow

```text
main.py
  -> SensorSimulator or a dataset loader
  -> DigitalTwinState objects and SQLite history
  -> DataPreprocessor
  -> Linear Regression and PyTorch LSTM
  -> metrics, plots, and saved model files
  -> dashboard/app.py reads the saved data
```

The optional RL path branches from `main.py` and uses `optimization/env.py`
and `optimization/agent.py`.

## 1. Project entry points and configuration

### [`main.py`](../main.py)

**Purpose:** command-line entry point for the whole experiment.

**Important function:** `run_pipeline(days, seed, epochs, use_real_data,
sample_size, train_rl, rl_timesteps)`.

**How it works:**

1. Creates a `SensorSimulator`.
2. Generates synthetic rows or loads the Mendeley dataset.
3. Saves rows to `data/greenhouse_dataset.csv`.
4. Converts each row into `DigitalTwinState` and stores it in SQLite.
5. Calls `Evaluator.run_experiments()` to train and compare models.
6. Optionally creates and trains the PPO RL agent.

The `if __name__ == "__main__"` block reads command-line arguments. That block
means importing `main` does not automatically start a long experiment.

Try a small run:

```powershell
python main.py --days 2 --epochs 2
```

### [`config/config.py`](../config/config.py)

**Purpose:** defines configuration data using dataclasses.

- `SimulationConfig` stores simulation days, time interval, seed, and noise.
- `ModelConfig` stores sequence length, train split, batch size, epochs, and
  LSTM settings.
- `PathConfig` stores paths for data, database, results, models, and figures.

These classes only hold settings. They do not run the simulation.

### [`config/settings.py`](../config/settings.py)

Creates shared instances named `paths`, `sim_config`, and `model_config`.
It also creates required directories at import time. Other modules import these
objects so folder names are defined in one place.

### [`utils/constants.py`](../utils/constants.py)

Stores fixed values such as optimal tomato temperature, humidity, CO2, light,
maximum height, default seed, sequence length, and training settings. A
constant is a named value that prevents the same number being copied everywhere.

## 2. Digital twin and data generation

### [`digital_twin/state.py`](../digital_twin/state.py)

`DigitalTwinState` is a dataclass representing one moment in the greenhouse.
Its fields are timestamp, temperature, humidity, CO2, light, plant height, and
step number.

- `to_dict()` converts the object into a dictionary.
- `to_json()` converts that dictionary into a JSON string.
- `from_dict(data)` creates a state object from a dictionary.

This is the shared data shape used by the simulator, database, RL environment,
and dashboard.

### [`digital_twin/environment.py`](../digital_twin/environment.py)

`GreenhouseEnvironment` creates physics-inspired sensor values for a time.

- `__init__(...)` stores baseline temperature, humidity, CO2, and maximum PAR.
- `compute_environmental_reading(dt, noise_level, seed_rng)` calculates light,
  temperature, humidity, and CO2 from the time of day, then adds controlled
  random noise. It returns a dictionary, not a `DigitalTwinState`.

The light is near zero at night and peaks during the day. Humidity is made
roughly opposite to temperature, and daylight reduces CO2.

### [`plant/plant.py`](../plant/plant.py)

`PlantGrowthModel` turns environmental conditions into a height increase.

- `reset()` sets accumulated growing degree days back to zero.
- `compute_temperature_factor(temp)` returns a 0-to-1 temperature suitability.
- `compute_light_factor(par_light)` returns a light suitability using a
  saturation curve.
- `compute_co2_factor(co2)` estimates CO2 growth benefit.
- `compute_humidity_factor(humidity)` estimates humidity stress.
- `compute_step_growth(...)` multiplies the factors, applies a logistic maximum
  height effect, and returns centimetres of growth for the time interval.

This is a simplified model for a prototype, not a complete plant simulator.

### [`digital_twin/sensor_simulator.py`](../digital_twin/sensor_simulator.py)

`SensorSimulator` combines the environment and plant model into a DataFrame.

- `__init__(seed, noise_level)` creates a reproducible random generator.
- `generate_dataset(days, interval_minutes, start_date)` loops over timestamps,
  requests environmental readings, updates plant height, and returns one row
  per time step.
- `load_from_csv(csv_path)` reads a CSV, renames common sensor column names,
  parses timestamps, sorts rows, and creates a step column.
- `load_from_mendeley(...)` delegates real-data loading to the Mendeley loader.
- `load_from_kaggle_agc(...)` delegates AGC data loading to the Kaggle loader.

The generated DataFrame uses the canonical columns `step`, `timestamp`,
`temperature`, `humidity`, `co2`, `light_intensity`, and `plant_height`.

### [`digital_twin/twin.py`](../digital_twin/twin.py)

`GreenhouseDigitalTwin` is the state manager and optional SQLite writer.

- `__init__(db_path)` prepares memory fields and optionally the database.
- `_init_database()` creates the `twin_telemetry` table.
- `_ensure_connection()` opens or reuses the SQLite connection.
- `update_state(new_state, persist)` makes a state current, adds it to memory,
  and optionally inserts/replaces its database row.
- `load_history_from_db()` returns saved rows as a DataFrame.
- `get_history_dataframe()` converts in-memory states to a DataFrame.
- `get_current_metrics_summary()` returns display-friendly current values.
- `close()` releases the SQLite file handle; `__del__()` calls it during cleanup.

## 3. Dataset loaders

### [`utils/mendeley_loader.py`](../utils/mendeley_loader.py)

`MendeleyTomatoDataset` loads the real tomato microclimate files.

- `load_processed_csv()` reads an already-normalized CSV if available.
- `download_dataset(force)` downloads the ZIP file when needed.
- `extract_dataset(force)` unpacks the ZIP file.
- `load_environment_data()` reads temperature, humidity, and light files,
  including the local Excel layout, then standardizes columns.
- `load_plant_data()` reads plant measurement CSV files.
- `_standardize_env_columns(df)` maps source column names to project names.
- `create_unified_dataset(env_df, plant_df)` joins environment and plant data
  into the model-ready schema.
- `load_full_dataset(download, extract)` chooses cached or downloaded data,
  combines it, and returns the final DataFrame.
- `save_to_csv(df, output_path)` writes processed data for later runs.

### [`utils/kaggle_loader.py`](../utils/kaggle_loader.py)

`KaggleGreenhouseDataset` performs the same job for the Autonomous Greenhouse
Challenge data.

- `download_dataset()` uses `kagglehub` to obtain the dataset.
- `_score_columns(columns)` gives a CSV a score based on useful sensor names.
- `_find_best_csv(root)` scans nested folders and chooses the best-scoring CSV.
- `_standardize(df)` renames columns, fills missing sensor columns, converts
  numeric data, creates timestamps when necessary, and returns the canonical
  seven columns.
- `load_processed_csv()` reads and re-normalizes the cached CSV.
- `load_full_dataset(download, sample)` loads, standardizes, caches, and can
  sample rows for a quick experiment.

## 4. Machine-learning preparation and models

### [`models/preprocess.py`](../models/preprocess.py)

`DataPreprocessor` converts a table into learning examples.

- `fit_transform(df)` sorts by time, fills missing values, and scales features
  and the target to 0 through 1.
- `create_sequences(df_scaled)` creates LSTM windows. With length 24, the first
  24 rows predict row 25. Output shape is `(samples, 24, features)`.
- `create_tabular_lagged_features(df_scaled)` flattens each 3-D window into a
  2-D row for Linear Regression.
- `split_train_test(X, y, train_ratio)` makes a chronological split, keeping
  later observations for testing.
- `inverse_transform_target(y_scaled)` converts predicted scaled heights back
  to centimetres.

### [`models/linear_regression_model.py`](../models/linear_regression_model.py)

`BaselineLinearRegressionModel` wraps scikit-learn's simple baseline.

- `fit(X_train, y_train)` learns weights and records training time.
- `predict(X)` produces heights and records inference time.
- `save(filepath)` writes the trained estimator with `joblib`.
- `load(filepath)` restores it and marks it trained.

The baseline answers: can a simple weighted combination of previous readings
already predict growth well?

### [`models/lstm_model.py`](../models/lstm_model.py)

`GreenhouseLSTMModel` uses two stacked PyTorch LSTM layers and a dense output head.

- `fit(...)` trains the recurrent and dense weights with Adam and records
  training and validation loss.
- `predict(X)` runs the model in evaluation mode on a batch of sequences.
- `save(filepath)` and `load(filepath)` use PyTorch checkpoints. Models saved
  by the former NumPy implementation must be retrained.

The important beginner idea is that an LSTM reads a sequence one time step at a
time, while Linear Regression receives the same history as one flattened row.

### [`models/trainer.py`](../models/trainer.py)

`ModelTrainer` is a small coordinator.

- `train_baseline_linear_regression(...)` creates, trains, and saves the
  baseline.
- `train_lstm_model(...)` creates, trains, checkpoints, and saves the LSTM.

It keeps file-saving details out of `Evaluator`.

### [`models/predictor.py`](../models/predictor.py)

`GrowthPredictor` is the real-time prediction interface.

- `predict_next_height_cm(recent_history_df, model_type)` takes the latest
  history, preprocesses it, selects LSTM or Linear Regression, predicts one
  scaled value, and converts it to centimetres.

It raises an error if there are too few history rows or an unknown model name.

## 5. Evaluation and figures

### [`evaluation/evaluator.py`](../evaluation/evaluator.py)

`Evaluator.run_experiments(raw_df, sequence_length, epochs, batch_size)` is the
experiment coordinator. It preprocesses data, trains both models, predicts on
the test set, converts predictions to centimetres, computes metrics, saves the
comparison CSV and figures, and returns all important objects and arrays.

### [`evaluation/metrics.py`](../evaluation/metrics.py)

`compute_regression_metrics(y_true, y_pred, training_time, inference_time)`
calculates MAE, RMSE, R2, and timing values. Lower MAE/RMSE is better; R2 closer
to 1 is generally better.

### [`evaluation/comparison.py`](../evaluation/comparison.py)

`ModelComparison.create_comparison_dataframe(metrics_lr, metrics_lstm)` puts
both metric dictionaries into a DataFrame and calculates percentage improvement
of LSTM error over the Linear Regression baseline.

### [`evaluation/plots.py`](../evaluation/plots.py)

- `save_and_show_figure(fig, filepath)` creates the output folder, saves a PNG,
  and closes the Matplotlib figure.
- `plot_actual_vs_predicted(...)` compares true heights with both predictions.
- `plot_residuals(...)` shows prediction errors as scatter plots and histograms.
- `plot_training_loss(history_dict)` shows training and validation loss by epoch.

## 6. Plant structure and dashboard

### [`plant/lsystem.py`](../plant/lsystem.py)

`LSystemGenerator` builds a string representation of a branching plant.

- `generate_string(iterations)` repeatedly replaces symbols using rules such as
  `X -> F[+X][-X]FX`.
- `get_iteration_depth_from_height(plant_height_cm)` chooses 1 to 4 expansion
  levels based on the current height.

### [`plant/renderer.py`](../plant/renderer.py)

`PlantRenderer` turns the L-System string into a Plotly drawing.

- `generate_turtle_geometry_2d(lsystem_str, base_step_len)` interprets `F`,
  `+`, `-`, `[`, and `]` as turtle drawing commands and returns line segments
  and leaf points.
- `render_plotly_2d(plant_height_cm)` chooses expansion depth and scale, then
  builds the interactive Plotly figure.

### [`dashboard/app.py`](../dashboard/app.py)

This is the Streamlit entry point. It creates controls, loads data, selects one
timeline row, creates a `DigitalTwinState`, and displays four tabs.

- `get_real_sensor_data(sample_size)` loads Mendeley data or falls back to the
  generated CSV, fixes required columns, optionally samples rows, and returns
  `(dataframe, source_name)`.

Streamlit reruns this file when a widget changes. The component files below
keep each tab's display code separate.

### [`dashboard/components/metrics_cards.py`](../dashboard/components/metrics_cards.py)

`render_metrics_cards(state)` displays the current temperature, humidity, CO2,
PAR light, and plant height as five KPI cards.

### [`dashboard/components/twin_view.py`](../dashboard/components/twin_view.py)

`render_twin_telemetry_view(df_history)` draws temperature/humidity, CO2, and
light time-series charts. It stops early with an info message for an empty
DataFrame.

### [`dashboard/components/lsystem_view.py`](../dashboard/components/lsystem_view.py)

`render_lsystem_view(current_height_cm)` creates a `PlantRenderer`, asks for a
Plotly plant figure, and places it in Streamlit.

### [`dashboard/components/model_eval_view.py`](../dashboard/components/model_eval_view.py)

`render_model_eval_view(results_dir, figures_dir)` reads the saved metrics CSV
and displays the comparison table and PNG figures when they exist.

### [`dashboard/components/rl_view.py`](../dashboard/components/rl_view.py)

`render_rl_view(results_dir, models_dir, current_state)` reads saved PPO
results, shows evaluation metrics, loads the saved agent, and displays its
current recommended controls. If artifacts are missing, it explains how to
create them.

## 7. Reinforcement learning

### [`optimization/env.py`](../optimization/env.py)

`GreenhouseEnv` follows the Gymnasium environment interface.

- `reset()` returns the initial five-number observation.
- `step(action)` applies four controls, updates climate and plant height,
  calculates reward, and returns observation, reward, termination flags, and
  extra information.
- `_get_observation()` converts the current state to a NumPy array.
- `_calculate_growth_factor(...)` estimates growth suitability from climate.
- `_calculate_reward(growth_factor, action)` rewards growth and good conditions
  while penalizing energy use.
- `render()` prints a simple text status every day.
- `close()` is the cleanup hook required by the environment interface.

The action is `[heating, humidification, co2_injection, lighting]` and the
observation is `[temperature, humidity, co2, light, plant_height]`.

### [`optimization/agent.py`](../optimization/agent.py)

`RLAgent` wraps stable-baselines3 PPO.

- `CustomLoggingCallback._on_step()` records episode rewards and lengths.
- `RLAgent.train(total_timesteps, ...)` trains PPO, saves the ZIP model, and
  returns training history.
- `evaluate(n_eval_episodes)` runs deterministic episodes and summarizes reward,
  episode length, and plant growth.
- `get_policy()` returns the learned policy object.
- `load(model_path, env)` restores a saved agent for dashboard predictions.

The RL path is optional: run `python main.py --train-rl`.

### [`optimization/__init__.py`](../optimization/__init__.py)

Re-exports `GreenhouseEnv` and `RLAgent`, so other code can import them from
the package as a convenient public API.

## 8. Small utility modules

### [`utils/helpers.py`](../utils/helpers.py)

- `ensure_directories_exist(*paths)` creates folders if they do not exist.
- `format_metrics_dict(metrics)` formats a metrics dictionary for readable logs.

### [`utils/logger.py`](../utils/logger.py)

`get_logger(name, level)` creates or reuses a timestamped console logger. The
`if not logger.handlers` check prevents duplicate log lines when modules are
reloaded.

## 9. Tests: examples of correct behavior

Tests are executable documentation. Each `test_...` function sets up a small
case, calls real project code, and uses `assert` to check the expected result.

- [`tests/test_digital_twin.py`](../tests/test_digital_twin.py): state
  serialization and SQLite persistence.
- [`tests/test_simulator.py`](../tests/test_simulator.py): dataset size,
  reproducibility, CSV numeric conversion, and local Mendeley loading.
- [`tests/test_preprocess.py`](../tests/test_preprocess.py): scaling and the
  expected sliding-window shapes.
- [`tests/test_models.py`](../tests/test_models.py): model fit and prediction.
- [`tests/test_evaluation.py`](../tests/test_evaluation.py): metric values and
  comparison-table columns.

Run them with:

```powershell
pytest tests/
```

## 10. Report and presentation scripts

These files are not part of the normal simulation pipeline. They are scripts
that create research artifacts when run directly.

### [`create_flowchart.py`](../create_flowchart.py)

`box()` draws a labeled box, `arrow()` draws a connector, and the top-level
code assembles and saves the current data/evaluation flowchart as
`results/figures/greenhouse_project_flowchart.png` and
`results/figures/system_flowchart.png`.

### [`create_gantt_charts.py`](../create_gantt_charts.py)

`make_chart(title, filename, tasks)` draws one Gantt chart. The top-level code
defines coding/documentation tasks and creates two PNG files.

### [`create_presentation.py`](../create_presentation.py)

Builds a PowerPoint from scratch. `solid_fill()` colors a shape, `add_rect()`
adds a rectangle, `add_text()` adds text, `add_bullet_slide()` adds bullets,
and `header_bar()`, `footer_bar()`, and `content_bg()` provide repeated slide
layout pieces. The remaining top-level code creates the slides and saves the
presentation.

### [`create_viva_presentation.py`](../create_viva_presentation.py)

Fills an existing PowerPoint template. `set_tf()` replaces a text frame,
`find_ph()` finds a placeholder, `fill_main()` fills a slide, and
`add_main_slide()` adds a new slide. The top-level code fills the template and
saves the viva presentation.

## 11. Temporary inspection scripts

These are one-off debugging scripts, not library modules. Read them only when
checking the Mendeley import process:

- [`tmp_check_mendeley.py`](../tmp_check_mendeley.py): checks Mendeley loading.
- [`tmp_inspect_mendeley.py`](../tmp_inspect_mendeley.py): prints structure or
  columns from the loaded data.
- [`tmp_verify_mendeley.py`](../tmp_verify_mendeley.py): verifies the processed
  output.

They run top-level inspection code and do not define reusable project classes.

## Best reading order

1. `main.py`
2. `digital_twin/state.py`
3. `digital_twin/environment.py`
4. `plant/plant.py`
5. `digital_twin/sensor_simulator.py`
6. `models/preprocess.py`
7. `models/linear_regression_model.py`
8. `models/lstm_model.py`
9. `evaluation/evaluator.py`
10. `dashboard/app.py`
11. `optimization/env.py` and `optimization/agent.py`

When stuck, find the function that owns the behavior you want to change, then
read the nearest matching test before editing it.