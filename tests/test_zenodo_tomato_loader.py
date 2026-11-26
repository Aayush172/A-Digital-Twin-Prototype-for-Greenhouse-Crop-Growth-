import io

import pandas as pd

from utils.zenodo_tomato_loader import ZenodoTomatoDataset


def test_sensor_group_mapping_uses_documented_crop_codes():
    assert ZenodoTomatoDataset.sensor_group_for_plant("111", 2023) == "process1"
    assert ZenodoTomatoDataset.sensor_group_for_plant("L111", 2024) == "process1"
    assert ZenodoTomatoDataset.sensor_group_for_plant("R114", 2024) is None
    assert ZenodoTomatoDataset.sensor_group_for_plant("CK11", 2024) is None
    assert ZenodoTomatoDataset.sensor_group_for_plant("CK11", 2025) == "process3"


def test_sensor_window_excludes_target_date_and_uses_seven_days():
    target = pd.Timestamp("2025-01-08")
    sensors = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-01-01", "2025-01-04", "2025-01-08"]
            ),
            "temperature": [10.0, 20.0, 1000.0],
            "humidity": [40.0, 60.0, 100.0],
            "light_intensity": [1.0, 3.0, 99.0],
            "co2": [400.0, 600.0, 9999.0],
        }
    )

    result = ZenodoTomatoDataset._aggregate_sensor_window(sensors, target)

    assert result is not None
    assert result["temperature"] == 15.0
    assert result["humidity"] == 50.0
    assert result["light_intensity"] == 2.0
    assert result["co2"] == 500.0
    assert result["sensor_observation_count"] == 2
    assert result["sensor_window_start"] == pd.Timestamp("2025-01-01")


def test_sensor_workbook_columns_are_grouped_and_duplicate_channels_averaged():
    workbook_bytes = io.BytesIO()
    frame = pd.DataFrame(
        {
            "Time": ["2025/01/01 00:00:00", "2025/01/01 00:30:00"],
            "Air Temperature(Process1)": [20.0, 22.0],
            "Relative Humidity(Process1)": [50.0, 60.0],
            "Light Intensity(Process1)": [2.0, 4.0],
            "CO2(Process1)": [400.0, 420.0],
            "CO2(Process1).1": [440.0, 460.0],
        }
    )
    with pd.ExcelWriter(workbook_bytes, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="2025-01-01", index=False)

    parsed = ZenodoTomatoDataset._parse_sensor_workbook(
        workbook_bytes.getvalue(), year=2025
    )

    assert len(parsed) == 1
    assert parsed[0]["sensor_group"].unique().tolist() == ["process1"]
    assert parsed[0]["co2"].tolist() == [420.0, 440.0]