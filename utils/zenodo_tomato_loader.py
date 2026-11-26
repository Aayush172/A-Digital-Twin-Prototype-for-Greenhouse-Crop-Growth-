"""Load observed 2023 tomato growth and greenhouse measurements from Zenodo."""

import io
import hashlib
import re
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from utils.logger import get_logger

logger = get_logger("ZenodoTomatoLoader")

ZENODO_ARCHIVE_URL = (
    "https://zenodo.org/api/records/17217565/files/"
    "2023-2025%20Tomato%20dataset.zip/content"
)
COLUMN_MAP = {
    "Pid": "plant_id",
    "\u65e5\u671f": "timestamp",
    "\u9ad8\u5ea6": "plant_height",
    "\u682a\u9ad8": "plant_height",
    "\u7f16\u53f7": "plant_number",
    "\u76f8\u673a": "camera_location",
    "\u7a7a\u6c14\u6e29\u5ea6": "temperature",
    "\u76f8\u5bf9\u6e7f\u5ea6": "humidity",
    "\u5149\u7167": "light_intensity",
    "\u4e8c\u6c27\u5316\u78b3": "co2",
    "\u571f\u58e4\u6c34\u5206": "soil_moisture",
    "\u571f\u58e4\u6e29\u5ea6": "soil_temperature",
    "\u53f6\u9762\u79ef": "leaf_area",
    "\u53f6\u5939\u89d2": "leaf_angle",
    "\u5904\u7406": "treatment",
    "\u54c1\u79cd": "variety",
    "\u7f16\u53f7": "plant_number",
    "Path": "photo_path",
    "pic_key": "photo_key",
}
PROCESS_PLANT_CODES = {
    "process1": ("111 112 113 121 122 123 211 212 213 221 222 223").split(),
    "process2": ("214 215 216 224 225 226 311 312 313 321 322 323").split(),
    "process3": ("314 315 316 324 325 326 711 712 713 721 722 723").split(),
    "processck": ("714 715 716 724 725 726").split(),
    "process4": ("411 412 413 421 422 423 511 512 513 521 522 523").split(),
    "process5": ("514 515 516 524 525 526 611 612 613 621 622 623").split(),
    "process6": ("517 518 519 527 528 529 614 615 616 624 625 626").split(),
}
PLANT_CODE_TO_PROCESS = {
    plant_code: process
    for process, plant_codes in PROCESS_PLANT_CODES.items()
    for plant_code in plant_codes
}
SUPPORTED_SENSOR_GROUPS = {"process1", "process2", "process5", "process6"}
SENSOR_FEATURES = ("temperature", "humidity", "light_intensity", "co2")
SENSOR_WINDOW_DAYS = 7


class _HTTPRangeReader(io.RawIOBase):
    """Seekable HTTP reader for ZIP metadata and selected member bytes."""

    def __init__(self, url: str, size: int):
        self._url = url
        self._size = size
        self._position = 0
        self._session = requests.Session()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._position = offset
        elif whence == io.SEEK_CUR:
            self._position += offset
        elif whence == io.SEEK_END:
            self._position = self._size + offset
        else:
            raise ValueError(f"Invalid seek mode: {whence}")
        return self._position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._position
        size = min(size, self._size - self._position)
        if size <= 0:
            return b""

        start = self._position
        end = start + size - 1
        response = self._session.get(
            self._url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=90,
        )
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != size:
            raise OSError("Zenodo did not return the requested ZIP byte range")

        self._position += len(response.content)
        return response.content


class ZenodoTomatoDataset:
    """Loads observed growth and prior-week sensor summaries from Zenodo."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else Path("data/raw")
        self.dataset_dir = self.data_dir / "zenodo_tomato"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.members_dir = self.dataset_dir / "members"
        self.processed_csv_path = self.dataset_dir / "observed_growth_climate_windows_v1.csv"

    def _read_member(self, archive: zipfile.ZipFile, member: str) -> bytes:
        digest = hashlib.sha256(member.encode("utf-8")).hexdigest()
        cached_path = self.members_dir / f"{digest}{Path(member).suffix.lower()}"
        if cached_path.exists():
            return cached_path.read_bytes()

        self.members_dir.mkdir(parents=True, exist_ok=True)
        data = archive.read(member)
        cached_path.write_bytes(data)
        return data

    @staticmethod
    def _parse_csv(raw_bytes: bytes) -> Optional[pd.DataFrame]:
        for encoding in ("utf-8-sig", "gb18030", "gbk", "utf-8"):
            try:
                return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, low_memory=False)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return None

    @staticmethod
    def _year_from_member(member: str) -> Optional[int]:
        match = re.search(r"/(2023|2024|2025)/", member)
        return int(match.group(1)) if match else None

    @staticmethod
    def sensor_group_for_plant(plant_id: str, year: int) -> Optional[str]:
        """Resolve plant IDs only through crop codes documented in the archive README."""
        plant_id = str(plant_id).strip().upper()
        crop_code = None

        if year == 2023 and plant_id.isdigit():
            crop_code = plant_id
        elif year in (2024, 2025):
            match = re.fullmatch(r"[LR](\d{3})", plant_id)
            if match:
                crop_code = match.group(1)
            elif year == 2025:
                renamed_codes = {
                    "CK11": "711", "CK12": "712", "CK13": "713",
                    "CK21": "721", "CK22": "722", "CK23": "723",
                    "CK14": "714", "CK15": "715", "CK16": "716",
                    "CK24": "724", "CK25": "725", "CK26": "726",
                }
                crop_code = renamed_codes.get(plant_id)

        return PLANT_CODE_TO_PROCESS.get(crop_code)

    @staticmethod
    def _feature_for_sensor_column(column: str) -> Optional[str]:
        normalized = str(column).lower()
        if "soil moisture" in normalized:
            return "soil_moisture"
        if "soil temperature" in normalized:
            return "soil_temperature"
        if "air temperature" in normalized:
            return "temperature"
        if "relative humidity" in normalized:
            return "humidity"
        if "light intensity" in normalized:
            return "light_intensity"
        if "co2" in normalized:
            return "co2"
        return None

    @classmethod
    def _parse_sensor_workbook(cls, raw_bytes: bytes, year: int) -> list[pd.DataFrame]:
        frames = []
        workbook = pd.ExcelFile(io.BytesIO(raw_bytes))
        group_pattern = re.compile(r"\((process\d+|processck)\)", re.IGNORECASE)

        for sheet_name in workbook.sheet_names:
            sheet_date = pd.to_datetime(sheet_name, errors="coerce")
            if pd.isna(sheet_date):
                continue

            frame = pd.read_excel(workbook, sheet_name=sheet_name)
            time_column = next((column for column in frame.columns if str(column).strip().lower() == "time"), None)
            if time_column is None:
                continue

            timestamps = pd.to_datetime(frame[time_column], errors="coerce")
            column_groups: dict[tuple[str, str], list[str]] = {}
            for column in frame.columns:
                group_match = group_pattern.search(str(column))
                feature = cls._feature_for_sensor_column(str(column))
                if group_match is None or feature is None:
                    continue

                sensor_group = group_match.group(1).lower()
                column_groups.setdefault((sensor_group, feature), []).append(column)

            groups = sorted({group for group, _ in column_groups})
            for sensor_group in groups:
                group_frame = pd.DataFrame({"timestamp": timestamps})
                for feature in SENSOR_FEATURES + ("soil_moisture", "soil_temperature"):
                    columns = column_groups.get((sensor_group, feature), [])
                    if not columns:
                        continue
                    values = frame[columns].apply(pd.to_numeric, errors="coerce")
                    group_frame[feature] = values.mean(axis=1)

                required = ["timestamp", *SENSOR_FEATURES]
                if not set(required).issubset(group_frame.columns):
                    continue
                group_frame = group_frame.dropna(subset=required).copy()
                group_frame["year"] = year
                group_frame["sensor_group"] = sensor_group
                frames.append(group_frame)

        return frames

    @staticmethod
    def _aggregate_sensor_window(
        sensor_data: pd.DataFrame, target_timestamp: pd.Timestamp
    ) -> Optional[dict[str, float | int]]:
        """Summarize sensor readings in [target - 7 days, target), never after target."""
        target_timestamp = pd.Timestamp(target_timestamp)
        window_start = target_timestamp - pd.Timedelta(days=SENSOR_WINDOW_DAYS)
        timestamps = sensor_data["timestamp"].to_numpy(dtype="datetime64[ns]")
        left = np.searchsorted(timestamps, np.datetime64(window_start), side="left")
        right = np.searchsorted(timestamps, np.datetime64(target_timestamp), side="left")
        window = sensor_data.iloc[left:right]
        if window.empty:
            return None

        means = window[list(SENSOR_FEATURES)].mean()
        if means.isna().any():
            return None

        result: dict[str, float | int] = {
            feature: float(means[feature]) for feature in SENSOR_FEATURES
        }
        result["sensor_observation_count"] = int(len(window))
        result["sensor_window_start"] = window_start
        return result

    def _load_raw_growth(self, archive: zipfile.ZipFile, members: list[str]) -> pd.DataFrame:
        frames = []
        for member in members:
            year = self._year_from_member(member)
            if year is None:
                continue

            raw = self._parse_csv(self._read_member(archive, member))
            if raw is None:
                logger.warning(f"Skipping unreadable growth table: {member}")
                continue

            frame = raw.rename(columns=COLUMN_MAP)
            if "plant_id" not in frame.columns and "plant_number" in frame.columns:
                frame = frame.rename(columns={"plant_number": "plant_id"})
            if "timestamp" not in frame.columns:
                date_match = re.search(r"(20\d{6})\.csv$", member)
                if date_match is None:
                    logger.warning(f"Growth table has no parseable date: {member}")
                    continue
                frame["timestamp"] = pd.to_datetime(date_match.group(1), format="%Y%m%d")

            required = ("plant_id", "timestamp", "plant_height")
            if any(column not in frame.columns for column in required):
                logger.warning(f"Growth table lacks required measured fields: {member}")
                continue

            frame["plant_id"] = frame["plant_id"].astype(str).str.strip()
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
            frame["plant_height"] = pd.to_numeric(frame["plant_height"], errors="coerce")
            frame = frame.dropna(subset=list(required)).copy()
            frame["year"] = year
            frame["source_plant_id"] = frame["plant_id"]
            frame["plant_code"] = frame["source_plant_id"].map(
                lambda plant_id: self._crop_code_for_plant(plant_id, year)
            )
            frame["sensor_group"] = frame["source_plant_id"].map(
                lambda plant_id: self.sensor_group_for_plant(plant_id, year)
            )
            frames.append(frame)

        if not frames:
            return pd.DataFrame()

        growth = pd.concat(frames, ignore_index=True, sort=False)
        duplicate_count = int(growth.duplicated(["year", "source_plant_id", "timestamp"]).sum())
        if duplicate_count:
            logger.info(f"Removing {duplicate_count} duplicate plant/date growth rows")
        return growth.drop_duplicates(
            ["year", "source_plant_id", "timestamp"], keep="first"
        ).reset_index(drop=True)

    @staticmethod
    def _crop_code_for_plant(plant_id: str, year: int) -> Optional[str]:
        plant_id = str(plant_id).strip().upper()
        if year == 2023 and plant_id.isdigit():
            return plant_id
        if year in (2024, 2025):
            match = re.fullmatch(r"[LR](\d{3})", plant_id)
            if match:
                return match.group(1)
            if year == 2025:
                renamed_codes = {
                    "CK11": "711", "CK12": "712", "CK13": "713",
                    "CK21": "721", "CK22": "722", "CK23": "723",
                    "CK14": "714", "CK15": "715", "CK16": "716",
                    "CK24": "724", "CK25": "725", "CK26": "726",
                }
                return renamed_codes.get(plant_id)
        return None

    def _build_observed_dataset(self, archive: zipfile.ZipFile) -> Optional[pd.DataFrame]:
        names = archive.namelist()
        growth_members = sorted(
            name for name in names
            if "/raw_data/grow_index/" in name or "/raw_data/growth_index/" in name
            if name.lower().endswith(".csv")
        )
        sensor_members = sorted(
            name for name in names
            if "/processed_data/sensor_data/sensor_data.xlsx" in name
        )
        growth = self._load_raw_growth(archive, growth_members)
        if growth.empty or not sensor_members:
            logger.error("Zenodo archive is missing raw growth tables or sensor workbooks")
            return None

        sensor_frames = []
        for member in sensor_members:
            year = self._year_from_member(member)
            if year is None:
                continue
            workbook_frames = self._parse_sensor_workbook(
                self._read_member(archive, member), year
            )
            sensor_frames.extend(workbook_frames)

        if not sensor_frames:
            logger.error("No dated sensor readings were found in the Zenodo workbooks")
            return None

        sensor_data = pd.concat(sensor_frames, ignore_index=True, sort=False)
        sensor_data = sensor_data.groupby(
            ["year", "sensor_group", "timestamp"], as_index=False
        )[list(SENSOR_FEATURES)].mean()
        sensor_data = sensor_data.sort_values("timestamp").reset_index(drop=True)
        sensor_groups = {
            key: frame.sort_values("timestamp").reset_index(drop=True)
            for key, frame in sensor_data.groupby(["year", "sensor_group"])
        }

        joined_rows = []
        no_sensor_group = 0
        no_window = 0
        for row in growth.itertuples(index=False):
            year = int(row.year)
            sensor_group = row.sensor_group
            if not isinstance(sensor_group, str) or sensor_group not in SUPPORTED_SENSOR_GROUPS:
                no_sensor_group += 1
                continue

            group_data = sensor_groups.get((year, sensor_group))
            if group_data is None:
                no_sensor_group += 1
                continue

            aggregate = self._aggregate_sensor_window(group_data, row.timestamp)
            if aggregate is None:
                no_window += 1
                continue

            record = {
                "year": year,
                "plant_id": f"{year}:{row.source_plant_id}",
                "source_plant_id": row.source_plant_id,
                "plant_code": row.plant_code,
                "sensor_group": sensor_group,
                "timestamp": row.timestamp,
                "step": 0,
                "plant_height": float(row.plant_height),
                "sensor_window_days": SENSOR_WINDOW_DAYS,
                "sensor_observation_count": aggregate.pop("sensor_observation_count"),
                "sensor_window_start": aggregate.pop("sensor_window_start"),
            }
            record.update(aggregate)
            for optional_column in (
                "treatment", "variety", "plant_number", "camera_location",
                "leaf_area", "leaf_angle", "NDVI", "RVI", "LNC", "LNA", "LAI", "LDW",
            ):
                if hasattr(row, optional_column):
                    record[optional_column] = getattr(row, optional_column)
            joined_rows.append(record)

        if not joined_rows:
            logger.error("No growth rows could be joined to documented sensor groups")
            return None

        result = pd.DataFrame(joined_rows).sort_values(
            ["year", "plant_id", "timestamp"]
        ).reset_index(drop=True)
        result["step"] = result.groupby("plant_id").cumcount()
        logger.info(
            f"Built {len(result)} measured growth rows with prior-week sensor means; "
            f"excluded {no_sensor_group} rows without a documented available sensor group "
            f"and {no_window} rows without a complete sensor window"
        )
        return result

    def load_dataset(self, sample: Optional[int] = None) -> Optional[pd.DataFrame]:
        """Return measured growth joined to the preceding seven days of sensor readings."""
        if self.processed_csv_path.exists():
            try:
                df = pd.read_csv(self.processed_csv_path, parse_dates=["timestamp"])
            except Exception as exc:
                logger.warning(f"Could not read cached processed data, rebuilding it: {exc}")
                df = None
        else:
            df = None

        if df is None:
            try:
                head = requests.head(ZENODO_ARCHIVE_URL, allow_redirects=True, timeout=30)
                head.raise_for_status()
                size = int(head.headers["Content-Length"])
                with zipfile.ZipFile(_HTTPRangeReader(ZENODO_ARCHIVE_URL, size)) as archive:
                    df = self._build_observed_dataset(archive)
                if df is None:
                    return None
                self.dataset_dir.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.processed_csv_path, index=False)
            except Exception as exc:
                logger.error(f"Failed to build Zenodo growth/sensor dataset: {exc}")
                return None

        required = [*SENSOR_FEATURES, "plant_height", "timestamp", "plant_id"]
        if any(column not in df.columns for column in required):
            logger.error("Cached Zenodo dataset does not have the expected joined schema")
            return None
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["plant_id"] = df["plant_id"].astype(str)

        if sample is not None and sample > 0 and len(df) > sample:
            df = df.sample(n=sample, random_state=42).sort_values(
                ["year", "plant_id", "timestamp"]
            ).reset_index(drop=True)
            df["step"] = df.groupby("plant_id").cumcount()

        logger.info(
            f"Loaded {len(df)} observed joined records across {df['plant_id'].nunique()} plant-season IDs"
        )
        return df