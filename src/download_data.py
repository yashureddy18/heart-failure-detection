"""Utility script to download the Kaggle dataset defined in config.yaml."""

from __future__ import annotations

import zipfile
from pathlib import Path

import yaml
from kaggle.api.kaggle_api_extended import KaggleApi


def load_config(config_path: str | Path = "config/config.yaml") -> dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_raw_dir(raw_path: Path) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)


def download_dataset(dataset: str, file_name: str, destination: Path) -> Path:
    api = KaggleApi()
    api.authenticate()

    destination.mkdir(parents=True, exist_ok=True)
    zip_path = destination / f"{Path(file_name).name}.zip"

    api.dataset_download_file(dataset, file_name=file_name, path=destination, force=True)

    if not zip_path.exists():
        # Kaggle might save the archive without appending .zip when the file_name already ends with .csv
        alternative_zip = destination / f"{Path(file_name).name}"
        if alternative_zip.exists():
            zip_path = alternative_zip
        else:
            raise FileNotFoundError(
                f"Expected downloaded archive at {zip_path} or {alternative_zip}, but neither exists."
            )

    extract_path = destination
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extract_path)

    extracted_file = extract_path / file_name
    if not extracted_file.exists():
        raise FileNotFoundError(
            f"File {file_name} not found after extraction. Please verify dataset contents."
        )

    zip_path.unlink(missing_ok=True)
    return extracted_file


def main() -> None:
    config = load_config()
    kaggle_cfg = config.get("kaggle", {})
    paths_cfg = config["paths"]

    raw_path = Path(paths_cfg["raw_data"]).resolve()
    ensure_raw_dir(raw_path)

    dataset = kaggle_cfg.get("dataset")
    file_name = kaggle_cfg.get("file_name")
    if not dataset or not file_name:
        raise ValueError("Kaggle dataset and file_name must be specified in config.kaggle")

    destination = raw_path.parent
    downloaded_path = download_dataset(dataset, file_name, destination)
    if downloaded_path != raw_path:
        downloaded_path.replace(raw_path)

    print(f"Dataset downloaded to {raw_path}")


if __name__ == "__main__":
    main()
