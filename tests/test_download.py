"""Tests for dataset download and the dummy-data fallback marker."""

from unittest.mock import patch

from src.data.download import download_dataset, is_dummy_data, generate_dummy_data


def test_is_dummy_data_false_when_no_marker(tmp_path):
    assert is_dummy_data(tmp_path) is False


def test_download_dataset_marks_dummy_fallback(tmp_path):
    with patch(
        "src.data.download._attempt_kaggle_download",
        side_effect=RuntimeError("no kaggle credentials"),
    ):
        download_dataset(destination=tmp_path)

    assert is_dummy_data(tmp_path) is True
    assert (tmp_path / "train.csv").exists()


def test_download_dataset_clears_marker_on_real_success(tmp_path):
    # Simulate a prior dummy run, then a successful real download.
    generate_dummy_data(tmp_path)
    (tmp_path / ".dummy_data").touch()
    assert is_dummy_data(tmp_path) is True

    kaggle_dir = tmp_path / "_kaggle_cache"
    kaggle_dir.mkdir()
    for name in [
        "train.csv",
        "stores.csv",
        "items.csv",
        "oil.csv",
        "holidays_events.csv",
    ]:
        (kaggle_dir / name).write_text("real,data\n1,2\n")

    with patch(
        "src.data.download._attempt_kaggle_download",
        return_value=str(kaggle_dir),
    ):
        download_dataset(destination=tmp_path, force=True)

    assert is_dummy_data(tmp_path) is False


def test_download_dataset_skips_when_files_present(tmp_path):
    generate_dummy_data(tmp_path)
    with patch("src.data.download._attempt_kaggle_download") as mock_download:
        download_dataset(destination=tmp_path)
    mock_download.assert_not_called()
