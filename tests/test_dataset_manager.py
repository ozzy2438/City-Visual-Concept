"""Tests for DatasetManager."""

import tempfile
from pathlib import Path

from src.data.dataset_manager import DatasetManager


class TestDatasetManager:
    def test_setup_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            dm = DatasetManager(base_path=tmp)
            dm.setup_directories()
            assert dm.mvtec_path.exists()
            assert dm.sdnet_path.exists()

    def test_verify_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            dm = DatasetManager(base_path=tmp)
            dm.setup_directories()
            report = dm.verify_datasets()
            # Directories exist but are empty
            assert report["mvtec"]["exists"]
            assert report["mvtec"]["categories"] == []

    def test_categories_constant(self):
        assert len(DatasetManager.MVTEC_CATEGORIES) == 15
        assert "bottle" in DatasetManager.MVTEC_CATEGORIES
