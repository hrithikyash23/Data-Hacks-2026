from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DEMO_ASSETS_DIR = ROOT_DIR / "demo-assets"

CALCOFI_DIR = DATA_DIR / "CalCOFI_Database_194903-202105_csv_16October2023"
HAB_CSV_PATH = CALCOFI_DIR / "HABs-ScrippsPier_c7d4_7888_9627.csv"
TEMP_CSV_PATH = DATA_DIR / "LaJolla_TEMP_1916-202512.csv"
SALT_CSV_PATH = DATA_DIR / "LaJolla_SALT_1916-202512.csv"
