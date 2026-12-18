"""Physical molar masses (g/mol) for weighing and mass-ratio inputs, not legacy model encodings.

atomic_masses.csv is the repository's periodictable 2.1.0 snapshot from
JMaterSci_2025_60/code/data/. Elements without a standard atomic weight use
the representative mass number from that table; not for isotope-specific work.
"""
import csv
from pathlib import Path

with Path(__file__).with_name("atomic_masses.csv").open(encoding="utf-8", newline="") as _table:
    MOLAR_MASS = {row["symbol"]: float(row["atomic_mass"]) for row in csv.DictReader(_table)}
