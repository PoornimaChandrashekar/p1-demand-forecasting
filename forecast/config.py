"""All knobs in one place. Override with environment variables.

Full M5: STORES=all N_ITEMS=0
"""
import os
from pathlib import Path

ART = Path(os.getenv("ARTIFACTS", "artifacts"))
REPORTS = Path(os.getenv("REPORTS", "reports"))
DATA_DIR = os.getenv("DATA_DIR", "")                    # blank = search /kaggle/input and ./data
STORES = os.getenv("STORES", "CA_1,TX_1,WI_1").split(",")   # "all" = every store
N_ITEMS = int(os.getenv("N_ITEMS", "500"))              # 0 = every item
TRAIN_WEEKS = int(os.getenv("TRAIN_WEEKS", "156"))      # training uses this much recent history
MAX_TRAIN_ROWS = int(os.getenv("MAX_TRAIN_ROWS", "6000000"))  # sampled above this
SEED = 42
H = 4                  # forecast horizon in weeks
EVAL_FOLDS = 4         # windows that are reported
CAL_FOLDS = 2          # earlier windows used only to calibrate intervals and reconciliation
QUANTILES = [0.1, 0.5, 0.75, 0.9]
MARGIN = 0.30          # assumed gross margin, share of price (M5 has no cost data)
HOLDING = 0.10         # assumed weekly cost per leftover unit, share of price
SERVICE_Q = 0.75       # newsvendor ratio MARGIN / (MARGIN + HOLDING)
LGB_ROUNDS = int(os.getenv("LGB_ROUNDS", "400"))
