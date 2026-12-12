from pathlib import Path

class Config:
    ROOT_DIR = Path(__file__).resolve().parent
    DATA_DIR = ROOT_DIR / "data"
    TRAIN_PATH = DATA_DIR / "test.csv"
    TEST_PATH = DATA_DIR / "unseen_data.csv"
    CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
    MODEL_PATH = CHECKPOINT_DIR / "model-lr.pkl"
    LOG_PATH = CHECKPOINT_DIR / "model-log.log"
    IMG_DIR = ROOT_DIR / "images"
