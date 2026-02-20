import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler

def get_logger(name: str = 'flwr-fraud', log_dir: str = 'logs', level: int = logging.INFO) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        fh = RotatingFileHandler(f"{log_dir}/training.log", maxBytes=5_000_000, backupCount=3)
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(name)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
        logger.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setLevel(level)
        sh.setFormatter(logging.Formatter('%(levelname)s | %(message)s'))
        logger.addHandler(sh)
    return logger
