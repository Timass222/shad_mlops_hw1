import logging
import pandas as pd

logger = logging.getLogger(__name__)

DROP_COLS = ['name_1', 'name_2', 'street', 'post_code']


def load_input_file(file_path):
    logger.info('Loading input file: %s', file_path)
    df = pd.read_csv(file_path).drop(columns=DROP_COLS)
    logger.info('Input file loaded. Shape: %s', df.shape)
    return df
