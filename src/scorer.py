import pandas as pd
import logging
from catboost import CatBoostClassifier

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')

# Import model
model = CatBoostClassifier()
model.load_model('./models/my_catboost.cbm')

# Define optimal threshold
model_th = 0.98
logger.info('Pretrained model imported successfully...')

# Make prediction
def make_pred(dt, path_to_file):

    proba = model.predict_proba(dt)[:, 1]

    # Make submission dataframe
    submission = pd.DataFrame({
        'index': pd.read_csv(path_to_file).index,
        'prediction': (proba > model_th) * 1
    })
    logger.info('Prediction complete for file: %s', path_to_file)

    # Return submission dataframe and raw scores for the positive class
    return submission, proba


def get_top_feature_importances(n=5):
    importances = model.get_feature_importance()
    names = model.feature_names_
    top = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:n]
    return {name: float(value) for name, value in top}
