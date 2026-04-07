import logging
from typing import Dict

import pandas as pd


def train_models(models: Dict[str, object], X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, object]:
    trained = {}
    for name, model in models.items():
        logging.info("Training model: %s", name)
        model.fit(X_train, y_train)
        trained[name] = model
    return trained
