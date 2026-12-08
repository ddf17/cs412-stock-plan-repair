"""Frozen classifier and its single-Episode interface for repair policies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .episode import Episode
from .features import FEATURES, SCHEMA_VERSION, extract_features


@dataclass
class RepairClassifier:
    pipeline: Pipeline
    columns: tuple[str, ...]
    method: str
    dataset: str
    schema_version: int

    def predict_frame(self, frame: pd.DataFrame):
        return self.pipeline.predict(frame.loc[:, list(self.columns)])

    def predict(self, ep: Episode) -> str:
        """Predict the first-success label for an already-invalid original plan."""
        return str(self.predict_frame(pd.DataFrame([extract_features(ep)]))[0])


def load_classifier(path: str | Path) -> RepairClassifier:
    """Load a trusted artifact once, outside the timed per-episode loop."""
    model = joblib.load(path)
    if (not isinstance(model, RepairClassifier) or model.schema_version != SCHEMA_VERSION
            or not model.columns or not set(model.columns).issubset(FEATURES)):
        raise ValueError("Incompatible repair classifier or feature schema")
    return model
