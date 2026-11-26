"""Causilo 1.5 with STRABLE's numeric inputs and pinned local checkpoints."""

from pathlib import Path

from causilo import CausiloClassifier, CausiloRegressor

from strable_leaderboard.model import StrableModel


class Model(StrableModel):
    end_to_end = False

    def fit(self, X, y):
        regression = self.task == "regression"
        estimator = CausiloRegressor if regression else CausiloClassifier
        checkpoint = "regressor" if regression else "classifier"
        self.model_ = estimator(
            model_version="1.5",
            checkpoint_path=Path(self.weights_dir) / checkpoint,
            random_state=self.seed,
            device=self.device,
        )
        self.model_.fit(X, y)
        if not regression:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
