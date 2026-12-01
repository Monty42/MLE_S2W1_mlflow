from pathlib import Path

import click
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from notebooks.seminar_models import DEFAULT_DATASET, holdout_f1, load_data, make_model


@click.group()
def cli():
    """Run the seminar steps through MLflow Projects."""


@cli.command()
@click.option("--dataset", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=DEFAULT_DATASET, show_default=True)
def prepare_data(dataset):
    """Split the dataset and log the training and holdout sets."""
    x_train, x_test, y_train, y_test = load_data(dataset)
    with mlflow.start_run():
        mlflow.log_metrics({"train_rows": len(x_train), "holdout_rows": len(x_test)})
        mlflow.log_text(x_train.join(y_train).to_csv(index=False), "data/train.csv")
        mlflow.log_text(x_test.join(y_test).to_csv(index=False), "data/holdout.csv")


@cli.command()
@click.option("--dataset", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=DEFAULT_DATASET, show_default=True)
@click.option("--vectorizer", type=click.Choice(["tfidf", "count"]), default="tfidf")
@click.option("--max-ngram", type=click.IntRange(min=1), default=1)
@click.option("--regularization-c", type=click.FloatRange(min=0, min_open=True), default=1.0)
@click.option("--model-name", default="sarcasm-baseline")
def baseline(dataset, vectorizer, max_ngram, regularization_c, model_name):
    """Train, evaluate, log and register the baseline pipeline."""
    x_train, x_test, y_train, y_test = load_data(dataset)
    params = {
        "vectorizer": vectorizer,
        "max_ngram": max_ngram,
        "regularization_c": regularization_c,
    }
    with mlflow.start_run():
        model = make_model(**params)
        model.fit(x_train, y_train)
        mlflow.log_metric("holdout_f1", holdout_f1(model, x_test, y_test))
        example = x_train.head(2)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            registered_model_name=model_name,
        )


if __name__ == "__main__":
    cli()
