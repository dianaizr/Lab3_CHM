import numpy as np
import pandas as pd

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def generate_samples(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def get_iris():
    from sklearn.datasets import load_iris

    dataset = load_iris(as_frame=True)
    iris = dataset.data.copy()
    iris.columns = FEATURES
    iris["species"] = dataset.target_names[dataset.target]
    return iris
