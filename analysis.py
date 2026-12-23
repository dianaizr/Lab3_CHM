import numpy as np
import pandas as pd

from data import FEATURES


def summary(frame):
    table = frame.describe().T
    table = table.rename(columns={"25%": "Q1", "50%": "median", "75%": "Q3"})
    table["count"] = table["count"].astype(int)
    table["R"] = table["max"] - table["min"]
    table["IQR"] = table["Q3"] - table["Q1"]
    return table


def analyze(samples, iris, folder):
    print(iris.head().to_string(index=False))
    print("Размер таблицы", iris.shape)
    print(iris.dtypes)
    print("Пропуски", iris.isna().sum(), sep="\n")
    print(iris["species"].value_counts())

    synthetic = summary(samples)
    measurements = summary(iris[FEATURES])
    groups = iris.groupby("species")["petal_length"]
    by_species = summary(iris.pivot(columns="species", values="petal_length"))
    by_species["count_le_4"] = groups.apply(lambda x: (x <= 4).sum())
    by_species["share_le_4"] = by_species["count_le_4"] / by_species["count"]
    for name, table in [("samples_stats", synthetic), ("iris_stats", measurements),
                        ("petal_stats", by_species)]:
        print(table.round(4).to_string())
        table.to_csv(folder / (name + ".csv"))

    ordered = np.sort(samples["A"])
    print("Начало и конец ряда A", ordered[:5], ordered[-5:])
    print("Максимальное стандартное отклонение", synthetic["std"].idxmax())
    print("Максимальный IQR", measurements["IQR"].idxmax())

    corr = iris[FEATURES].corr(method="pearson")
    corr.to_csv(folder / "correlation.csv")
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pair = corr.where(upper).abs().stack().idxmax()
    print("Самая сильная связь", pair, corr.loc[pair])
    return corr


def bootstrap(values, rng):
    n = len(values)
    draws = rng.choice(values, size=(1000, n), replace=True)
    result = pd.DataFrame({"mean": draws.mean(axis=1),
                           "median": np.median(draws, axis=1)})
    print("Исходные среднее и медиана", np.mean(values), np.median(values))
    print("Стандартные отклонения", result.std())
    return result
