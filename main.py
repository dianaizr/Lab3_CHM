from pathlib import Path

import numpy as np

from data import generate_samples, get_iris
from plots import histograms, iris_plots, ecdf, boot_plot
from interactive import interactive
from analysis import analyze, bootstrap


def main():
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(67)
    samples = generate_samples(rng)
    iris = get_iris()
    samples.to_csv(folder / "samples.csv", index=False)
    iris.to_csv(folder / "iris.csv", index=False)
    corr = analyze(samples, iris, folder)

    values = iris.loc[iris["species"] == "versicolor", "petal_length"].to_numpy()
    boot = bootstrap(values, rng)
    boot.to_csv(folder / "bootstrap.csv", index=False)

    arrays = {name: samples[name].to_numpy() for name in samples}
    groups = {name: group["petal_length"].to_numpy() for name, group in iris.groupby("species")}
    widths = {name: group["petal_width"].to_numpy() for name, group in iris.groupby("species")}
    histograms(arrays, folder)
    iris_plots(groups, widths, corr.to_numpy(), folder)
    ecdf(arrays, folder / "ecdf.png")
    ecdf(groups, folder / "ecdf_iris.png", iris=True)
    boot_plot(values, boot.to_numpy(), folder)
    interactive(groups, widths, corr.to_numpy(), folder)


if __name__ == "__main__":
    main()
