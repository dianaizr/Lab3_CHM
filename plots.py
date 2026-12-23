import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#1764a1", "#c55214", "#008474"]
LABELS = ["Длина чашелистика", "Ширина чашелистика",
          "Длина лепестка", "Ширина лепестка"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 11})


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def histograms(samples, folder):
    low = min(x.min() for x in samples.values())
    high = max(x.max() for x in samples.values())
    edges = np.linspace(low, high, 21)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    fig.suptitle("Распределение значений A, B и C при общих границах интервалов")
    for ax, (name, x), color in zip(axes, samples.items(), COLORS):
        ax.hist(x, bins=edges, color=color, ec="white", alpha=0.78)
        ax.axvline(x.mean(), color="#232438", lw=2, label="Среднее")
        ax.axvline(np.median(x), color="#b21651", ls="--", lw=2, label="Медиана")
        ax.set(title=name, xlabel="Значение", xlim=(low, high))
    axes[0].set_ylabel("Число наблюдений")
    axes[1].legend(fontsize=9)
    save(fig, folder / "hist.png")

    x = samples["C"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    fig.suptitle("Выборка C при разном числе интервалов")
    for ax, bins in zip(axes, [5, 15, 40]):
        ax.hist(x, bins=bins, range=(low, high), color=COLORS[2], ec="white")
        ax.set(title=f"{bins} интервалов", xlabel="Значение", xlim=(low, high))
    axes[0].set_ylabel("Число наблюдений")
    save(fig, folder / "bins.png")


def iris_plots(groups, widths, corr, folder):
    names = list(groups)
    counts = [len(x) for x in groups.values()]
    fig, ax = plt.subplots(figsize=(7, 3.1))
    bars = ax.bar(names, counts, color=COLORS, width=0.58)
    ax.bar_label(bars, labels=[f"{n} ({n/sum(counts):.1%})" for n in counts], padding=3)
    ax.set(title="Количество растений каждого вида", xlabel="Вид ириса",
           ylabel="Число растений", ylim=(0, max(counts)*1.22))
    save(fig, folder / "counts.png")

    fig, ax = plt.subplots(figsize=(7, 3.25))
    boxes = ax.boxplot(list(groups.values()), tick_labels=names, whis=1.5,
                       patch_artist=True, medianprops={"color": "black", "lw": 2})
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.55)
    ax.set(title="Длина лепестка у трёх видов ирисов", xlabel="Вид ириса",
           ylabel="Длина лепестка, см")
    save(fig, folder / "boxes.png")

    fig, ax = plt.subplots(figsize=(8, 3.7))
    for name, color in zip(names, COLORS):
        ax.scatter(groups[name], widths[name], label=name, color=color, alpha=0.75)
    ax.legend()
    ax.set(title="Связь длины и ширины лепестка", xlabel="Длина лепестка, см",
           ylabel="Ширина лепестка, см")
    save(fig, folder / "scatter.png")

    fig, ax = plt.subplots(figsize=(8, 3.7))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(4), [s.replace(" ", "\n") for s in LABELS])
    ax.set_yticks(range(4), LABELS)
    for (i, j), r in np.ndenumerate(corr):
        ax.text(j, i, f"{r:.2f}", ha="center", va="center",
                color="white" if abs(r) > 0.6 else "black")
    ax.set_title("Корреляции Пирсона между измерениями Iris")
    fig.colorbar(image, ax=ax, label="Коэффициент корреляции")
    save(fig, folder / "corr.png")


def ecdf(groups, path, iris=False):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = min(x.min() for x in groups.values()) - 0.3
    right = max(x.max() for x in groups.values()) + 0.3
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    if iris:
        ax.axvline(4, color="grey", ls=":", label="4 см")
    for (name, values), color in zip(groups.items(), COLORS):
        x, counts = np.unique(values, return_counts=True)
        y = counts.cumsum() / len(values)
        median = np.median(values)
        ax.step(np.r_[left, x, right], np.r_[0, y, 1], where="post",
                color=color, label=f"{name} (Me = {median:.3f})")
        ax.vlines(median, 0, 0.5, color=color, ls=":")
        ax.scatter(median, 0.5, color=color, zorder=4, s=28)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=10)
    ax.set(xlim=(left, right), ylim=(0, 1.02), yticks=np.arange(11)/10,
           ylabel="Накопленная доля", xlabel="Длина лепестка, см" if iris else "Значение",
           title="Эмпирические функции распределения " + ("длины лепестка" if iris else "A, B и C"))
    save(fig, path)


def boot_plot(values, boot, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    edges = np.linspace(boot.min()-0.025, boot.max()+0.025, 20)
    fig.suptitle("Длина лепестка versicolor в 1000 бутстреп-выборках")
    peak = max(np.histogram(x, bins=edges)[0].max() for x in boot.T)
    for ax, x, title, original, color in zip(axes, boot.T, ["Среднее", "Медиана"],
                                              [values.mean(), np.median(values)], COLORS):
        ax.hist(x, bins=edges, color=color, ec="white")
        ax.axvline(original, color="black", ls="--", label=f"Исходное значение {original:.2f} см")
        ax.set(xlabel=title + ", см", xlim=(edges[0], edges[-1]))
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.28 * peak)
    axes[0].set_ylabel("Число выборок")
    save(fig, folder / "bootstrap.png")
