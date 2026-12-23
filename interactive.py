from plots import COLORS, LABELS


def save(traces, layout, path):
    import plotly.graph_objects as go

    fig = go.Figure(data=traces, layout=layout)
    fig.write_html(path, include_plotlyjs=True, full_html=True)


def interactive(groups, widths, corr, folder):
    names = list(groups)
    counts = [len(x) for x in groups.values()]
    bars = dict(type="bar", x=names, y=counts, marker=dict(color=COLORS),
                text=[f"{n} ({n/sum(counts):.1%})" for n in counts], textposition="outside")
    layout = dict(title=dict(text="Количество растений каждого вида"),
                  xaxis=dict(title=dict(text="Вид ириса")),
                  yaxis=dict(title=dict(text="Число растений"), range=[0, max(counts)*1.2]))
    save([bars], layout, folder / "counts.html")

    traces = []
    for name, color in zip(names, COLORS):
        traces.append(dict(type="scatter", mode="markers", name=name,
                           x=groups[name].tolist(), y=widths[name].tolist(),
                           marker=dict(color=color, size=9, opacity=0.75)))
    layout = dict(title=dict(text="Связь длины и ширины лепестка"),
                  xaxis=dict(title=dict(text="Длина лепестка, см")),
                  yaxis=dict(title=dict(text="Ширина лепестка, см")))
    save(traces, layout, folder / "scatter.html")

    heatmap = dict(type="heatmap", x=LABELS, y=LABELS, z=corr.tolist(),
                   colorscale="RdBu", zmin=-1, zmax=1, texttemplate="%{z:.2f}",
                   hovertemplate="%{y} и %{x}<br>r = %{z:.4f}<extra></extra>")
    layout = dict(title=dict(text="Корреляции Пирсона между измерениями Iris"),
                  xaxis=dict(automargin=True), yaxis=dict(autorange="reversed", automargin=True))
    save([heatmap], layout, folder / "corr.html")
