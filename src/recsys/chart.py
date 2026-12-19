"""Segment heatmap from aggregate Recall@100, on a common 0–60% scale."""

from pathlib import Path


def heatmap(segments):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="380" viewBox="0 0 950 380">',
        '<rect width="950" height="380" fill="#f7fafc"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#102b40">',
    ]

    def label(x, y, text, size=15, anchor="middle", color="#102b40", bold=400):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{bold}">{text}</text>'
        )

    label(
        26,
        38,
        "Какая доля целей попадает в первые 100 рекомендаций?",
        23,
        "start",
        bold=700,
    )
    label(
        26,
        65,
        "RetailRocket   /   78 810 запросов с продолжением   /   6 недель разработки",
        14,
        "start",
    )
    label(26, 107, "История", 14, "start")
    names = ["B1", "B2", "KNN", "ALS", "TT", "H12", "H"]
    for j, title in enumerate(
        ["Категория", "Переходы", "BM25", "ALS¹", "Two-Tower", "B1 + B2", "Гибрид"]
    ):
        label(199 + j * 112, 107, title, 14, bold=700)
    for i, (name, values) in enumerate(segments.items()):
        y = 120 + 51 * i
        label(26, y + 29, name, 17, "start", bold=700)
        for j, m in enumerate(names):
            value = values[m]["recall"]
            f = min(1, value / 0.60)
            color = "#" + "".join(
                f"{round(a + (b - a) * f):02x}"
                for a, b in zip((244, 249, 250), (0, 91, 97), strict=True)
            )
            x = 146 + j * 112
            out.append(
                f'<rect x="{x}" y="{y}" width="106" height="46" rx="5" fill="{color}"/>'
            )
            label(
                x + 53,
                y + 29,
                f"{value:.1%}",
                16,
                color="white" if f > 0.53 else "#102b40",
                bold=700,
            )
    label(
        26,
        353,
        "¹ Без обученного профиля ALS использует переходы B2. История — число предыдущих просмотров.",
        14,
        "start",
    )
    Path("reports/retrieval.svg").write_text("\n".join(out + ["</g></svg>"]) + "\n")
