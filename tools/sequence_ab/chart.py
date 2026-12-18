"""Regenerate the two GitHub figures from published aggregate results (stdlib only)."""
from pathlib import Path
import json

DOCS = Path(__file__).resolve().parents[2] / "docs"
RESULT = json.loads((DOCS / "experiments/sequence-ab/public-exact.json").read_text())
ARMS = RESULT["arms"]
GREEN, RUST, MUTED = "#153f38", "#ae472b", "#4b655d"


def text(x, y, label, size=18, color=GREEN, weight=500, anchor="start"):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')


def figure(mobile):
    w, h = (416, 498) if mobile else (1000, 310)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
           '<title id="title">前十命中与推荐覆盖 · Qilin 离线回放</title>',
           '<desc id="desc">左图或上图对比两组命中率。右图或下图对比新版排序加去重前后的覆盖。</desc>',
           '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}</style>',
           f'<rect width="{w}" height="{h}" rx="16" fill="#f8f4e9"/>']
    svg.append(text(22 if mobile else 36, 34 if mobile else 40,
                    f'QILIN   /   离线回放    ·    {RESULT["requests"]:,} 次请求    ·    固定前百',
                    14 if mobile else 17, MUTED, 600))
    for i, (metric, caption, names, reference) in enumerate([
        ("hit10", "前十命中率", ("A  原排序", "B  新排序 + 轻度去重"), "old"),
        ("distinct", "前十覆盖的笔记数", ("仅新排序", "新排序 + 轻度去重"), "new"),
    ]):
        x, y = (22, 78 + i*218) if mobile else (36 + i*495, 96)
        width = 372 if mobile else 432
        delta = ARMS["mild"][metric] / ARMS[reference][metric] - 1
        svg.append(text(x, y, caption, 21 if mobile else 24, GREEN, 700))
        svg.append(text(x + width, y, f"+{delta:.1%}", 27 if mobile else 32, RUST, 700, "end"))
        for j, k in enumerate((reference, "mild")):
            top = y + (46 if mobile else 54) + j*73
            value = ARMS[k][metric]
            label = f"{value:.3%}" if not i else f"{value:,}"
            svg.append(text(x, top, names[j], 16 if mobile else 18, MUTED if not j else GREEN, 600))
            svg.append(text(x+width, top, label, 20 if mobile else 22, GREEN, 700, "end"))
            for length, color in [(width, "#e7e6d7"), (round(width*value/ARMS["mild"][metric]), GREEN if j else "#93aea2")]:
                svg.append(f'<rect x="{x}" y="{top+13}" width="{length}" height="13" rx="6.5" fill="{color}"/>')
    line = "M22 251 H394" if mobile else "M500 68 V264"
    svg.extend([f'<path d="{line}" stroke="#ced5c8"/>', "</svg>"])
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    for is_mobile in (False, True):
        suffix = "-mobile" if is_mobile else ""
        (DOCS / f"images/sequence-ab{suffix}.svg").write_text(figure(is_mobile))
