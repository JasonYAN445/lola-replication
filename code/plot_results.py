"""Render the README chart from the recorded aggregates with the standard library."""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def chart(rows):
    def x(gamma):
        return 80 + (gamma - 50) * 0.65

    def y(percent):
        return 255 - percent * 17.5

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 396" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">Change in simulated clicks relative to UCB</title>',
        '<desc id="desc">LOLA stays above UCB across the seven budgets. '
        "The greedy predictor falls below UCB at the three largest budgets.</desc>",
        '<rect width="940" height="396" rx="12" fill="#fafaf7"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-size="16" fill="#485664">',
    ]

    def label(px, py, value, attrs=""):
        svg.append(f'<text x="{px:g}" y="{py:g}" {attrs}>{value}</text>')

    label(
        28,
        41,
        "Change in simulated clicks relative to UCB",
        'font-size="23" font-weight="bold" fill="#162e41"',
    )
    label(910, 40, "3,259 held-out tests", 'text-anchor="end"')
    for tick in range(-4, 11, 2):
        color = "#8496a3" if tick == 0 else "#dce1e1"
        svg.append(f'<path d="M80 {y(tick):g}H698" stroke="{color}" fill="none"/>')
        label(64, y(tick) + 5, f"{tick}%", 'text-anchor="end"')
    for budget in sorted(map(int, rows)):
        label(x(budget), 352, f"{budget:,}", 'text-anchor="middle"')
    label(389, 381, "Budget per original headline (γ)", 'text-anchor="middle"')
    label(716, 260, "UCB baseline")
    for key, name, ink in (("LOLA", "LOLA", "#006b65"), ("Pure predictor", "Greedy", "#b04425")):
        pts = []
        for g in sorted(map(int, rows)):
            r = rows[str(g)]
            change = 100 * (r[key] / r["UCB"] - 1)
            pts.append((x(g), y(change), change))
        line = " ".join(f"{px:g},{py:.2f}" for px, py, _ in pts)
        dash = ' stroke-dasharray="8 5"' if name == "Greedy" else ""
        svg.append(
            f'<polyline points="{line}" stroke="{ink}" stroke-width="3.5" '
            f'stroke-linejoin="round" fill="none"{dash}/>'
        )
        for px, py, v in pts:
            svg.append(
                f'<circle cx="{px:g}" cy="{py:.2f}" r="4.7" fill="{ink}" '
                f'stroke="white" stroke-width="1.5"><title>{v:+.2f}%</title></circle>'
            )
        style = f'fill="{ink}" font-weight="bold" font-size="18"'
        label(716, pts[-1][1] + 5, f"{name}  {pts[-1][2]:+.2f}%", style)
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    source = RESULTS / "simulation_results_qwen_lora.json"
    target = RESULTS / "headline-policies.svg"
    target.write_text(chart(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8")
