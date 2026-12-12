"""Render results/benchmark/results.json as Markdown and LaTeX tables (numbers are never typed).

    python reports/benchmark_summary.py   ->  results/benchmark/summary.md, docs/generated/benchmark_table.tex
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def transfer_section() -> list[str]:
    """Cross-cancer transfer study (H5), if `python -m sitecert transfer` has been run."""
    files = sorted((ROOT / "results" / "transfer").glob("transfer_organ*.json"))
    if not files:
        return []
    out = ["\n## Cross-cancer transfer study (H5, generated)\n",
           "| organ-specific shift | drift-rank agreement (Spearman, C2ST) | N*-rank agreement | "
           "C2ST gain: own-cancer CORAL | C2ST gain: transferred CORAL | ECE change: own-cancer CORAL |",
           "|---|---|---|---|---|---|"]
    for f in files:
        r = json.loads(f.read_text())
        P, sm = r["pairs"], r["summary"]
        mean = lambda k: sum(p[k] for p in P) / len(P)
        out.append(f"| {r['organ_shift']} | {sm['mean_spearman_c2st']:.2f} | "
                   f"{sm['mean_spearman_nstar']:.2f} | {mean('c2st_gain_oracle'):.3f} | "
                   f"{mean('c2st_gain_transferred'):.3f} | {-mean('ece_gain_oracle'):+.3f} |")
    out.append("\nCancers: " + ", ".join(r["cancers"]) + f"; {len(r['hospitals'])} target hospitals "
               "sharing hospital-level acquisition maps. Positive ECE change means worse calibration.\n")
    return out


def main() -> None:
    r = json.loads((ROOT / "results" / "benchmark" / "results.json").read_text())
    src = r["source"]["metrics_ts"]
    md = ["# Semi-synthetic benchmark summary (generated)\n",
          f"Source site {r['source']['site']}: accuracy {src['accuracy']:.3f}, AUROC "
          f"{src['auroc']:.3f}, ECE {src['ece']:.3f} after source temperature scaling "
          f"(T = {r['source']['temperature']:.2f}). Runtime {r['runtime_s']} s on CPU.\n",
          "| site | audit verdict | C2ST AUC | acc. | ECE source-cal. | ECE label-free | "
          "ECE site-recal. | cov. source split | cov. site split | CRC risk | N*fit | N*total | status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{llrrrrrrrrl}", r"\toprule",
           r"Site & Verdict & C2ST & ECE$_\mathrm{src}$ & ECE$_\mathrm{prior}$ & "
           r"ECE$_\mathrm{site}$ & Cov$_\mathrm{src}$ & Cov$_\mathrm{site}$ & $N^*_\mathrm{fit}$ & "
           r"$N^*_\mathrm{total}$ & Status \\", r"\midrule"]
    for s in r["sites"]:
        m, c, a = s["metrics"], s["certificate"], s["audit"]
        after = c["metrics_after"]["ece"]
        cs, cl = s["conformal"]["source split"], s["conformal"]["site-labeled split"]
        nfit = c["n_star"]["recalibration_fit"]
        md.append(f"| {s['site']} | {a['verdict']} | {a['c2st_auc']:.3f} | "
                  f"{m['source_ts']['accuracy']:.3f} | {m['source_ts']['ece']:.3f} | "
                  f"{m['prior_shift_mlls']['ece']:.3f} | {after:.3f} | "
                  f"{cs['coverage']:.3f} ± {cs['coverage_sd']:.3f} | "
                  f"{cl['coverage']:.3f} ± {cl['coverage_sd']:.3f} | {s['crc_clinical']['risk']:.3f} | "
                  f"{nfit:.0f} | {c['n_required']:.0f} | {c['status']} |")
        tex.append(f"{s['site']} & {a['verdict'].replace('_', ' ')} & {a['c2st_auc']:.3f} & "
                   f"{m['source_ts']['ece']:.3f} & {m['prior_shift_mlls']['ece']:.3f} & "
                   f"{after:.3f} & {cs['coverage']:.3f} & {cl['coverage']:.3f} & {nfit:.0f} & "
                   f"{c['n_required']:.0f} & {c['status'].replace('_', ' ')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    cfg = r["config"]
    md.append(f"\nConfiguration: alpha = {cfg['alpha']}, delta = {cfg['delta']}, eps_recal = "
              f"{cfg['eps_recal']}, eps_ece = {cfg['eps_ece']}, certified-ECE bins = "
              f"{cfg['cert_bins']}, labeled fitting budget = {cfg['n_labeled_fit']}, "
              f"conformal splits = {cfg['n_conformal_splits']}, learning-curve replicates = "
              f"{cfg['n_rep']}. Coverage is mean ± SD over repeated calibrate/evaluate halves.\n")
    md += transfer_section()
    (ROOT / "results" / "benchmark" / "summary.md").write_text("\n".join(md), encoding="utf-8")
    out = ROOT / "docs" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
