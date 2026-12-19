"""Generate every number, table and figure the preprint uses from the results files.

    python preprint/make_preprint_assets.py
        -> preprint/generated/numbers.tex          one \\newcommand per reported number
           preprint/generated/tab_benchmark.tex    rows of Table 1
           preprint/generated/tab_certificates.tex rows of Table 2
           preprint/generated/tab_transfer.tex     rows of Table 3
           preprint/figures/*.png                  copied from figures/
           preprint/references.bib                 copied from docs/references.bib

Numbers are never typed into main.tex. Inputs: results/benchmark/results.json,
results/certificates/study.json, results/transfer/transfer_organ*.json and
preprint/generated/identities.json (written by verify_identities.py).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "preprint"
GEN = OUT / "generated"
FIGS = ("conformal_coverage.png", "sample_complexity.png")

_macros: dict[str, str] = {}


def mac(name: str, value) -> None:
    if name in _macros:
        raise KeyError(f"duplicate macro {name}")
    if not name.isalpha():
        raise ValueError(f"macro names must be letters only: {name}")
    v = str(value)
    _macros[name] = "$-$" + v[1:] if v.startswith("-") else v


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def thousands(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


def site_key(name: str) -> str:
    """GBR-B -> GBRB, used inside macro names."""
    return name.replace("-", "")


def expected_verdict(meta: dict, source_prev: list[float]) -> str:
    """Generating mechanism visible to an unlabeled audit (annotation shift is invisible)."""
    prev = any(abs(a - b) > 1e-9 for a, b in zip(meta["true_prevalence"], source_prev))
    acq = (meta["stain_shift"] or meta["scanner_shift"] or meta["sensor_noise"]
           or meta["magnification"] != 40)
    if prev and acq:
        return "mixed_shift"
    if acq:
        return "acquisition_shift"
    if prev:
        return "prevalence_shift"
    return "no_detected_shift"


def benchmark() -> None:
    r = json.loads((ROOT / "results/benchmark/results.json").read_text())
    cfg, src = r["config"], r["source"]
    mac("cfgAlpha", cfg["alpha"]); mac("cfgDelta", cfg["delta"])
    mac("cfgEpsCov", cfg["eps_coverage"]); mac("cfgEpsRecal", cfg["eps_recal"])
    mac("cfgEpsECE", cfg["eps_ece"]); mac("cfgECETol", cfg["ece_tolerance"])
    mac("cfgBins", cfg["cert_bins"]); mac("cfgNfitBudget", cfg["n_labeled_fit"])
    mac("cfgReps", cfg["n_rep"]); mac("cfgSplits", cfg["n_conformal_splits"])
    mac("cfgNominal", f2(1 - cfg["alpha"]))
    mac("cfgCovTarget", f2(1 - cfg["alpha"] - cfg["eps_coverage"]))
    mac("srcAcc", f3(src["metrics_ts"]["accuracy"])); mac("srcAUROC", f3(src["metrics_ts"]["auroc"]))
    mac("srcECERaw", f3(src["metrics_raw"]["ece"])); mac("srcECETS", f3(src["metrics_ts"]["ece"]))
    mac("srcTemp", f2(src["temperature"])); mac("srcNtrain", thousands(src["n_train"]))
    mac("srcNcal", thousands(src["n_cal"])); mac("runtimeS", f"{r['runtime_s']:.0f}")

    sites = r["sites"]
    mac("nTargetSites", len(sites))
    rows, agree = [], 0
    source_prev = None
    for spec in r["benchmark"]["sites"]:
        if spec["role"] == "source":
            source_prev = list(spec["prevalence"])
    for s in sites:
        k, m, c, a = site_key(s["site"]), s["metrics"], s["certificate"], s["audit"]
        cs, cl = s["conformal"]["source split"], s["conformal"]["site-labeled split"]
        cb = s["certificate_bounds"]
        exp = expected_verdict(s["meta"], source_prev)
        agree += exp == a["verdict"]
        vals = {
            "Ctwost": f3(a["c2st_auc"]), "ECEsrc": f3(m["source_ts"]["ece"]),
            "ECEprior": f3(m["prior_shift_mlls"]["ece"]), "ECEsite": f3(c["metrics_after"]["ece"]),
            "Covsrc": f3(cs["coverage"]), "CovsrcSD": f3(cs["coverage_sd"]),
            "Covsite": f3(cl["coverage"]), "CovsiteSD": f3(cl["coverage_sd"]),
            "WorstCovsrc": f3(cs["worst_class_coverage"]),
            "CovLS": f3(s["conformal"]["label-shift weighted"]["coverage"]),
            "CovCS": f3(s["conformal"]["covariate-shift weighted"]["coverage"]),
            "CRCrisk": f3(s["crc_clinical"]["risk"]),
            "Nfit": f"{c['n_star']['recalibration_fit']:.0f}",
            "Nece": thousands(c["n_star"]["ece_verification"]),
            "Nconf": f"{c['n_star']['conformal_verification']:.0f}",
            "Ntotal": thousands(c["n_required"]),
            "ECEub": f3(cb["ece_upper_betting"]), "ECEubH": f3(cb["ece_upper_hoeffding"]),
            "ResVar": f3(cb["residual_variance"]),
            "ConsP": f3(s["calibration_test_prior_corrected"]["p_value"]),
            "Acc": f3(m["source_ts"]["accuracy"]), "AccSite": f3(c["metrics_after"]["accuracy"]),
        }
        for name, v in vals.items():
            mac(f"s{k}{name}", v)
        verdict = a["verdict"].replace("_shift", "").replace("_", " ")
        status = c["status"].replace("_", " ")
        rows.append(
            f"{s['site']} & {verdict} & {vals['Ctwost']} & {vals['ECEsrc']} & {vals['ECEprior']} & "
            f"{vals['ECEsite']} & {vals['ECEub']} & {vals['Covsrc']} & {vals['Covsite']} & "
            f"{vals['Nfit']} & {vals['Nece']} & {vals['Ntotal']} & \\textsc{{{status.lower()}}} \\\\")
    (GEN / "tab_benchmark.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    mac("auditAgree", agree)

    cov_src = [s["conformal"]["source split"]["coverage"] for s in sites]
    cov_site = [s["conformal"]["site-labeled split"]["coverage"] for s in sites]
    crc = [s["crc_clinical"]["risk"] for s in sites]
    nece = [s["certificate"]["n_star"]["ece_verification"] for s in sites]
    ntot = [s["certificate"]["n_required"] for s in sites]
    ub = [s["certificate_bounds"]["ece_upper_betting"] for s in sites]
    nfit = [s["certificate"]["n_star"]["recalibration_fit"] for s in sites]
    mac("covSrcMin", f3(min(cov_src))); mac("covSrcMax", f3(max(cov_src)))
    mac("covSiteMin", f3(min(cov_site))); mac("covSiteMax", f3(max(cov_site)))
    mac("covSiteSDMax", f3(max(s["conformal"]["site-labeled split"]["coverage_sd"] for s in sites)))
    mac("tgtN", thousands(min(sp["n"] for sp in r["benchmark"]["sites"] if sp["role"] == "target")))
    mac("poolPct", f"{100 * cfg['target_pool_frac']:.1f}")
    mac("overconf", f"{cfg['overconfidence']:g}")
    mac("covLossMax", f3(1 - cfg["alpha"] - min(cov_src)))
    mac("crcMin", f3(min(crc))); mac("crcMax", f3(max(crc)))
    mac("nEceMin", thousands(min(nece))); mac("nEceMax", thousands(max(nece)))
    mac("nTotMin", thousands(min(ntot))); mac("nTotMax", thousands(max(ntot)))
    mac("nFitMin", f"{min(nfit):.0f}"); mac("nFitMax", f"{max(nfit):.0f}")
    mac("ecebMin", f3(min(ub))); mac("ecebMax", f3(max(ub)))
    mac("nEceWorst", thousands(sites[0]["certificate_bounds"]["n_ece_worst_case"]))
    mac("nEceRatio", f"{sites[0]['certificate_bounds']['n_ece_worst_case'] / max(nece):.1f}")
    mac("nEceRatioHi", f"{sites[0]['certificate_bounds']['n_ece_worst_case'] / min(nece):.1f}")
    mac("nLabeled", thousands(min(s["certificate"]["n_labeled"] for s in sites)))
    statuses = {s["certificate"]["status"] for s in sites}
    mac("nReady", sum(s["certificate"]["status"] == "READY" for s in sites))
    mac("allReady", "true" if statuses == {"READY"} else "false")


def certificates() -> None:
    d = json.loads((ROOT / "results/certificates/study.json").read_text())
    mac("mcTrueECE", f3(d["true_ece"])); mac("mcResVar", f3(d["residual_variance"]))
    mac("mcBins", d["bins"]); mac("mcDelta", d["delta"]); mac("mcReps", 200)
    by = {(row["n"], row["method"].split()[0]): row for row in d["rows"]}
    names = {"hoeffding": "Hoeff", "empirical": "Bern", "betting": "Bet"}
    ns = sorted({n for n, _ in by})
    rows, mincov = [], 1.0
    for n in ns:
        cells = [thousands(n)]
        slacks = {m: by[(n, m)]["slack"] for m in names}
        best = min(slacks.values())
        for m, short in names.items():
            row = by[(n, m)]
            mincov = min(mincov, row["coverage"])
            mac(f"mc{short}Slack{_word(n)}", f3(row["slack"]))
            s = f3(row["slack"])
            cells.append(f"\\textbf{{{s}}}" if row["slack"] == best else s)
        cells += [f"{min(by[(n, m)]['coverage'] for m in names):.3f}"]
        rows.append(" & ".join(cells) + " \\\\")
    (GEN / "tab_certificates.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    mac("mcMinCov", f"{mincov:.3f}")


def _word(n: int) -> str:
    return {200: "TwoH", 500: "FiveH", 1000: "OneK", 2000: "TwoK"}[n]


def transfer() -> None:
    files = sorted((ROOT / "results/transfer").glob("transfer_organ*.json"),
                   key=lambda p: float(p.stem.replace("transfer_organ", "")))
    rows = []
    for f in files:
        r = json.loads(f.read_text())
        P, sm, o = r["pairs"], r["summary"], r["organ_shift"]
        mean = lambda k: sum(p[k] for p in P) / len(P)
        key = {0.0: "Zero", 0.15: "Low", 0.6: "High"}[o]
        vals = {"RhoDrift": f2(sm["mean_spearman_c2st"]), "RhoN": f2(sm["mean_spearman_nstar"]),
                "GainOwn": f3(mean("c2st_gain_oracle")), "GainTr": f3(mean("c2st_gain_transferred")),
                "ECEOwn": f"{-mean('ece_gain_oracle'):+.3f}",
                "ECETr": f"{-mean('ece_gain_transferred'):+.3f}"}
        share = mean("c2st_gain_transferred") / mean("c2st_gain_oracle")
        vals["Share"] = f"{100 * share:.0f}"
        for k, v in vals.items():
            mac(f"tr{key}{k}", v)
        mac(f"tr{key}Shift", o)
        rows.append(f"{o} & {vals['RhoDrift']} & {vals['RhoN'].replace('-', '$-$')} & "
                    f"{vals['GainOwn']} & {vals['GainTr'].replace('-', '$-$')} & "
                    f"{vals['ECEOwn'].replace('-', '$-$')} & {vals['ECETr'].replace('-', '$-$')} \\\\")
        if key == "Low":
            mac("trNHosp", len(r["hospitals"])); mac("trNCancers", len(r["cancers"]))
    shares = []
    for f in files:
        P = json.loads(f.read_text())["pairs"]
        o = sum(p["c2st_gain_oracle"] for p in P)
        if o > 0:
            shares.append(sum(p["c2st_gain_transferred"] for p in P) / o)
    mac("trShareMax", f"{100 * max(shares):.0f}")
    (GEN / "tab_transfer.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def identities() -> None:
    p = GEN / "identities.json"
    d = json.loads(p.read_text())
    mac("idECEerr", f"{d['ece_signvector_max_abs_err']:.1e}".replace("e-", "\\times10^{-") + "}")
    mac("idMomentErr", f"{d['moment_match_max_abs_err']:.1e}".replace("e-", "\\times10^{-") + "}")
    mac("idCoralGap", f3(d["coral_vs_true_inverse_rel_gap"]))
    mac("idTrials", d["trials"]); mac("idSamples", 2 * d["trials"])


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    benchmark()
    certificates()
    transfer()
    identities()
    lines = ["% generated by preprint/make_preprint_assets.py -- do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in _macros.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for f in FIGS:
        shutil.copy2(ROOT / "figures" / f, OUT / "figures" / f)
    shutil.copy2(ROOT / "docs" / "references.bib", OUT / "references.bib")
    print(f"OK {len(_macros)} macros, 3 tables, {len(FIGS)} figures, references.bib")


if __name__ == "__main__":
    main()
