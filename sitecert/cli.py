"""Command-line entry point.

    python -m sitecert benchmark [--out results/benchmark] [--figures figures] [--n-rep 100]
    python -m sitecert transfer [--organ-shift 0.15] [--out results/transfer]   # cross-cancer H5 study
    python -m sitecert nstar --alpha 0.1 --eps 0.05 --delta 0.1 [--bins 5]
    python -m sitecert datasets
    python -m sitecert manifest --budget-gb 650 [--out data/manifest/lean_manifest.csv]
    python -m sitecert cohorts [--out data/meta/cervical_slides.csv] [--glasgow-cgin HSIL]
"""
from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sitecert", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", help="run the semi-synthetic multi-site benchmark")
    b.add_argument("--out", default="results/benchmark")
    b.add_argument("--figures", default="figures")
    b.add_argument("--n-rep", type=int, default=100)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--no-figures", action="store_true")

    t = sub.add_parser("transfer", help="cross-cancer transfer study (hypothesis H5)")
    t.add_argument("--organ-shift", type=float, default=0.15)
    t.add_argument("--out", default="results/transfer")
    t.add_argument("--n-rep", type=int, default=40)

    n = sub.add_parser("nstar", help="closed-form verification sample sizes")
    n.add_argument("--alpha", type=float, default=0.1)
    n.add_argument("--eps", type=float, default=0.05)
    n.add_argument("--delta", type=float, default=0.1)
    n.add_argument("--bins", type=int, default=5)

    sub.add_parser("datasets", help="list the public cohort registry")

    c = sub.add_parser("cohorts", help="harmonised cervical slide table with patient-level splits")
    c.add_argument("--out", default="data/meta/cervical_slides.csv")
    c.add_argument("--glasgow-cgin", default="HSIL", choices=["HSIL", "cancer"])
    c.add_argument("--seed", type=int, default=0)

    m = sub.add_parser("manifest", help="download manifest for Paper 1 under a byte budget")
    m.add_argument("--budget-gb", type=float, default=650)
    m.add_argument("--out", default="data/manifest/lean_manifest.csv")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--min-s11", type=int, default=120)
    m.add_argument("--min-glasgow", type=int, default=300)
    m.add_argument("--no-s11", action="store_true", help="minimal plan: drop TissueNet site S11")
    args = ap.parse_args(argv)

    if args.cmd == "benchmark":
        from sitecert.pipeline import RunConfig, run_benchmark
        res = run_benchmark(cfg=RunConfig(n_rep=args.n_rep, seed=args.seed), out_dir=args.out,
                            fig_dir=args.figures, make_figures=not args.no_figures)
        print(f"{'site':8s} {'verdict':20s} {'ECE src':>8s} {'ECE site':>9s} "
              f"{'N*fit':>6s} {'N*total':>8s}  status")
        for s in res["sites"]:
            c = s["certificate"]
            print(f"{s['site']:8s} {s['audit']['verdict']:20s} "
                  f"{c['metrics_before']['ece']:8.3f} {c['metrics_after']['ece']:9.3f} "
                  f"{str(c['n_star']['recalibration_fit']):>6s} {str(c['n_required']):>8s}  "
                  f"{c['status']}")
        print(f"results: {args.out}/results.json  ({res['runtime_s']} s)")
    elif args.cmd == "transfer":
        from pathlib import Path

        from sitecert.data.synthetic import cross_cancer_benchmark, generate_cohort
        from sitecert.transfer import summarise, transfer_study
        cohorts = {c: generate_cohort(s)
                   for c, s in cross_cancer_benchmark(organ_shift=args.organ_shift).items()}
        res = transfer_study(cohorts, n_rep=args.n_rep)
        res["summary"] = summarise(res)
        res["organ_shift"] = args.organ_shift
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"transfer_organ{args.organ_shift}.json").write_text(
            json.dumps(res, indent=2, default=lambda o: None if o != o else str(o)))
        print(json.dumps(res["summary"], indent=2))
    elif args.cmd == "nstar":
        from sitecert.certify.bounds import conformal_pac_n, dkw_n, ece_n, hoeffding_n
        print(json.dumps({
            "conformal_pac_exact_beta": conformal_pac_n(args.alpha, args.eps, args.delta),
            "conformal_pac_dkw": dkw_n(args.eps, args.delta),
            "ece_estimation_fixed_bins": ece_n(args.eps, args.delta, args.bins),
            "accuracy_hoeffding": hoeffding_n(args.eps, args.delta),
        }, indent=2))
    elif args.cmd == "manifest":
        from sitecert.data.manifest import build, write
        items, summary = build(args.budget_gb, seed=args.seed, min_s11=args.min_s11,
                               min_glasgow=args.min_glasgow, include_s11=not args.no_s11)
        write(items, args.out)
        for k, v in summary.items():
            print(f"{k:22s} {v['slides']:5d} slides  {v['GB']:8.1f} GB  {v.get('access', '')}")
        print(f"manifest: {args.out}")
    elif args.cmd == "cohorts":
        from sitecert.data.cervical import load_all, patient_split, site_table, write_table
        slides = load_all(glasgow_cgin=args.glasgow_cgin)
        write_table(slides, args.out, patient_split(slides, seed=args.seed))
        print(f"{'cohort':10s} {'site':5s} {'slides':>6s} {'patients':>8s} {'normal':>6s} "
              f"{'LSIL':>5s} {'HSIL':>5s} {'cancer':>6s} {'excl':>5s}")
        for r in site_table(slides):
            print(f"{r['cohort']:10s} {r['site']:5s} {r['slides']:6d} {r['patients']:8d} "
                  f"{r['normal']:6d} {r['LSIL']:5d} {r['HSIL']:5d} {r['cancer']:6d} {r['excluded']:5d}"
                  + (f"  {r['institution']}" if "institution" in r else ""))
        print(f"table: {args.out}")
    elif args.cmd == "datasets":
        from sitecert.data.registry import REGISTRY
        for d in REGISTRY:
            print(f"{d.cancer:12s} {d.key:20s} {d.country:24s} [{d.citation}]")


if __name__ == "__main__":
    main()
