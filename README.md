# TrancheForge

A deterministic, standard-library Python 3.11+ engine for heterogeneous structured-credit portfolio loss modeling, synthetic collateralized debt obligation (CDO) tranche pricing, analytic sensitivity calculation, and multi-root implied-correlation calibration.

## Overview

TrancheForge models a heterogeneous credit portfolio on a uniform-weight Gaussian factor grid coupled with stochastic recovery severity and multi-curve discount factors generated via the bundled `curveforge` package.

Core capabilities include:
- **Finite-Grid Marginal Calibration & Loss Convolution:** Calibrates per-name factor default thresholds to match exact cumulative hazard-implied marginal default probabilities across discrete Gaussian quantile midpoints, then aggregates three-state conditional losses (no default, low severity, high severity) via exact integer convolution with optional loss-cap folding.
- **Tranche Valuation & Cash-Flow Legs:** Computes expected tranche losses, discounted protection legs, premium annuities, par spreads, and normalized upfronts across arbitrary capital-structure tranches.
- **Differentiated Risk Sensitivities:** Evaluates derivatives of normalized tranche upfront with respect to factor correlation (`rho`), common log-hazard shift (`log_hazard`), and common recovery logit shift (`recovery_shift`).
- **Multi-Root Implied-Correlation Calibration:** Scans correlation brackets in `[0, 0.99)` to locate sampled roots and sign-changing brackets, handling non-monotone tranche quote profiles that admit multiple implied correlations.
- **Diagnostics, Simulation & Research Tools:** Includes exhaustive tiny-portfolio state enumeration, pathwise Monte Carlo pricing and paired-shock variance reduction, moment reconciliation, factor-grid convergence studies, and JSON case serialization.

## Project Structure

- `trancheforge/`
  - `model.py`: Core immutable dataclasses (`Credit`, `Market`, `Settings`, `Tranche`, `Quote`, `Risk`, `Root`) and input validation.
  - `factors.py`: Gaussian quantile grid, piecewise-constant hazard marginals, binary-search conditional threshold calibration, and stochastic recovery severity.
  - `reference.py`: Reference implementation for `distribution`, `price`, `sensitivities`, and `calibrate`.
  - `candidate.py`: Target module for an optimized, independent implementation of `distribution`, `price`, `sensitivities`, and `calibrate`.
  - `validation.py`: Exhaustive state enumeration (`enumerate_losses`) and pathwise Monte Carlo cross-checks (`sample_losses`, `mc_report`).
  - `diagnostics.py`: Direct path cash flows, Monte Carlo upfront estimation, paired parameter-shock analysis, quote scanning, turning-point detection, and root conditioning.
  - `research.py`: Analytical conditional moments, PMF moment reconciliation, grid-node convergence studies, and factor/recovery stress scenarios.
  - `fixtures.py`: Deterministic synthetic portfolio generators, capital-structure stacks, and a multi-root tranche fixture.
  - `io.py`: Versioned JSON serialization and schema validation for synthetic cases.
- `curveforge/`: Bundled standard-library multi-curve interest-rate toolkit (`dates.py`, `curves.py`, `instruments.py`, `fixtures.py`) used to generate deterministic OIS discount curves.
- `tests/`: Unit, invariant, diagnostic, curve, and gate test suites (`test_tranches.py`, `test_invariants.py`, `test_diagnostics.py`, `test_dates_curves.py`, `test_evaluator.py`).
- `SPEC.md`: Mathematical and API specification for the probability model, tranche legs, risk sensitivities, and inverse calibration.
- `evaluate.py`: Verification gates (`pmf`, `price`, `risk`, `roots`) and performance benchmark runner comparing `candidate` against `reference`.
- `inspect_tranches.py`: CLI script for running moment audits, stress tests, grid convergence studies, Monte Carlo checks, and multi-root calibration.
- `case_report.py`: CLI script for generating, persisting, replaying, and analyzing synthetic market cases or implied-correlation root conditioning.

## Commands

Requires Python 3.11 or newer. No third-party packages are needed.

### Run the Test Suite

```bash
python -m unittest discover -s tests -v
```

### Run Research & Case Inspection Scripts

```bash
# Run distribution moment audits, factor/recovery stresses, grid convergence, and Monte Carlo checks
python inspect_tranches.py --seed 701 --names 12 --periods 4 --nodes 19 --paths 10000

# Inspect non-monotone implied-correlation roots and slope conditioning
python case_report.py --roots

# Generate and price a synthetic portfolio with paired recovery-shock diagnostics
python case_report.py --seed 701 --names 9 --paths 2000

# Save and replay a synthetic market case JSON file
python case_report.py --seed 701 --names 9 --save sample_case.json
python case_report.py --input sample_case.json --paths 2000
```

### Run Verification Gates & Benchmarks

```bash
# Run reference-only baseline timing benchmark
python evaluate.py --reference-only --names 12 --periods 4 --nodes 17 --repeats 1

# Run full benchmark comparing candidate vs. reference
python evaluate.py --benchmark --names 50 --periods 6 --nodes 41 --repeats 3

# Run verification gates for candidate implementation (pmf, price, risk, roots, or all)
python evaluate.py --gate all --seed 701
python evaluate.py --gate pmf --seed 1709
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.
