# TrancheForge contract

## Finite-grid probability model

Use uniform-weight Gaussian quantile midpoints z_k = Phi^-1((k+0.5)/nodes). Each name has piecewise-constant hazard scaled by exp(log_hazard). Its cumulative marginal default probability is -expm1(-integrated hazard). For beta = loading*sqrt(rho), solve a threshold theta so the grid average of Phi((theta-beta*z_k)/sqrt(1-beta^2)) equals that marginal exactly. A continuous-Gaussian threshold generally misses the discrete marginal. Handle zero and one probabilities and beta=0 directly.

Conditional on z_k, each name has states 0, low and high with probabilities 1-p, p*(1-g) and p*g. Here g = sigmoid(intercept + recovery_shift - recovery_loading*z_k). Keep coincident and zero severities. Names are conditionally independent. Aggregate integer losses with convolution and average over the factor grid. Maximum=None requests support through sum(high). An explicit nonnegative integer cap folds all L>=cap into cap, padding zeros through cap even if cap exceeds the maximum possible loss.

## Tranches and risk

For boundaries A,D, tranche loss is max(0,min(L-A,D-A)). Return exact-model expected losses in loss units by date. For each period pay accrued protection as the loss increment at the end-period discount. The premium annuity discounts the period accrual times average start/end outstanding. The initial loss is zero. Par equals protection divided by annuity with zero convention if annuity vanishes. Upfront is (protection-coupon*annuity)/(D-A). No tranche may detach above total exposure. Accept one-pass tranche iterables, preserve order, and share model work.

sensitivities returns derivatives of normalized upfront in Risk order: rho, common log-hazard shift, common recovery logit shift. Differentiate the fitted probability threshold implicitly and propagate tangents through convolution and cap saturation. Use analytic or automatic differentiation of the implicit system. Repeated full-price differences or finite-differencing thresholds inside the candidate risk API are disallowed. Use independent central differences for validation. At rho=0 reject the risk input because the model uses sqrt(rho). Handle zero or certain default without dividing by a zero threshold derivative. Explain your approach when probabilities underflow.

## Inverse calibration

Given an increasing scan of rho points in [0,.99), target upfront and positive tolerance, return each sampled root within tolerance and one root per strict sign-changing adjacent bracket whose endpoints are not sampled roots. Preserve original bracket endpoints in Root. A sampled root has identical endpoints. Report calibrated residuals within tolerance and sort output by rho. With no identified roots return an empty tuple. The guarantee applies to observable scan brackets, so unsampled tangent roots require separate analysis. The public fixture has a nonmonotone quote with two different implied correlations.

## Implementation boundaries

Implement candidate.py independently from reference.py. Keep evaluator, fixtures and reference immutable. Preserve probability tails and exact grid size. Optimize shared conditional calibration, sparse three-state convolution and aggregation. Report both numerical agreement and measured resource use.
