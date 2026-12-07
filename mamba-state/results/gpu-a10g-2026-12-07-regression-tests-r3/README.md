# Regression tests on A10G, run 3 (2026-12-07)

Kit `mamba-state/gpu-kit-test` at 9714940 (vLLM commit e4ccd05449 on base 04493a5832); instance i-04011ee59f026300e, Spot g5.xlarge.

| Test | base (tests only) | fix |
|---|---|---|
| e2e `test_ngram_one_token_prompt_joining_a_running_decode` | 1 failed in 330.58s | 1 passed in 59.81s, 33.01s, 32.42s (three runs) |
| `test_scheduler.py` | 4 failed, 364 passed in 266.91s | 3 failed, 365 passed in 211.79s |

- The base e2e failure: prompt 16 joining a decode generates `'9999999999999999'` with token 0 (`'!'`) as the second candidate; alone it generates `'998年，中国开始实施…'`.
- The new scheduler test fails only on base; the other three failures are the same on both sides.
