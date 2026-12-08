# Regression tests r4: hardened e2e test (A10G, 2026-12-08)

Kit `mamba-state/gpu-kit-test` at b4f3e45 (vLLM commit cd8bcdb032 on base 04493a5832); instance i-0e7db97165366f6a9, Spot g5.xlarge.
Change from r3: the long request uses `ignore_eos=True`, and the test asserts it is still running before the one-token prompt is added.

- e2e base: 1 failed in 334.57s; the assertion on the long request passed, the failure is `check_logprobs_close` on prompt 16 (`'9999999999999999'` joining vs `'998年…'` alone, token 0 ranked second).
- e2e fix: 1 passed in 32.83s, 32.87s, 65.97s.
- `test_scheduler.py`: base 4 failed / 364 passed, fix 3 failed / 365 passed; only the new scheduler test differs.
