# Logprob tolerance for the e2e regression test (A10G, 2026-12-07)

Kit `mamba-state/gpu-kit-logprobs` at 53a4e17; instance i-0dbf01d88deb22906, Spot g5.xlarge.
Qwen3.5-0.8B, ngram_gpu K=3; 12 one-token prompts, each alone and joining a running decode, greedy, top-5 logprobs.
`tolerance.txt` replays `check_logprobs_close` at top-k for k=1..5 (`eval_k.py` in the session scratchpad, logic copied from `tests/models/utils.py`).

| k | base fails | fix run 1 | fix run 2 |
|---|---|---|---|
| 1 | 11/12 | 3/12 | 3/12 |
| 2 | 8/12 | 0/12 | 0/12 |
| 3 | 5/12 | 0/12 | 0/12 |
| 5 | 2/12 | 0/12 | 0/12 |

The test uses k=2 with prompts 16, 32 and 151643: they fail on base even at k=3 and are token-identical on both fix runs.
Batch invariance is not an option: no Mamba or GDN backend supports it.
