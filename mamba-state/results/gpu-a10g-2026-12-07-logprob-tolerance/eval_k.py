"""Evaluate check_logprobs_close at top-k for k=1..5 from recorded top-5 logprobs."""
import json, sys, warnings
sys.path.insert(0, "/home/lkhun9311/workspace/oss/vllm-kvcc-main")
sys.path.insert(0, "/tmp/claude-1000/s/855155335007/scratchpad"); from clc_standalone import check_logprobs_close
warnings.simplefilter("ignore")

class LP:
    def __init__(self, lp): self.logprob = lp

def trunc(out, k):
    lps = []
    for tok, d in zip(out["token_ids"], out["logprobs"]):
        lps.append({int(t): LP(v[0]) for t, v in d.items() if v[1] <= k or int(t) == tok})
    return out["token_ids"], out["text"], lps

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    res = {}
    for k in range(1, 6):
        bad = []
        for r in rows:
            try:
                check_logprobs_close(outputs_0_lst=[trunc(r["alone"], k)], outputs_1_lst=[trunc(r["joined"], k)], name_0="a", name_1="j", warn_on_mismatch=False)
            except AssertionError:
                bad.append(r["prompt"])
        res[k] = bad
    diffpos = [next((i for i, (x, y) in enumerate(zip(r["alone"]["token_ids"], r["joined"]["token_ids"])) if x != y), None) for r in rows]
    print(path.split("/")[-1], "rows", len(rows), "first_diff", diffpos)
    for k, bad in res.items():
        print(f"  k={k} fails {len(bad)}/{len(rows)} {bad}")
