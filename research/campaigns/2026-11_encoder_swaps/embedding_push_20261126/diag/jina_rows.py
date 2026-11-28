"""Diagnostic: which of E0's 128 Jina check rows misses, and why (token count, text). Writes e0/jina_diag.json."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C, ep_data as D
S, sha = C.load_settings()
sh = D.fw_shards(S, "fw500", 5000000)
rj = np.sort(np.random.default_rng(int(S["e0"]["jina"]["seed"])).choice(5000000, 128, replace=False))
tx = D.texts(sh, rj)
with C.gpu_lease("ep-e0-jdiag", "E0 Jina diagnostic (128 rows)", vram_gb=4, job_timeout_s=900):
    m = D.load_jina()
    tok = m.tokenizer
    v = D.st_encode(m, tx, 32)
    sv = D.saved_vectors(sh, "fw500", rj)
    cs = (v * sv).sum(1)
    L = [len(tok(t)["input_ids"]) for t in tx]
    m.max_seq_length = 8192
    v2 = D.st_encode(m, tx, 8)
    cs2 = (v2 * sv).sum(1)
out = {"rows": rj.tolist(), "cos_512": cs.tolist(), "cos_8192": cs2.tolist(), "tokens": L,
       "worst": [{"row": int(rj[i]), "cos_512": float(cs[i]), "cos_8192": float(cs2[i]), "tokens": int(L[i]), "text_head": tx[i][:300]} for i in np.argsort(cs)[:5]]}
C.write_result(C.EP_ROOT / "e0" / "jina_diag.json", out, S, sha)
print(json.dumps(out["worst"], indent=1))
