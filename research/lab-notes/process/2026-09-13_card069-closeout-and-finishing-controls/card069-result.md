# Card069: trained compression does not beat ordinary3D continuation

Both60K successful-update arms completed and validated. Independent score audit passed1,465checks. Overall prospective gate FAIL, no promotion. Total GPU charge2147.28s<3600s.

| Metric | Original3D | Ordinary continuation | Compressed8D continuation |
|---|---:|---:|---:|
| B250 recall | .72426 | .73506 | .73383 |
| R_NX inverse-K AUC | .27361 | .28613 | .28199 |
| T15 | .81891 | .84245 | .83264 |
| C15 | .87893 | .87948 | .87952 |
| Radius Spearman | .75463 | .77424 | .76758 |
| Global CPD | .17274 | .17928 | .13652 |

Compressed-minus-ordinary AUC−.00414, paired95%CI[-.00752,-.00091], misses the+.01 primary bar. CPD loss−.04277 and T15 loss−.00982 also fail their guards. B250 difference−.00123 has CI[-.00424,+.00210]; do not claim a significant recall difference. Compressed initialization recovers some3D recall but does not improve the complete recipe over the same added ordinary training. Compression branch paused.

Ordinary continuation's B250 gain+.01080 has CI[.00861,.01305]. This observation motivated070's matched dose/LR control; it does not isolate lowerLR from extra updates or optimizer restart. Both069heads used60K further updates, fresh AdamW,LR1e-4, and the fixed300Kfull-scale graph. One seed, exposed development queries,250Kreference. No public replacement.
