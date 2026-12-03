# Basin depth as robustness (image alone, logit runs, 5 seeds each)

Flip level = extra noise (in units where a normal view has noise 6) at which the learner's answer changes. Flip in embedding: same, but the answer is the nearest toy centre in the image embedding, so the classifier's per-toy biases play no part. rho = Spearman correlation with training frequency across the 32 toys. Frequent = toys 0-8.

| trained | rho(flip, freq) | flip frequent | flip rare | rho within look-alike families | rho(flip in embedding, freq) | emb flip frequent | emb flip rare | rho(margin, freq) | margin frequent | margin rare |
|---|---|---|---|---|---|---|---|---|---|---|
| ez | 0.434 ± 0.193 | 6.657 ± 0.194 | 5.473 ± 0.180 | 0.445 ± 0.148 | 0.416 ± 0.121 | 6.356 ± 0.139 | 5.853 ± 0.091 | 0.508 ± 0.173 | 0.148 ± 0.013 | 0.112 ± 0.007 |
| sieve | 0.592 ± 0.095 | 7.113 ± 0.071 | 5.311 ± 0.173 | 0.630 ± 0.097 | 0.089 ± 0.194 | 6.263 ± 0.207 | 6.192 ± 0.038 | 0.155 ± 0.205 | 0.131 ± 0.009 | 0.121 ± 0.004 |
