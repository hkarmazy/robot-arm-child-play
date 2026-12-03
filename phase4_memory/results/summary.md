# Memory learner on arm play sessions (logit_appealon)

## Test sessions: ez

| measure | trained ez (n=5) | trained sieve (n=5) |
|---|---|---|
| ctx | 0.721 ± 0.014 | 0.707 ± 0.003 |
| alone | 0.695 ± 0.008 | 0.691 ± 0.006 |
| gain | 0.026 ± 0.013 | 0.016 ± 0.007 |
| ctx_rare | 0.700 ± 0.024 | 0.702 ± 0.006 |
| alone_rare | 0.664 ± 0.014 | 0.649 ± 0.010 |
| gain_rare | 0.036 ± 0.021 | 0.053 ± 0.009 |
| ctx_freq | 0.773 ± 0.027 | 0.721 ± 0.014 |
| lean_freq | 0.401 ± 0.020 | 0.373 ± 0.011 |
| true_freq_share | 0.413 ± 0.011 | 0.413 ± 0.011 |
| next_acc | 0.169 ± 0.003 | 0.037 ± 0.002 |
| next_repeat_belief | 0.175 ± 0.004 | 0.160 ± 0.003 |
| next_mostfreq_belief | 0.169 ± 0.003 | 0.175 ± 0.002 |
| next_repeat_base | 0.214 ± 0.003 | 0.214 ± 0.003 |
| next_mostfreq_base | 0.182 ± 0.003 | 0.182 ± 0.003 |
| next_switch_acc | 0.119 ± 0.003 | 0.039 ± 0.001 |

## Test sessions: sieve

| measure | trained ez (n=5) | trained sieve (n=5) |
|---|---|---|
| ctx | 0.600 ± 0.011 | 0.708 ± 0.005 |
| alone | 0.696 ± 0.010 | 0.691 ± 0.004 |
| gain | -0.097 ± 0.004 | 0.017 ± 0.008 |
| ctx_rare | 0.575 ± 0.018 | 0.701 ± 0.006 |
| alone_rare | 0.667 ± 0.015 | 0.648 ± 0.008 |
| gain_rare | -0.091 ± 0.007 | 0.053 ± 0.009 |
| ctx_freq | 0.662 ± 0.027 | 0.725 ± 0.021 |
| lean_freq | 0.338 ± 0.023 | 0.314 ± 0.012 |
| true_freq_share | 0.318 ± 0.002 | 0.318 ± 0.002 |
| next_acc | 0.032 ± 0.001 | 0.035 ± 0.001 |
| next_repeat_belief | 0.031 ± 0.002 | 0.031 ± 0.002 |
| next_mostfreq_belief | 0.031 ± 0.001 | 0.031 ± 0.001 |
| next_repeat_base | 0.031 ± 0.001 | 0.031 ± 0.001 |
| next_mostfreq_base | 0.031 ± 0.001 | 0.031 ± 0.001 |
| next_switch_acc | 0.028 ± 0.001 | 0.035 ± 0.002 |

## Basin depth vs how often the toy was met in training (E-Z test sessions)

Spearman correlation across the 32 toys between basin depth and training frequency, and mean depth of frequent (0-8) vs rare (9-31) toys.

| trained | space | rho(depth, freq) | depth frequent | depth rare |
|---|---|---|---|---|
| ez | emb_alone | 0.548 ± 0.096 | 0.144 ± 0.010 | 0.112 ± 0.007 |
| ez | out_ctx | 0.299 ± 0.274 | 0.168 ± 0.030 | 0.139 ± 0.028 |
| sieve | emb_alone | 0.077 ± 0.081 | 0.124 ± 0.005 | 0.119 ± 0.006 |
| sieve | out_ctx | 0.051 ± 0.070 | 0.120 ± 0.007 | 0.114 ± 0.008 |

## Arm: steps to first touch after a 0.3 s pre-move (lower is better)

| test sessions | strategy | all reaches | reaches to a new toy |
|---|---|---|---|
| ez | stay | 20.9 | 26.6 |
| ez | centre | 21.2 | 23.7 |
| ez | mostfreq | 20.5 | 23.7 |
| ez | oracle | 10.8 | 13.7 |
| ez | memory trained ez (n=5) | 20.827 ± 0.202 | 24.116 ± 0.170 |
| ez | memory trained sieve (n=5) | 22.264 ± 0.163 | 24.812 ± 0.216 |
| sieve | stay | 27.1 | 28.1 |
| sieve | centre | 24.2 | 24.7 |
| sieve | mostfreq | 25.5 | 26.0 |
| sieve | oracle | 14.5 | 15.0 |
| sieve | memory trained ez (n=5) | 25.474 ± 0.200 | 25.958 ± 0.205 |
| sieve | memory trained sieve (n=5) | 25.098 ± 0.169 | 25.518 ± 0.177 |
