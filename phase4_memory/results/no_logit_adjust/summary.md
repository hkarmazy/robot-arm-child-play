# Memory learner on arm play sessions (none_appealon)

## Test sessions: ez

| measure | trained ez (n=5) | trained sieve (n=5) |
|---|---|---|
| ctx | 0.705 ± 0.016 | 0.706 ± 0.003 |
| alone | 0.677 ± 0.008 | 0.683 ± 0.004 |
| gain | 0.028 ± 0.013 | 0.023 ± 0.005 |
| ctx_rare | 0.664 ± 0.025 | 0.693 ± 0.005 |
| alone_rare | 0.626 ± 0.010 | 0.634 ± 0.008 |
| gain_rare | 0.038 ± 0.019 | 0.059 ± 0.008 |
| ctx_freq | 0.810 ± 0.013 | 0.741 ± 0.012 |
| lean_freq | 0.444 ± 0.015 | 0.391 ± 0.010 |
| true_freq_share | 0.413 ± 0.011 | 0.413 ± 0.011 |
| next_acc | 0.168 ± 0.006 | 0.038 ± 0.002 |
| next_repeat_belief | 0.175 ± 0.005 | 0.161 ± 0.002 |
| next_mostfreq_belief | 0.169 ± 0.003 | 0.175 ± 0.003 |
| next_repeat_base | 0.214 ± 0.003 | 0.214 ± 0.003 |
| next_mostfreq_base | 0.182 ± 0.003 | 0.182 ± 0.003 |
| next_switch_acc | 0.118 ± 0.004 | 0.040 ± 0.001 |

## Test sessions: sieve

| measure | trained ez (n=5) | trained sieve (n=5) |
|---|---|---|
| ctx | 0.584 ± 0.010 | 0.708 ± 0.004 |
| alone | 0.678 ± 0.009 | 0.684 ± 0.006 |
| gain | -0.094 ± 0.009 | 0.024 ± 0.006 |
| ctx_rare | 0.533 ± 0.025 | 0.694 ± 0.003 |
| alone_rare | 0.627 ± 0.013 | 0.635 ± 0.009 |
| gain_rare | -0.095 ± 0.020 | 0.059 ± 0.009 |
| ctx_freq | 0.714 ± 0.034 | 0.744 ± 0.017 |
| lean_freq | 0.398 ± 0.038 | 0.330 ± 0.009 |
| true_freq_share | 0.318 ± 0.002 | 0.318 ± 0.002 |
| next_acc | 0.032 ± 0.001 | 0.035 ± 0.001 |
| next_repeat_belief | 0.031 ± 0.002 | 0.031 ± 0.002 |
| next_mostfreq_belief | 0.032 ± 0.001 | 0.031 ± 0.001 |
| next_repeat_base | 0.031 ± 0.001 | 0.031 ± 0.001 |
| next_mostfreq_base | 0.031 ± 0.001 | 0.031 ± 0.001 |
| next_switch_acc | 0.029 ± 0.001 | 0.035 ± 0.001 |

## Basin depth vs how often the toy was met in training (E-Z test sessions)

Spearman correlation across the 32 toys between basin depth and training frequency, and mean depth of frequent (0-8) vs rare (9-31) toys.

| trained | space | rho(depth, freq) | depth frequent | depth rare |
|---|---|---|---|---|
| ez | emb_alone | 0.525 ± 0.034 | 0.143 ± 0.009 | 0.113 ± 0.005 |
| ez | out_ctx | 0.349 ± 0.205 | 0.168 ± 0.031 | 0.131 ± 0.018 |
| sieve | emb_alone | 0.054 ± 0.087 | 0.125 ± 0.006 | 0.119 ± 0.005 |
| sieve | out_ctx | 0.036 ± 0.077 | 0.120 ± 0.008 | 0.115 ± 0.008 |

## Arm: steps to first touch after a 0.3 s pre-move (lower is better)

| test sessions | strategy | all reaches | reaches to a new toy |
|---|---|---|---|
| ez | stay | 20.9 | 26.6 |
| ez | centre | 21.2 | 23.7 |
| ez | mostfreq | 20.5 | 23.7 |
| ez | oracle | 10.8 | 13.7 |
| sieve | stay | 27.1 | 28.1 |
| sieve | centre | 24.2 | 24.7 |
| sieve | mostfreq | 25.5 | 26.0 |
| sieve | oracle | 14.5 | 15.0 |
