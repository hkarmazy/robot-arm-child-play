# ez_reach: recorded E-Z play (replay stand-in)

The E-Z memory model decides which toy is handled in each 5-second bin of a play session. It is under review
for publication, so its equations and code are not in this repository. If you would like the model code for
research, please reach out by email.

So that every result here can still be rerun, this folder replays what the real model produced:

- `ez_reach/__init__.py`: same interface as the real package (`load_triplets`, `EZSampler`, `SieveSampler`,
  `generate_series`). `generate_series` returns the recorded toy sequence for that sampler instead of running
  a model.
- `data/recorded_series.npz`: 6,970 recorded sequences (E-Z and the random "Sieve" baseline): every session that
  `phase3_bc`, `phase4_memory`, `phase5_reach_memory` and `demo_html` draw with their default settings. Each is a
  list of toy ids per bin (255 = no toy handled), keyed by model, generator seed, N, S and T.
- `data/session_settings.csv`: the 75 session settings (N toys, T bins, S share of bins with a toy in hand),
  taken from children's play sessions, with no identifiers.

The replay was checked against the real model: every session the scripts draw is identical. A sampler that was
not recorded (another seed, or options such as `--sessions fresh` or `--appeal off` in `phase4_memory/train.py`)
raises an error that says so.
