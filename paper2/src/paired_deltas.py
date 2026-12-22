"""Post hoc split sensitivity, aggregating only predictions already scored by seed."""
import csv
import itertools
import math
from pathlib import Path

ROOT = Path('results/paper2/probe')
SEEDS = (42, 43, 44)
MODELS = ('majority', 'ridge', 'nearest')
SCHEMES = ('row', 'family', 'connected')


def differences(records):
    values = {}
    for rec in records:
        key = (int(rec['seed']), rec['model'], rec['scheme'])
        score = float(rec['macro_f1'])
        if key in values or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Duplicate key or invalid score')
        values[key] = score
    if set(values) != set(itertools.product(SEEDS, MODELS, SCHEMES)):
        raise ValueError('Incomplete or unexpected seed by model by split grid')
    for model, scheme in itertools.product(MODELS, SCHEMES[1:]):
        deltas = [values[s, model, 'row'] - values[s, model, scheme] for s in SEEDS]
        yield dict(model=model, contrast='row_minus_' + scheme,
                   **{f'seed_{s}': d for s, d in zip(SEEDS, deltas)},
                   mean=math.fsum(deltas) / len(deltas),
                   minimum=min(deltas), maximum=max(deltas))


if __name__ == '__main__':
    with (ROOT/'scores.csv').open() as f:
        rows = list(differences(csv.DictReader(f)))
    with (ROOT/'paired_deltas.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
