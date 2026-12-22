"""Scalar routing under the union of possible relations. No learned parameters."""
import csv
import sys
from statistics import mean

inputs = 'gene pathway cell_type cytof_marker'.split()
sinks = 'genome_context disease_state modality_flag'.split()
isolated = 'scrna_cell hic_region chromatin_region cpg mirna snp metabolite'.split()
types = inputs + sinks + isolated + ['module']
parents = {'module': inputs, 'cell_type': ['cytof_marker'],
           'disease_state': ['module', 'pathway', 'genome_context']}


def pool(change=None, swap=False):
    ids = (1, 0) if swap else (0, 1)
    h = {(kind, i): float(j + (kind == change and j == 0))
         for kind in types for j, i in enumerate(ids)}
    for _ in range(2):
        prev = h.copy()
        for dst, src in parents.items():
            for i in ids:
                h[dst, i] += mean(prev[s, i] for s in src)
    return mean(h['module', i] for i in range(2))


if __name__ == '__main__':
    expected = dict.fromkeys(isolated + sinks, 0.)
    expected.update(gene=.25, pathway=.25, cell_type=.25, cytof_marker=.375, module=.5)
    rows = [(k, pool(k) - pool(), expected[k]) for k in types]
    for name, swap in [('repeat', False), ('relabel', True)]:
        rows.append((name, max(abs(pool(k, swap) - pool(k)) for k in types), 0.))
    if any(abs(d - target) > 1e-12 for _, d, target in rows):
        raise ValueError('Unexpected synthetic routing effect')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['synthetic_check', 'scalar_pool_delta', 'expected', 'abs_tol'])
    out.writerows((*row, '1e-12') for row in rows)
