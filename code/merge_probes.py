"""Merge two SMP probe files (same model) into one by concatenating columns."""
import sys, torch
a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
A = torch.load(a); B = torch.load(b)
M = {k: torch.cat([A[k], B[k]], dim=-1) for k in ['W', 'b', 'Wd', 'bd']}
M['cols'] = A['cols'] + B['cols']; M['layers'] = sorted(set(A['layers']) | set(B['layers']))
torch.save(M, out); print('merged', len(M['cols']), 'columns')
