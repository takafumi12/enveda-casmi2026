"""PROP-114: meta.json から §3.4 の 6 に当たる腕 (base より c19 か GL2 の欠けの分子が 5 を超えて増えた) を , 区切りで出す (rdkit 不要)"""
import json, sys
m = json.load(open(sys.argv[1]))
b = [x for x in m['metas'] if x['arm'] == 'base'][0]
kind = sys.argv[2] if len(sys.argv) > 2 else 'any'
out = [x['arm'] for x in m['metas'] if x['arm'] not in ('base', 'base_end') and (
    (kind in ('any', 'gl2') and x['n_gl2_miss'] - b['n_gl2_miss'] > 5) or (kind in ('any', 'c19') and x['n_miss_mol'] - b['n_miss_mol'] > 5))]
print(','.join(out))
