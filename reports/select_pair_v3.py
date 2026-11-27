"""Apply the predeclared validation gate to all pair-v3 candidates."""
import csv
import hashlib
import json
from pathlib import Path

def main():
    protocol=json.loads(Path('reports/pair_v3_protocol_frozen.json').read_text())
    manifest=Path(protocol['manifest'])
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=protocol['manifest_sha256']:
        raise ValueError('Frozen manifest hash changed')
    sources={'score_map':'runs/pair_v3_candidates/summary.csv',
             'florence_boxes':'runs/pair_v3_box_rules_combined/summary.csv'}
    candidates=[]
    for family,path in sources.items():
        for row in csv.DictReader(Path(path).open()):
            name=row.get('candidate',row.get('rule'))
            candidates.append({'family':family,'name':name,
                               'single_success_25':float(row['success_25']),
                               'pair_success_25':float(row['pair_success_25'])})
    base=next(x for x in candidates if x['family']=='score_map' and x['name']=='baseline')
    threshold=base['pair_success_25']+.02
    eligible=[x for x in candidates if x['single_success_25']>=base['single_success_25']
              and x['pair_success_25']>=threshold]
    # None of the current candidates qualifies for a bootstrap confirmation.
    result={'manifest_sha256':protocol['manifest_sha256'],'baseline':base,
            'minimum_pair_success_25':threshold,'eligible_before_bootstrap':eligible,
            'candidates':candidates,'selected':'protected_original_dense' if not eligible else 'needs_bootstrap',
            'new_final_test_evaluated':False}
    Path('reports/pair_v3_selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'selected':result['selected'],'candidates':len(candidates),
                      'eligible_before_bootstrap':len(eligible)},indent=2))


if __name__=='__main__':main()
