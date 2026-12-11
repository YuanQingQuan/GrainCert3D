"""Measure the archived three-section candidate ceiling against the stronger fixed arm."""
import hashlib
import json
from pathlib import Path
from statistics import mean

SOURCE = Path('results/exp5/three_plane_pair_preserving_moves_cohorts.json')
OUT = Path('results/exp5/three_plane_fixed_candidate_ceiling.json')


def metrics(score):
    return score['strict_face_f1'], -mean(score['axial_c2_rmse']), -score['off_axis_c2_rmse']


def main():
    original = SOURCE.read_bytes()
    source = json.loads(original)
    assert source['complete'] and len(source['rows']) == 14
    rows = []
    for case in source['rows']:
        scores = {arm: metrics(value) for arm, value in case['scores'].items()}
        winners = {ref: [arm for arm, value in scores.items()
                         if all(a > b for a, b in zip(value, scores[ref], strict=True))]
                   for ref in ('base', 'fixed')}
        rows.append({k: case[k] for k in ('specimen', 'offset', 'cohort')} | {'winners': winners})
    counts = {}
    for cohort in ('other_specimens', 'disjoint_windows'):
        group = [r for r in rows if r['cohort'] == cohort]
        counts[cohort] = dict(windows=len(group), **{ref: sum(bool(r['winners'][ref]) for r in group)
                                                     for ref in ('base', 'fixed')})
    assert counts['other_specimens']['windows'] == len({r['specimen'] for r in rows if r['cohort']=='other_specimens'}) == 4
    result = dict(complete=True, source_sha256=hashlib.sha256(original).hexdigest(),
                  scope='retrospective ceiling, no deployable selection',
                  metrics=['strict_face_f1', 'mean_axial_c2_rmse', 'off_axis_c2_rmse'], counts=counts, rows=rows)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(counts)


if __name__ == '__main__':
    main()
