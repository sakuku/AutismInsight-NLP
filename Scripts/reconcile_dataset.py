"""Compare original PubMed article PMIDs against final consolidated annotation PMIDs.

Examples from project root:
  python Scripts/reconcile_dataset.py
  python Scripts/reconcile_dataset.py --original Data/autisminsight_label_review.csv --annotations Data/Processed/all_annotations_team_confirmed.csv

No directories are created. Inputs are never modified. If original and annotated
PMIDs differ, inspect the resulting discrepancy table before finalizing provenance.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def canonical_pmid(series):
    return series.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)


def get_candidate_original(root):
    candidates = [
        root / 'Data' / 'autisminsight_label_review.csv',
        root / 'Data' / 'autisminsight_raw_1000.csv',
        root / 'Data' / 'Raw' / 'autisminsight_label_review.csv',
        root / 'Data' / 'Processed' / 'autisminsight_label_review.csv',
    ]
    return next((x for x in candidates if x.is_file()), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--original',type=Path,default=None,help='CSV containing original 956 unique PMIDs')
    ap.add_argument('--annotations',type=Path,default=None,help='consolidated 957-row CSV with Member and PMID')
    args=ap.parse_args()
    orig = args.original or get_candidate_original(ROOT)
    ann = args.annotations or ROOT / 'Data' / 'Processed' / 'all_annotations_team_confirmed.csv'
    if orig is None or not Path(orig).is_file():
        print('MISSING ORIGINAL COLLECTION. Expected Data/autisminsight_label_review.csv or Data/autisminsight_raw_1000.csv.')
        print('Find the source created by notebook Sections 12/14, or supply --original PATH.')
        return 2
    if not ann.is_file():
        print('MISSING FINAL ANNOTATIONS:',ann)
        print('In Jupyter after Section 19.3, run:')
        print('all_annotations_df.to_csv(processed_dir / "all_annotations_team_confirmed.csv", index=False)')
        return 2
    a=pd.read_csv(orig,dtype={'PMID':str}); b=pd.read_csv(ann,dtype={'PMID':str})
    for x,path in [(a,orig),(b,ann)]:
        if 'PMID' not in x.columns: raise ValueError(f'PMID column missing: {path}')
        x['PMID_norm']=canonical_pmid(x.PMID)
        if x.PMID_norm.isna().any() or (x.PMID_norm=='').any(): raise ValueError(f'Missing PMID in {path}')
    a=a.drop_duplicates('PMID_norm'); bdups=b.duplicated('PMID_norm').sum(); b=b.drop_duplicates('PMID_norm')
    left=set(a.PMID_norm); right=set(b.PMID_norm)
    extras=sorted(right-left); missing=sorted(left-right)
    records=[]
    for side,ids,df in [('Only in annotated set',extras,b),('Only in original set',missing,a)]:
        for pid in ids:
            r=df[df.PMID_norm==pid].iloc[0]
            records.append({'Issue':side,'PMID':pid,'Title':str(r.get('Title','')),'Member':str(r.get('Member',r.get('Assigned_Reviewer','')))})
    results=ROOT/'results'
    if not results.is_dir(): raise FileNotFoundError(f'Expected existing results folder: {results}')
    out_csv=results/'pmid_reconciliation_differences.csv';out_json=results/'pmid_reconciliation_summary.json'
    pd.DataFrame(records,columns=['Issue','PMID','Title','Member']).to_csv(out_csv,index=False)
    summary={'original_file':str(orig),'annotations_file':str(ann),'original_unique':len(left),'annotations_unique':len(right),
             'duplicate_annotation_pmids':int(bdups),'only_in_annotations':len(extras),'only_in_original':len(missing),
             'status':'MATCH' if left==right and bdups==0 else 'REVIEW_REQUIRED',
             'note':'A discrepancy does not automatically mean the added article is invalid; document the provenance before any removal.'}
    out_json.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print('Differences saved to',out_csv)
    if extras:print('Only in annotations:',extras[:20])
    if missing:print('Only in original:',missing[:20])
    return 0 if summary['status']=='MATCH' else 1

if __name__=='__main__':sys.exit(main())
