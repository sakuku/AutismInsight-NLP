"""Check every evidence annotation PMID against the team's saved topic split CSVs.

Run from project root: python Scripts/verify_evidence_split_alignment.py
The evidence annotation file is expected at Data/evidence_annotation_sheet.csv.
The script never modifies input labels or splits; it saves an alignment audit under results.
"""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def normal(x):return x.astype('string').str.strip().str.replace(r'\.0$','',regex=True)

def main():
    evidence=ROOT/'Data'/'evidence_annotation_sheet.csv'
    files={s:ROOT/'Data'/'Processed'/f'{s}.csv' for s in ('train','validation','test')}
    for path in [evidence,*files.values()]:
        if not path.is_file():print('MISSING',path);return 2
    ev=pd.read_csv(evidence,dtype={'PMID':str});ev.PMID=normal(ev.PMID)
    orig=[]
    for s,path in files.items():
        d=pd.read_csv(path,dtype={'PMID':str})[['PMID']];d.PMID=normal(d.PMID);d['Expected_Split']=s;orig.append(d)
    source=pd.concat(orig,ignore_index=True)
    if source.PMID.duplicated().any():raise ValueError('Shared topic splits have duplicate PMIDs')
    check=ev[['PMID','Split','Title']].merge(source,on='PMID',how='left',validate='one_to_one')
    bad=check[check.Split.ne(check.Expected_Split) | check.Expected_Split.isna()]
    report={'evidence_rows':len(check),'matched_rows':int(len(check)-len(bad)),
            'mismatches':int(len(bad)),'status':'MATCH' if bad.empty else 'REVIEW_REQUIRED'}
    output=ROOT/'results';assert output.is_dir(),'Missing root results directory'
    bad.to_csv(output/'evidence_split_alignment_discrepancies.csv',index=False)
    (output/'evidence_split_alignment.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return 0 if bad.empty else 1
if __name__=='__main__':raise SystemExit(main())
