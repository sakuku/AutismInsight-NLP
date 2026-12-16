"""One-time held-out topic-model test evaluation on the *saved* 128-article test.csv.

From project root:
 python Scripts/final_test_evaluation.py --run-final-test

Requires the original frozen CSVs and two trained models in root folders.
Output goes to root/results; never retrains and never re-splits data.
If 956-vs-957 source difference remains, set --acknowledge-source-drift explicitly
*only after* checking it and documenting why the 957 version was retained.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

ROOT=Path(__file__).resolve().parents[1]
CATEGORIES=['Genetics','Immunology','Interventions','Metabolism','Neuroscience']


def canonical(series):return series.astype('string').str.strip().str.replace(r'\.0$', '',regex=True)


def transformer_predict(model_dir,texts,batch_size=8):
    try:
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
    except ImportError as e:
        raise RuntimeError('Install dependencies from requirements-final.txt to use the transformer: '+str(e)) from e
    tokenizer=AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(str(model_dir),local_files_only=True)
    model.eval().to('cpu')
    predictions=[]
    for i in range(0,len(texts),batch_size):
        encoded=tokenizer(texts[i:i+batch_size], truncation=True, padding=True, max_length=256, return_tensors='pt')
        with torch.no_grad(): logits=model(**encoded).logits
        predictions.extend([model.config.id2label[int(k)] for k in logits.argmax(dim=-1).tolist()])
    return np.array(predictions)


def metrics(y,p):
    return {'n_test':len(y),'accuracy':float(accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,labels=CATEGORIES,average='macro',zero_division=0)),
            'weighted_f1':float(f1_score(y,p,labels=CATEGORIES,average='weighted',zero_division=0)),
            'correct':int(sum(np.asarray(y)==np.asarray(p))),
            'classification_report':classification_report(y,p,labels=CATEGORIES,output_dict=True,zero_division=0),
            'confusion_labels':CATEGORIES,'confusion_matrix':confusion_matrix(y,p,labels=CATEGORIES).tolist()}


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-final-test',action='store_true',help='one-time authorization to evaluate untouched test set')
    ap.add_argument('--acknowledge-source-drift',action='store_true',help='acknowledge documented 956/957 provenance discrepancy')
    args=ap.parse_args()
    datadir=ROOT/'Data'/'Processed';res=ROOT/'results'
    paths={x:datadir/(x+'.csv') for x in ['train','validation','test']}
    baseline=ROOT/'Models'/'tfidf_logreg_baseline.joblib'
    transformer=ROOT/'Models'/'distilbert_topic_classifier'
    needed=list(paths.values())+[baseline,transformer/'config.json']
    for path in needed:
        if not path.is_file():print('MISSING:',path)
    if any(not path.is_file() for path in needed): return 2
    if not res.is_dir(): raise FileNotFoundError('Existing root results folder is missing')
    datasets={name:pd.read_csv(path,dtype={'PMID':str}) for name,path in paths.items()}
    for name,df in datasets.items():
        if not {'PMID','Abstract','Primary_Category'}.issubset(df.columns):raise ValueError(f'{name}.csv missing required columns')
        if df.PMID.isna().any() or df.PMID.duplicated().any():raise ValueError(f'{name}.csv duplicate or missing PMIDs')
        if df.Abstract.isna().any() or df.Abstract.astype(str).str.strip().eq('').any():raise ValueError(f'{name}.csv contains empty abstracts')
    ids={k:set(canonical(d.PMID)) for k,d in datasets.items()}
    assert ids['train'].isdisjoint(ids['validation']) and ids['train'].isdisjoint(ids['test']) and ids['validation'].isdisjoint(ids['test'])
    assert len(datasets['train'])==597 and len(datasets['validation'])==128 and len(datasets['test'])==128
    assert datasets['test'].Primary_Category.isin(CATEGORIES).all()
    provenance=res/'pmid_reconciliation_summary.json'
    audit=json.loads(provenance.read_text(encoding='utf-8')) if provenance.is_file() else {'status':'NOT_CHECKED'}
    if not args.run_final_test:
        print('Preflight passed: 597/128/128, PMID-disjoint. Test NOT evaluated.')
        print('Provenance audit:',audit.get('status'))
        print('When ready, rerun with --run-final-test (and --acknowledge-source-drift if approved).')
        return 0
    if audit.get('status')!='MATCH' and not args.acknowledge_source_drift:
        print('Final test blocked: PMID source reconciliation is not MATCH.')
        print('Run Scripts/reconcile_dataset.py first. If documenting 957 as updated corpus, pass --acknowledge-source-drift.')
        return 3
    y=datasets['test']['Primary_Category'].to_numpy()
    x=datasets['test']['Abstract'].fillna('').astype(str).tolist()
    baseline_model=joblib.load(baseline)
    pred1=baseline_model.predict(x)
    pred2=transformer_predict(transformer,x)
    summaries={'evaluation_split':'test','n_test':len(y),
       'provenance_status':audit.get('status'),'source_drift_acknowledged':bool(args.acknowledge_source_drift),
       'TF-IDF_LogReg':metrics(y,pred1),'DistilBERT':metrics(y,pred2)}
    pd.DataFrame({'PMID':datasets['test'].PMID,'Title':datasets['test'].get('Title',''),
           'Actual':y,'TF-IDF_LogReg':pred1,'DistilBERT':pred2}).to_csv(res/'final_topic_test_predictions.csv',index=False)
    (res/'final_topic_test_metrics.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    for modelname in ['TF-IDF_LogReg','DistilBERT']:
        pd.DataFrame(summaries[modelname]['classification_report']).T.to_csv(res/f'{modelname}_test_classification_report.csv')
    print('Final held-out evaluation completed ONCE. 128 reserved abstracts.')
    for k in ['TF-IDF_LogReg','DistilBERT']:
        print(f'{k}: accuracy={summaries[k]["accuracy"]:.2%}; macro F1={summaries[k]["macro_f1"]:.3f}')
    print('Saved:',res/'final_topic_test_metrics.json')
    return 0

if __name__=='__main__':sys.exit(main())
