"""AutismInsight NLP integrated single-abstract demo (topic + evidence wording).

Run from the project root (or from any working directory):
 python Scripts/integrated_predict.py --title "Example title" --abstract "Study text..."
 python Scripts/integrated_predict.py --abstract "Study text..." --allow-partial

Models must be placed under existing root Models folder. No folders are created.
Outputs indicate model predictions about *text*, never clinical certainty.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import joblib
ROOT=Path(__file__).resolve().parents[1]


def infer(title,abstract,allow_partial=False):
    if not abstract or not abstract.strip():raise ValueError('An abstract is required')
    text=(title.strip()+'. '+abstract.strip()) if title.strip() else abstract.strip()
    out={'input_title':title,'topic':{},'research_text':{}}
    artifacts=[
        ('topic','tfidf',ROOT/'Models'/'tfidf_logreg_baseline.joblib',abstract),
        ('research_text','finding_type',ROOT/'Models'/'evidence_finding_type_tfidf_logreg.joblib',text),
        ('research_text','uncertainty_language',ROOT/'Models'/'evidence_uncertainty_tfidf_logreg.joblib',text),
    ]
    for group,name,path,input_text in artifacts:
        if not path.is_file():
            if not allow_partial:raise FileNotFoundError(f'Missing model: {path}')
            out[group][name]={'status':'model_not_available'};continue
        model=joblib.load(path)
        out[group][name]={'prediction':str(model.predict([input_text])[0])}
    transformer=ROOT/'Models'/'distilbert_topic_classifier'
    if not (transformer/'config.json').is_file():
        if not allow_partial:raise FileNotFoundError(f'Missing transformer: {transformer}')
        out['topic']['distilbert']={'status':'model_not_available'}
    else:
        try:
            import torch
            from transformers import AutoTokenizer,AutoModelForSequenceClassification
            tokenizer=AutoTokenizer.from_pretrained(str(transformer),local_files_only=True)
            model=AutoModelForSequenceClassification.from_pretrained(str(transformer),local_files_only=True).eval()
            encoded=tokenizer([abstract],padding=True,truncation=True,max_length=256,return_tensors='pt')
            with torch.no_grad():logits=model(**encoded).logits
            label=model.config.id2label[int(logits.argmax(dim=-1)[0])]
            out['topic']['distilbert']={'prediction':label}
        except Exception as e:
            if not allow_partial:raise
            out['topic']['distilbert']={'status':'model_unavailable','reason':str(e)[:160]}
    out['interpretation_note']='Uncertainty labels describe hedged/strong language, not truth, study quality, or clinical reliability.'
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--title',default='');ap.add_argument('--abstract',required=True)
    ap.add_argument('--allow-partial',action='store_true',help='report any missing models without failing')
    x=ap.parse_args();print(json.dumps(infer(x.title,x.abstract,x.allow_partial),indent=2))

if __name__=='__main__':main()
