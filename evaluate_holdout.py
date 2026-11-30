"""Evaluate the deployed classifier and locator on their existing held-out splits."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from gradcam import assess_views
from model import CHECKPOINT, ROOT, representatives
from fracatlas_data import load_splits
from localization import WEIGHTS
from train_locator import metrics

OUTPUT = ROOT / "evaluation_results"


def interval(success, total):
    if not total:
        return None
    p = success / total
    z = 1.96
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1+z*z/total)
    return [round(center-radius,4), round(center+radius,4)]


def binary_metrics(y, p):
    tp = int(np.sum(y & p))
    fn = int(np.sum(y & ~p))
    fp = int(np.sum(~y & p))
    tn = int(np.sum(~y & ~p))
    return dict(tp=tp,fn=fn,fp=fp,tn=tn,accuracy=(tp+tn)/len(y),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/(tp+fp),f1=2*tp/(2*tp+fp+fn),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                sensitivity_95ci=interval(tp,tp+fn),specificity_95ci=interval(tn,tn+fp),
                accuracy_95ci=interval(tp+tn,len(y)))


def evaluate():
    OUTPUT.mkdir(exist_ok=True)
    rows = representatives()
    summary = {"method":"Existing group-separated holdout, frozen checkpoints, thresholds unchanged",
               "limitations":["These test results have been inspected during development.",
                              "Patient-level independence is unverified.",
                              "Grouping uses filenames and perceptual similarity and may miss related scans.",
                              "The small classifier test set has only 16 normal image groups."]}
    summary["classifier_split_counts"] = dict(Counter(row["split"] for row in rows))
    with (ROOT/"grouped_images.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    assignments = {}
    for row in manifest:
        assignments.setdefault(row["group"],set()).add(row["split"])
    assert all(len(s)==1 for s in assignments.values())
    summary["groups_crossing_splits"] = 0
    model = tf.keras.models.load_model(CHECKPOINT,compile=False)
    outputs = []
    for row in rows:
        if row["split"]!="test":
            continue
        with Image.open(ROOT/row["path"]) as image:
            normal,_,result,span = assess_views(model,image)
        outputs.append(dict(path=row["path"],group=row["group"],actual=row["label"],
                            fracture_score=1-normal,view_min=span[0],view_max=span[1],result=result))
    with (OUTPUT/"classifier_predictions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    y=np.array([r["actual"]=="fractured" for r in outputs])
    score=np.array([r["fracture_score"] for r in outputs])
    summary["classifier_original_view"] = binary_metrics(y,score>=.5)
    # ROC AUC via pairwise positive-negative ordering, including half credit for ties.
    pairs=score[y,None]-score[None,~y]
    summary["classifier_original_view"]["roc_auc"]=float(np.mean((pairs>0)+.5*(pairs==0)))
    summary["majority_class_baseline_accuracy"]=max(float(y.mean()),float((~y).mean()))
    result=np.array([r["result"] for r in outputs])
    unsure=np.array(["Inconclusive" in r for r in result])
    positive=result=="Fracture suspected"
    summary["app_six_views"] = {
        "fractured":{"suspected":int(np.sum(y&positive)),"inconclusive":int(np.sum(y&unsure)),
                     "missed":int(np.sum(y&~positive&~unsure))},
        "normal":{"false_alarm":int(np.sum(~y&positive)),"inconclusive":int(np.sum(~y&unsure)),
                  "negative":int(np.sum(~y&~positive&~unsure))},
        "coverage":float((~unsure).mean()),
        "accuracy_among_decided":float(np.mean(y[~unsure]==positive[~unsure])),
        "miss_rate_all_fractures":float(np.sum(y&~positive&~unsure)/y.sum()),
    }
    print("CLASSIFIER",json.dumps(summary,indent=2),flush=True)
    archive=ROOT.parent/"FracAtlas-v1.zip"
    _,_,(images,masks,names)=load_splits(archive,with_names=True)
    locator=tf.keras.models.load_model(WEIGHTS,compile=False)
    margins=locator.predict(images,batch_size=12,verbose=0)
    summary["localization"]=metrics(margins,masks,0.)
    a=summary["localization"]
    a["overlap_rate"]=a["any_overlap"]/a["positive"]
    a["false_highlight_rate"]=a["negative_emitted"]/a["negative"]
    a["overlap_rate_95ci"]=interval(a["any_overlap"],a["positive"])
    a["false_highlight_rate_95ci"]=interval(a["negative_emitted"],a["negative"])
    summary["checkpoint_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (CHECKPOINT,WEIGHTS)}
    (OUTPUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("LOCALIZATION",json.dumps(a,indent=2),flush=True)


if __name__=="__main__":
    evaluate()
