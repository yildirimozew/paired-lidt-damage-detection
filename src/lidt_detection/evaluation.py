"""Five fixed outer folds with calibration generated strictly inside each training split."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .annotations import estimate_annotation_profile
from .baselines import fit_predict
from .calibration import fit_temperature, select_threshold, calibrated_probability
from .model import ConvNeXtDamageClassifier
from .training import train_one, PairDataset


def nested_splits(rows: pd.DataFrame, outer_fold: int):
    train = rows.loc[rows.outer_fold.ne(outer_fold)].reset_index(drop=True)
    test = rows.loc[rows.outer_fold.eq(outer_fold)].reset_index(drop=True)
    if set(train.session_id) & set(test.session_id):
        raise ValueError("Outer sessions overlap")
    assignments = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "inner_folds.csv")
    assignments = assignments.loc[assignments.outer_fold.eq(outer_fold)]
    if not assignments.sample_id.is_unique or set(assignments.sample_id) != set(train.sample_id):
        raise ValueError("Published inner folds do not match the outer training samples")
    assignments = assignments.set_index("sample_id").loc[train.sample_id]
    if not np.array_equal(assignments.session_id.to_numpy(), train.session_id.to_numpy()):
        raise ValueError("Published inner-fold sessions do not match the manifest")
    if set(assignments.inner_fold) != {0, 1}:
        raise ValueError("Published inner folds must be numbered 0 and 1")
    ids = assignments.inner_fold.to_numpy()
    splits = [(np.flatnonzero(ids != fold), np.flatnonzero(ids == fold)) for fold in (0, 1)]
    for fit, calibration in splits:
        if set(train.iloc[fit].session_id) & set(train.iloc[calibration].session_id):
            raise ValueError("Inner sessions overlap")
    return train, test, splits


def metrics(frame: pd.DataFrame) -> dict:
    y, p = frame.binary_label.to_numpy(int), frame.prediction.to_numpy(int)
    recall, specificity = float(p[y==1].mean()), float((p[y==0]==0).mean())
    result = dict(n=len(frame),utility=.6*recall+.4*specificity,
                  accuracy=float((y==p).mean()),auroc=float(roc_auc_score(y,frame.probability)),
                  damage_recall=recall,specificity=specificity)
    for label in ("clear_damage","discoloration"):
        selected = frame.morphology.eq(label).to_numpy()
        result[label+"_recall"] = float(p[selected].mean()) if selected.any() else None
    return result


def atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary,index=False)
    temporary.replace(path)


def predict_fit(fit, test, output, *, seed, epochs, model_name, pretrained, device):
    output.mkdir(parents=True,exist_ok=True)
    identity = dict(fit=fit.sample_id.tolist(),test=test.sample_id.tolist(),
                    seed=seed,epochs=epochs,model=model_name,pretrained=pretrained,
                    fit_schema=fit[["sample_id","session_id","source_domain","binary_label"]].to_dict("records"),
                    test_schema=test[["sample_id","session_id","source_domain","binary_label"]].to_dict("records"),
                    fit_image_hashes=fit[["before_sha256","after_sha256"]].to_dict("records"),
                    test_image_hashes=test[["before_sha256","after_sha256"]].to_dict("records"),
                    training_sha256=hashlib.sha256(Path(__file__).with_name("training.py").read_bytes()).hexdigest(),
                    preprocessing_sha256=hashlib.sha256(Path(__file__).with_name("preprocessing.py").read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest(),
                    annotations_sha256=hashlib.sha256(Path(__file__).with_name("annotations.py").read_bytes()).hexdigest(),
                    baselines_sha256=hashlib.sha256(Path(__file__).with_name("baselines.py").read_bytes()).hexdigest())
    signature = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    state, prediction_path = output/"complete.json",output/"logits.csv"
    if state.exists():
        saved = json.loads(state.read_text())
        if saved["task_hash"] != signature:
            raise ValueError(f"Incompatible completed task: {output}")
        if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != saved["prediction_sha256"]:
            raise ValueError(f"Corrupt saved predictions: {output}")
        return pd.read_csv(prediction_path)
    if set(fit.session_id) & set(test.session_id):
        raise ValueError("Evaluation session used for training")
    profile = estimate_annotation_profile(fit)
    (output/"annotation_profile.json").write_text(json.dumps(profile,indent=2)+"\n")
    if model_name != "convnext_base":
        logits = fit_predict(fit,test,profile,model_name)
    else:
        model, ema = train_one(fit,profile,seed=seed,epochs=epochs,device=device,pretrained=pretrained)
        model.load_state_dict(ema)
        model.eval()
        dataset = PairDataset(test,profile)
        predictions = []
        with torch.inference_mode():
            for images, _labels in DataLoader(dataset,batch_size=8,shuffle=False):
                with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
                    scores = model(images.to(device))
                predictions.extend((scores[:,1]-scores[:,0]).float().cpu().tolist())
        logits = np.asarray(predictions)
        torch.save({"ema":{k:v.cpu() for k,v in ema.items()},"model_name":model_name,
                    "seed":seed,"epochs":epochs,"task_hash":signature},output/"model.pt")
        del ema,model
        if device.type=="cuda": torch.cuda.empty_cache()
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    columns = ["sample_id","session_id","source_domain","binary_label","morphology","outer_fold"]
    result = test[columns].copy()
    result["logit"] = logits
    atomic_csv(result,prediction_path)
    state.write_text(json.dumps(dict(task_hash=signature,
        prediction_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        **identity),indent=2)+"\n")
    return result


def grouped_evaluation(rows, output, *, seed, epochs=22, model_name="convnext_base",
                       pretrained=True, device=torch.device("cpu")):
    output = Path(output)
    if set(rows.outer_fold) != set(range(5)) or rows.groupby("session_id").outer_fold.nunique().max()!=1:
        raise ValueError("Five fixed session-disjoint outer folds are required")
    parts = []
    for fold in range(5):
        train,test,splits = nested_splits(rows,fold)
        root = output/f"seed_{seed}"/f"outer_{fold}"
        inner = []
        for index,(fit,calibration) in enumerate(splits):
            inner.append(predict_fit(train.iloc[fit],train.iloc[calibration],root/f"inner_{index}",
                         seed=seed,epochs=epochs,model_name=model_name,pretrained=pretrained,device=device))
        calibration = pd.concat(inner,ignore_index=True)
        assert calibration.sample_id.is_unique and set(calibration.sample_id)==set(train.sample_id)
        assert not set(calibration.session_id)&set(test.session_id)
        temperature = fit_temperature(calibration.binary_label,calibration.logit)
        probability = calibrated_probability(calibration.logit,temperature)
        threshold = select_threshold(calibration.binary_label,probability)
        outer = predict_fit(train,test,root/"outer",seed=seed,epochs=epochs,
                            model_name=model_name,pretrained=pretrained,device=device)
        outer["temperature"],outer["threshold"] = temperature,threshold
        outer["probability"] = calibrated_probability(outer.logit,temperature)
        outer["prediction"] = outer.probability.ge(threshold).astype(int)
        parts.append(outer)
        (root/"calibration.json").write_text(json.dumps(dict(temperature=temperature,
            threshold=threshold,calibration_samples=len(calibration),
            excluded_sessions=sorted(test.session_id.unique())),indent=2)+"\n")
    result = pd.concat(parts,ignore_index=True)
    assert len(result)==len(rows) and result.sample_id.is_unique
    root=output/f"seed_{seed}"
    atomic_csv(result,root/"predictions.csv")
    (root/"metrics.json").write_text(json.dumps(metrics(result),indent=2)+"\n")
    return result
