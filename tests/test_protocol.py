import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch import nn

from lidt_detection.calibration import select_threshold
from lidt_detection.evaluation import nested_splits
from lidt_detection.training import EMA, SessionBalancedSampler
from lidt_detection.annotations import estimate_annotation_profile


def test_ema_warmup_and_buffers():
    model=nn.BatchNorm1d(2)
    ema=EMA(model)
    with torch.no_grad():
        model.weight.fill_(3.)
        model.running_mean.fill_(7.)
    ema.update(model)
    assert torch.equal(ema.state["weight"],torch.full((2,),2.))
    assert torch.equal(ema.state["running_mean"],torch.full((2,),7.))


def test_full_balanced_batches_are_deterministic():
    rows=pd.DataFrame(dict(binary_label=[0,0,0,1,1],session_id=["a","a","b","c","d"]))
    sampler=SessionBalancedSampler(rows,batch_size=4,seed=123)
    batches=list(sampler)
    assert len(batches)==2 and all(len(batch)==4 for batch in batches)
    assert batches==list(sampler)
    for batch in batches:
        assert rows.iloc[batch].binary_label.sum()==2
    sampler.set_epoch(1)
    assert list(sampler)!=batches


def test_inner_calibration_uses_published_folds():
    data = Path(__file__).resolve().parents[1] / "data"
    rows = pd.read_csv(data / "development.csv")
    published = pd.read_csv(data / "inner_folds.csv")
    for ordered in (rows, rows.sample(frac=1, random_state=123)):
        for fold in range(5):
            train, test, splits = nested_splits(ordered, fold)
            assignments = published.loc[published.outer_fold.eq(fold)]
            predicted = []
            for index, (fit, cal) in enumerate(splits):
                assert set(train.iloc[cal].sample_id) == set(
                    assignments.loc[assignments.inner_fold.eq(index), "sample_id"])
                assert set(train.iloc[fit].sample_id) == set(
                    assignments.loc[assignments.inner_fold.ne(index), "sample_id"])
                assert not set(train.iloc[fit].session_id) & set(train.iloc[cal].session_id)
                assert not set(train.iloc[fit].session_id) & set(test.session_id)
                assert not set(train.iloc[cal].session_id) & set(test.session_id)
                predicted.extend(train.iloc[cal].sample_id)
            assert len(predicted) == len(set(predicted)) == len(train)
            assert set(predicted) == set(train.sample_id)


def test_threshold_can_reject_probability_one():
    threshold=select_threshold(np.array([0,0,1]),np.ones(3),recall_weight=.1)
    assert threshold>1.


def test_clean_inputs_do_not_estimate_rectangles():
    rows=pd.DataFrame(dict(source_domain=["app_raw_224"],before_path=["not_opened"],
                           after_path=["not_opened"],session_id=["evaluation"]))
    assert estimate_annotation_profile(rows)=={"app_raw_224":[]}


def test_cpu_training_smoke(tmp_path,monkeypatch):
    from PIL import Image
    from lidt_detection import training

    class Tiny(nn.Module):
        def __init__(self,pretrained):
            super().__init__()
            self.backbone=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,4))
            self.head=nn.Linear(4,2)
        def forward(self,x):
            return self.head(self.backbone(x))

    monkeypatch.setattr(training,"ConvNeXtDamageClassifier",Tiny)
    before=tmp_path/"before.png"
    after=tmp_path/"after.png"
    Image.fromarray(np.zeros((20,20),dtype=np.uint8)).save(before)
    Image.fromarray(np.ones((20,20),dtype=np.uint8)*20).save(after)
    rows=pd.DataFrame(dict(before_path=[str(before)]*4,after_path=[str(after)]*4,
                           session_id=["a","b","c","d"],binary_label=[0,0,1,1]))
    model,ema=training.train_one(rows,[],seed=1,epochs=1,batch_size=2,
                                 effective_batch_size=4,device=torch.device("cpu"))
    assert all(torch.isfinite(value).all() for value in ema.values())
    assert not next(model.backbone.parameters()).requires_grad
