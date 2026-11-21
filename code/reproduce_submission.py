from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS","8")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse,hashlib,importlib,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from solar_ag_kt_clock import features
from solar_next_features import with_lag
from solar_weather_dynamics import table

HERE=Path(__file__).resolve().parent

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def data(train_path,test_path):
    train=pd.read_csv(train_path);test=pd.read_csv(test_path)
    assert "generation_mw" in train and "generation_mw" not in test
    train["dt"]=pd.to_datetime(train.datetime_utc,utc=True)
    test["dt"]=pd.to_datetime(test.datetime_utc,utc=True)
    train=train.sort_values("dt").reset_index(drop=True)
    ordered=test.sort_values("dt").reset_index(drop=True)
    assert train.id.is_unique and ordered.id.is_unique
    assert train.dt.max()<ordered.dt.min()
    _,base=features(train)
    context=pd.concat([train.iloc[-6:],ordered],ignore_index=True)
    _,cb=features(context)
    train_tables={"base":base,"lag":with_lag(train,base),"weather":table(train,base,"abs_change")}
    test_tables={"base":cb.iloc[6:].reset_index(drop=True),
        "lag":with_lag(context,cb).iloc[6:].reset_index(drop=True),
        "weather":table(context,cb,"abs_change").iloc[6:].reset_index(drop=True)}
    return train,test,ordered,train_tables,test_tables

def fit_predict(job):
    spec,train_path,test_path,workdir=job
    start=time.monotonic()
    train,test,ordered,tr,te=data(train_path,test_path)
    x=tr[spec["variant"]][spec["columns"]].astype(spec["dtypes"])
    tx=te[spec["variant"]][spec["columns"]].astype(spec["dtypes"])
    cls=getattr(importlib.import_module(spec["class_module"]),spec["class_name"])
    folder=Path(workdir)/"models"/spec["key"]
    if (folder/"model.pkl").exists():model=cls.load(str(folder))
    else:
        model=cls(path=str(folder.parent)+os.sep,name=spec["key"],problem_type="regression",
            eval_metric="mean_absolute_error",hyperparameters=spec["hyperparameters"])
        model.fit(X=x,y=train.generation_mw/train.installed_capacity_mwp,
            sample_weight=(train.installed_capacity_mwp/train.installed_capacity_mwp.mean()).to_numpy(),
            num_cpus=spec["num_cpus"],num_gpus=0,
            time_limit=None,verbosity=0)
        model.save()
    pred=np.asarray(model.predict(tx),dtype=np.float64)
    assert np.isfinite(pred).all()
    np.savez_compressed(Path(workdir)/f"pred_{spec['key']}.npz",cf=pred)
    record=dict(key=spec["key"],rows=len(train),features=x.shape[1],seconds=time.monotonic()-start,
        params_trained=model.params_trained)
    print("MODEL "+json.dumps(record),flush=True)
    return record

def export(recipe,train_path,test_path,workdir,out):
    train,test,ordered,tr,te=data(train_path,test_path)
    cap=ordered.installed_capacity_mwp.to_numpy()
    dark=te["base"].dark.to_numpy()>.5
    def mw(cf):return np.where(dark,0,np.clip(cf,0,1)*cap)
    predictions={}
    for spec in recipe["models"]:
        with np.load(Path(workdir)/f"pred_{spec['key']}.npz") as z:predictions[spec["key"]]=z["cf"]
    trio=np.column_stack([predictions[k] for k in ("base_lgb","cat","xgb")])
    raw_trio=mw(trio@np.asarray(recipe["prior_trio_weights"]))
    learned_trio=mw(trio@np.asarray(recipe["learned_trio_weights"]))
    lag=np.mean([mw(predictions[k]) for k in ("lag0","lag42")],axis=0)
    weather=np.mean([mw(predictions[k]) for k in ("weather0","weather42")],axis=0)
    p=np.round(raw_trio,4)
    p=np.round(.75*p+.25*lag,4)
    p=np.round(np.where(dark,0,np.clip(p+.125*(weather-lag),0,cap)),4)
    p=np.round(np.where(dark,0,np.clip(p+.75*recipe["trio_reweight_fraction"]*(learned_trio-raw_trio),0,cap)),4)
    slot=(ordered.dt.dt.hour*2+ordered.dt.dt.minute//30).to_numpy()
    offset=np.asarray(recipe["hour_offsets"])[slot]
    p=np.round(np.where(dark,0,np.clip(p-recipe["hour_strength"]*offset*cap,0,cap)),4)
    by_id=pd.Series(p,index=ordered.id).reindex(test.id).to_numpy()
    result=pd.DataFrame(dict(id=test.id,generation_mw=by_id))
    assert len(result)==17520 and result.id.is_unique and result.id.equals(test.id)
    assert np.isfinite(result.generation_mw).all() and (result.generation_mw>=0).all()
    assert (result.generation_mw<=test.installed_capacity_mwp+1e-4).all()
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out,index=False)
    return dict(rows=len(result),output=str(out),sha256=digest(out),
        matches_frozen_submission=digest(out)==recipe["expected_submission_sha256"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True);p.add_argument("--test",required=True)
    p.add_argument("--out",default="submission.csv");p.add_argument("--workdir",default="run")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--keys",help="Optional component subset, for training diagnostics only")
    args=p.parse_args()
    recipe=json.loads((HERE/"frozen_recipe.json").read_text())
    assert digest(args.train)==recipe["expected_train_sha256"],"Training data differs from frozen input"
    assert digest(args.test)==recipe["expected_test_sha256"],"Test data differs from frozen input"
    work=Path(args.workdir).resolve();work.mkdir(parents=True,exist_ok=True)
    run=dict(recipe_sha256=digest(HERE/"frozen_recipe.json"),train_sha256=digest(args.train),test_sha256=digest(args.test))
    marker=work/"input_manifest.json"
    if marker.exists():assert json.loads(marker.read_text())==run,"Cached model inputs changed"
    else:marker.write_text(json.dumps(run,indent=2))
    specs=recipe["models"]
    if args.keys:specs=[s for s in specs if s["key"] in args.keys.split(",")]
    jobs=[(s,str(Path(args.train).resolve()),str(Path(args.test).resolve()),str(work)) for s in specs]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(fit_predict,j) for j in jobs]):records.append(f.result())
    (work/"training_records.json").write_text(json.dumps(records,indent=2,default=str))
    if not args.keys:
        verification=export(recipe,args.train,args.test,work,args.out)
        (work/"verification.json").write_text(json.dumps(verification,indent=2))
        print("OUTPUT "+json.dumps(verification),flush=True)

if __name__=="__main__":main()
