import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--out",default="benchmarks.json")
    args=p.parse_args()
    raw=pd.read_csv(args.train);raw["dt"]=pd.to_datetime(raw.datetime_utc,utc=True)
    raw=raw.sort_values("dt").reset_index(drop=True)
    x=raw.drop(columns=["id","datetime_utc","dt","generation_mw"]).copy()
    x["month"]=raw.dt.dt.month;x["hour"]=raw.dt.dt.hour;x["minute"]=raw.dt.dt.minute
    x["doy_sin"]=np.sin(2*np.pi*raw.dt.dt.dayofyear/365.25)
    x["doy_cos"]=np.cos(2*np.pi*raw.dt.dt.dayofyear/365.25)
    rows=[]
    for stamp in ("2023-07-01","2024-07-01"):
        start=pd.Timestamp(stamp,tz="UTC")
        fit=raw.dt<start;hold=(raw.dt>=start)&(raw.dt<start+pd.DateOffset(years=1))
        cap=raw.installed_capacity_mwp[hold].to_numpy();y=raw.generation_mw[hold].to_numpy()
        f=raw.loc[fit].copy();f["cf"]=f.generation_mw/f.installed_capacity_mwp
        f["month"]=f.dt.dt.month;f["slot"]=f.dt.dt.hour*2+f.dt.dt.minute//30
        climatology=f.groupby(["month","slot"]).cf.mean()
        keys=pd.MultiIndex.from_arrays([raw.dt[hold].dt.month,raw.dt[hold].dt.hour*2+raw.dt[hold].dt.minute//30])
        pred=climatology.reindex(keys).to_numpy()*cap
        rows.append(dict(start=stamp,model="month_slot_capacity_factor",mae=float(np.abs(pred-y).mean())))
        model=HistGradientBoostingRegressor(random_state=0,early_stopping=False)
        model.fit(x.loc[fit],raw.generation_mw[fit])
        pred=np.clip(model.predict(x.loc[hold]),0,cap)
        rows.append(dict(start=stamp,model="default_hist_gradient_boosting_proxy",mae=float(np.abs(pred-y).mean()),
            note="Proxy on shipped weather, capacity and calendar; not claimed to be organiser's pinned model"))
    Path(args.out).write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows),flush=True)

if __name__=="__main__":main()
