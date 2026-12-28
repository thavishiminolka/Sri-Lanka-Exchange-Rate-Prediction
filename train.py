"""Train one-day-ahead LKR rate forecasts from a single CSV."""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = ROOT / "artifacts"
SOURCE = ROOT / "sri_lanka_exchange_rates_ml.csv"
FEATURES = ["currency", "month", "day_of_week", "change_1", "change_5", "gap_ma7", "gap_ma30", "vol7", "vol30"]
NUM = FEATURES[1:]
NAMES = {"currency":"Currency", "month":"Month", "day_of_week":"Reporting weekday",
         "change_1":"1-observation change (%)", "change_5":"5-observation change (%)",
         "gap_ma7":"Gap from 7-observation mean (%)", "gap_ma30":"Gap from 30-observation mean (%)",
         "vol7":"7-observation relative volatility (%)", "vol30":"30-observation relative volatility (%)"}
SEED=42
def prepare(path=SOURCE):
    raw=pd.read_csv(path)
    d=raw.copy()
    d["date"]=pd.to_datetime(d["date"],errors="coerce")
    d["target_date"]=pd.to_datetime(d["target_date"],errors="coerce")
    numeric=["rate_lkr","rate_lag_1","rate_lag_5","rate_ma_7","rate_ma_30","rate_volatility_7","rate_volatility_30","target_next_rate_lkr"]
    for c in numeric: d[c]=pd.to_numeric(d[c],errors="coerce")
    d[numeric]=d[numeric].replace([np.inf,-np.inf],np.nan)
    missing=int(d[["date","target_date","currency"]+numeric].isna().any(axis=1).sum())
    d=d.dropna(subset=["date","target_date","currency"]+numeric)
    dup=int(d.duplicated(["date","currency"]).sum())
    d=d.drop_duplicates(["date","currency"]).sort_values(["date","currency"]).reset_index(drop=True)
    valid=(d[["rate_lkr","rate_lag_1","rate_lag_5","rate_ma_7","rate_ma_30","target_next_rate_lkr"]]>0).all(axis=1)&(d[["rate_volatility_7","rate_volatility_30"]]>=0).all(axis=1)&(d.target_date>d.date)
    invalid=int((~valid).sum()); d=d[valid].copy()
    d["month"]=d.date.dt.month; d["day_of_week"]=d.date.dt.dayofweek
    d["change_1"]=100*(d.rate_lkr/d.rate_lag_1-1)
    d["change_5"]=100*(d.rate_lkr/d.rate_lag_5-1)
    d["gap_ma7"]=100*(d.rate_lkr/d.rate_ma_7-1)
    d["gap_ma30"]=100*(d.rate_lkr/d.rate_ma_30-1)
    d["vol7"]=100*d.rate_volatility_7/d.rate_lkr
    d["vol30"]=100*d.rate_volatility_30/d.rate_lkr
    d["target_return"]=100*(d.target_next_rate_lkr/d.rate_lkr-1)
    # Check that next recorded observation matches the supplied target wherever available.
    z=d[["currency","date","rate_lkr"]].rename(columns={"date":"target_date","rate_lkr":"observed"})
    match=d.merge(z,on=["currency","target_date"])
    assert np.allclose(match.target_next_rate_lkr, match.observed, rtol=1e-9)
    info={"input_rows":len(raw),"input_columns":len(raw.columns),"missing_rows_removed":missing,
          "duplicates_removed":dup,"invalid_rows_removed":invalid,"clean_rows":len(d),"target_cross_checks":len(match),
          "currencies":sorted(d.currency.unique().tolist()),"start":str(d.date.min().date()),"end":str(d.target_date.max().date())}
    return d.reset_index(drop=True),info

def make_model(est):
    # Currency encoding is fitted on training observations only; relative features need no scaling.
    return Pipeline([("encode",ColumnTransformer([("currency",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["currency"]),("numeric","passthrough",NUM)])),("regressor",est)])

def split_data(d):
    dates=sorted(d.target_date.unique())
    a,b=dates[int(len(dates)*.70)-1],dates[int(len(dates)*.85)-1]
    return d[d.target_date<=a],d[(d.target_date>a)&(d.target_date<=b)],d[d.target_date>b]

def rates(model,frame):
    return frame.rate_lkr.to_numpy()*(1+model.predict(frame[FEATURES])/100)

def metrics(frame,pred,scales):
    y=frame.target_next_rate_lkr.to_numpy(); c=frame.rate_lkr.to_numpy()
    e=pred-y; ae=abs(e); ret_e=100*e/c
    den=frame.currency.map(scales).to_numpy()
    return {"MAE":float(ae.mean()),"MSE":float(np.mean(e**2)),"RMSE":float(np.sqrt(np.mean(e**2))),
            "MedAE":float(np.median(ae)),"MAPE":float(np.mean(ae/y)*100),
            "sMAPE":float(np.mean(200*ae/(abs(y)+abs(pred)))),"R2":float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
            "MASE":float(np.mean(ae/den)),"Bias":float(e.mean()),"Return MAE":float(np.mean(abs(ret_e))),
            "Return RMSE":float(np.sqrt(np.mean(ret_e**2)))}

def train():
    OUT.mkdir(exist_ok=True)
    d,info=prepare()
    tr,va,te=split_data(d)
    # MASE denominator is calculated exclusively on initial training data by currency.
    scales=tr.assign(naive_error=abs(tr.target_next_rate_lkr-tr.rate_lkr)).groupby("currency").naive_error.mean()
    configs=[(3,80),(5,80),(7,80),(None,80),(5,200),(None,200),(3,400)]
    tuning=[]
    for depth,leaf in configs:
        p=make_model(ExtraTreesRegressor(n_estimators=100,max_depth=depth,min_samples_leaf=leaf,max_features=0.85,random_state=SEED,n_jobs=-1))
        p.fit(tr[FEATURES],tr.target_return)
        m=metrics(va,rates(p,va),scales)
        tuning.append({"max_depth":depth,"min_samples_leaf":leaf,"validation_return_mae":m["Return MAE"],"validation_mape":m["MAPE"]})
    best=min(tuning,key=lambda x:x["validation_return_mae"])
    # Keep validation scores from models never fitted on validation data.
    models = {"Linear Regression":make_model(LinearRegression()),"Extra Trees":make_model(ExtraTreesRegressor(
        n_estimators=100,max_depth=best["max_depth"],min_samples_leaf=best["min_samples_leaf"],max_features=.85,random_state=SEED,n_jobs=-1))}
    scores=[]
    for name,model in models.items():
        model.fit(tr[FEATURES],tr.target_return)
        scores.append({"split":"Validation","model":name,**metrics(va,rates(model,va),scales)})
    scores.append({"split":"Validation","model":"Persistence",**metrics(va,va.rate_lkr.to_numpy(),scales)})
    # Refit chosen parameters on train+validation, then evaluate untouched test.
    fit=pd.concat([tr,va])
    for model in models.values(): model.fit(fit[FEATURES],fit.target_return)
    test_preds={name:rates(model,te) for name,model in models.items()}
    test_preds["Persistence"]=te.rate_lkr.to_numpy()
    per_currency=[]
    for name,pred in test_preds.items():
        scores.append({"split":"Test","model":name,**metrics(te,pred,scales)})
        for cur in info["currencies"]:
            mask=te.currency.eq(cur).to_numpy()
            per_currency.append({"currency":cur,"model":name,**metrics(te.loc[mask],pred[mask],scales)})
    # Model-agnostic global XAI: shuffle one feature on held-out test inputs.
    xai=permutation_importance(models["Extra Trees"],te[FEATURES],te.target_return,scoring="neg_mean_absolute_error",n_repeats=5,random_state=SEED,n_jobs=1)
    importance=sorted([{"feature":f,"label":NAMES[f],"importance":float(a),"std":float(s)} for f,a,s in zip(FEATURES,xai.importances_mean,xai.importances_std)],key=lambda r:r["importance"],reverse=True)
    medians={c:fit[fit.currency.eq(c)][NUM].median().to_dict() for c in info["currencies"]}
    # Latest complete input row for each currency; dates are historical, not live data.
    examples={}
    for c,g in d.groupby("currency"):
        row=g.iloc[-1]; examples[c]={k:(str(row[k].date()) if k=="date" else float(row[k]) if k!="currency" else c) for k in ["date","rate_lkr"]+FEATURES}
    # Store a single pickle bundle including both fitted pipelines and metadata.
    bundle={"models":models,"features":FEATURES,"medians":medians,"currencies":info["currencies"],"sklearn_version":sklearn.__version__}
    with (OUT/"exchange_rate_model.pkl").open("wb") as f: pickle.dump(bundle,f)
    # Output evaluation records and a visual subset for dashboard.
    pred_df=te[["date","target_date","currency","rate_lkr","target_next_rate_lkr"]].copy()
    for name,pred in test_preds.items(): pred_df[name]=pred
    pred_df.to_csv(OUT/"test_predictions.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"metrics.csv",index=False);pd.DataFrame(per_currency).to_csv(OUT/"per_currency_metrics.csv",index=False)
    d[["date","target_date","rate_lkr","target_next_rate_lkr","target_return"]+FEATURES].to_csv(OUT/"preprocessed_data.csv",index=False)
    def period(f): return {"rows":len(f),"from":str(f.target_date.min().date()),"to":str(f.target_date.max().date())}
    series={c:[{"date":str(r.target_date.date()),"actual":r.target_next_rate_lkr,"extra":r["Extra Trees"],"linear":r["Linear Regression"],"persistence":r.Persistence} for _,r in g.iterrows()] for c,g in pred_df.groupby("currency")}
    summary={"dataset":info,"splits":{"Train":period(tr),"Validation":period(va),"Test":period(te)},"selected":best,"tuning":tuning,"scores":scores,"per_currency":per_currency,"importance":importance,"examples":examples,"medians":medians,"feature_names":NAMES,"series":series,"source":"CBSL via Frankfurter API, 2016–2025","version":sklearn.__version__}
    (OUT/"results.json").write_text(json.dumps(summary,separators=(",",":")))
    print(pd.DataFrame(scores).round(5).to_string(index=False))
    print("Best:",best,"\nXAI:",importance)
    return summary

if __name__=="__main__": train()
