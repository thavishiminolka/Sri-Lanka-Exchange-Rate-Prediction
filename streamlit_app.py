"""Streamlit dashboard using the trained LKR exchange-rate models and results."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from app import predict  # Imports the existing trusted pickle and prediction logic.

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Exchange Rate Lab", layout="wide")

@st.cache_data
def load_results():
    return json.loads((ROOT / "artifacts" / "results.json").read_text(encoding="utf-8"))

R = load_results()
info = R["dataset"]
models = ["Extra Trees", "Linear Regression", "Persistence"]
scores = pd.DataFrame(R["scores"])
test = scores[scores["split"].eq("Test")].set_index("model").loc[models]
val = scores[scores["split"].eq("Validation")].set_index("model").loc[models]
metric_labels = {
    "MAE":"MAE (LKR)", "MSE":"MSE (LKR²)", "RMSE":"RMSE (LKR)",
    "MedAE":"Median AE (LKR)", "MAPE":"MAPE (%)", "sMAPE":"sMAPE (%)",
    "R2":"R²", "MASE":"MASE", "Bias":"Bias (LKR)",
    "Return MAE":"Return MAE (pp)", "Return RMSE":"Return RMSE (pp)",
}
feature_names = R["feature_names"]
extra, linear, naive = (test.loc[m] for m in models)
improvement = 100 * (linear.MAE-extra.MAE)/linear.MAE

st.sidebar.title("Exchange Rate Lab")
st.sidebar.caption("Sri Lanka")
page = st.sidebar.radio("Navigation", [
    "Overview", "Data & preprocessing", "Model methodology",
    "Evaluation & comparison", "Explainability", "Prediction", "Critical discussion",
], label_visibility="collapsed")

def show_metrics(data):
    table = data[list(metric_labels)].rename(columns=metric_labels).T
    st.dataframe(table.style.format("{:.6f}"), width="stretch")

def metric_cards(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)

if page == "Overview":
    st.title("Foreign currency exchange rate prediction in Sri Lanka")
    st.write("Predict the next available reporting day's indicative rate in Sri Lankan rupees per unit of foreign currency.")
    metric_cards([("Records",f"{info['clean_rows']:,}"),("Currencies",len(info["currencies"])),("Historical period","2016–2025"),("Forecast horizon","1 observation")])
    st.subheader("Problem definition")
    st.write("Exchange rate movements affect the LKR cost of imported goods, overseas payments and business budgeting. This study evaluates whether historical exchange-rate movements, volatility and calendar information can improve short-term forecasts.")
    st.subheader("Model comparison")
    metric_cards([("Extra Trees MAE",f"{extra.MAE:.5f}"),("Linear Regression MAE",f"{linear.MAE:.5f}"),("Persistence MAE",f"{naive.MAE:.5f}")])
    st.bar_chart(test[["MAE","RMSE"]], color=["#087d6b","#387da1"])
    st.info(f"Extra Trees reduces test MAE by {improvement:.2f}% relative to Linear Regression. Persistence has a slightly lower MAE, so the experiment does not demonstrate a reliable forecasting advantage over a no-change forecast.")
    st.caption("Source: Central Bank of Sri Lanka via Frankfurter. Historical indicative rates; not live transaction quotes.")

elif page == "Data & preprocessing":
    st.title("Data & preprocessing")
    st.write("Central Bank of Sri Lanka indicative rates were retrieved via the Frankfurter CBSL provider. The source quotes were inverted to obtain LKR per foreign currency unit. Lagged features and rolling statistics were prepared separately for each currency using only information available at the current observation.")
    st.write("Original observations: 19,280. ML-ready records after lag/rolling-window and target preparation:", f"{info['input_rows']:,}.")
    st.caption("Currencies: " + ", ".join(info["currencies"]))
    metric_cards([
        ("ML-ready rows",f"{info['clean_rows']:,}"),("Missing rows removed",info["missing_rows_removed"]),
        ("Duplicates removed",info["duplicates_removed"]),("Invalid rows removed",info["invalid_rows_removed"]),
    ])
    st.subheader("Preprocessing steps")
    st.markdown("""
1. Validate dates, currency codes and numerical exchange rates.
2. Inspect missing values, invalid records and duplicate currency/date keys.
3. Derive percentage changes, moving-average gaps and relative volatility.
4. Derive month and weekday; one-hot encode currency inside each fitted pipeline.
5. Split unique target dates chronologically into train, validation and test periods.
""")
    st.subheader("Chronological data split")
    splits = pd.DataFrame(R["splits"]).T.rename(columns={"rows":"Rows","from":"Start date","to":"End date"})
    st.dataframe(splits, width="stretch")
    st.bar_chart(splits[["Rows"]], color="#087d6b")
    st.caption("Train 70%, validation 15%, test 15%; no random shuffle. The future target is not an input.")
    st.subheader("Input features")
    st.dataframe(pd.DataFrame({"Feature":list(feature_names.values()),"Column":list(feature_names.keys())}),hide_index=True,width="stretch")
    st.subheader("Target and final prediction")
    st.latex(r"r_{t+1}=100\left(\frac{y_{t+1}}{y_t}-1\right)")
    st.latex(r"\hat{y}_{t+1}=y_t\left(1+\frac{\hat{r}_{t+1}}{100}\right)")
    st.write("Predict percentage change rather than the raw rate so currencies with different price scales can share a model. Convert the predicted return back into LKR using the current known rate. Reporting observations may be separated by weekends or holidays.")

elif page == "Model methodology":
    st.title("Model methodology")
    a,b = st.columns(2)
    with a:
        st.subheader("Extra Trees Regression")
        st.write("Extremely Randomized Trees averages several decision trees with randomly selected candidate features and randomized split thresholds. It can model nonlinear relationships and interactions.")
        st.markdown("- Supports tabular inputs and nonlinear patterns.\n- Randomized trees and averaging can reduce variance.\n- Does not require deep learning.\n- Here the full training data is used without bootstrap sampling.")
    with b:
        st.subheader("Linear Regression")
        st.write("Linear Regression estimates a weighted sum of the same input features. It is straightforward to interpret and provides a useful baseline.")
        st.subheader("Persistence")
        st.write("Predict the current rate as the next rate, equivalent to a zero predicted return. This benchmark tests whether machine learning adds useful predictive information.")
    st.subheader("Hyperparameter selection")
    sel=R["selected"]
    metric_cards([("Selected maximum depth",str(sel["max_depth"])),("Minimum samples per leaf",sel["min_samples_leaf"]),("Validation return MAE",f"{sel['validation_return_mae']:.6f}")])
    tune=pd.DataFrame(R["tuning"])
    tune["max_depth"]=tune["max_depth"].map(lambda x:"Unlimited" if pd.isna(x) else str(int(x)))
    st.dataframe(tune,hide_index=True,width="stretch")
    st.write("Seven Extra Trees configurations were compared on validation return MAE. The selected model and Linear Regression were refitted on train + validation, then evaluated on the untouched test set.")

elif page == "Evaluation & comparison":
    st.title("Evaluation & comparison")
    metric_cards([("Extra Trees MAE (LKR)",f"{extra.MAE:.5f}"),("RMSE (LKR)",f"{extra.RMSE:.5f}"),("MAPE",f"{extra.MAPE:.5f}%"),("MAE reduction vs linear",f"{improvement:.2f}%")])
    st.subheader("Held-out test results")
    show_metrics(test)
    st.bar_chart(test[["MAE","RMSE"]],color=["#087d6b","#387da1"])
    st.caption("Lower error values are preferred; R² is larger-is-better. Mean signed bias is ideally near zero.")
    st.info("Extra Trees slightly improves over Linear Regression. Persistence is almost equally good, and marginally better by test MAE and MAPE. High pooled R² also reflects the large differences in currency levels.")
    st.subheader("Actual vs predicted rates")
    currency=st.selectbox("Currency",info["currencies"],index=info["currencies"].index("USD"),key="chart_currency")
    series=pd.DataFrame(R["series"][currency])
    series["date"]=pd.to_datetime(series["date"])
    series=series.set_index("date")
    st.line_chart(series[["actual","extra","linear","persistence"]].rename(columns={"actual":"Actual","extra":"Extra Trees","linear":"Linear Regression","persistence":"Persistence"}), color=["#172d42","#087d6b","#d18c3b","#94a3b8"])
    st.subheader("Residual analysis")
    st.line_chart((series["extra"]-series["actual"]).rename("Extra Trees residual (LKR)"),color="#087d6b")
    st.caption("Residual = predicted − actual. Spikes indicate reporting days where the model missed a large movement.")
    st.subheader("Per-currency errors")
    per=pd.DataFrame(R["per_currency"])
    st.dataframe(per.pivot(index="currency",columns="model",values="MAE").loc[:,models].style.format("{:.6f}"),width="stretch")
    st.dataframe(per.pivot(index="currency",columns="model",values="MAPE").loc[:,models].style.format("{:.6f}%"),width="stretch")
    st.subheader("Validation results")
    show_metrics(val)
    with st.expander("Evaluation metric definitions"):
        st.write("MAE: average absolute error in LKR. MSE: mean squared error. RMSE: square root of MSE. Median AE: median absolute error. MAPE and sMAPE: relative percentage errors. R²: proportion of variation explained. MASE: per-currency error scaled by the training persistence error. Bias: mean signed error. Return MAE and Return RMSE: errors in predicted percentage change, measured in percentage points.")

elif page == "Explainability":
    st.title("Explainability")
    st.subheader("Permutation importance")
    st.write("Shuffle a feature in the held-out test data and measure the change in return MAE. Larger positive values suggest the fitted model benefits from that feature. Near-zero and negative values indicate little measurable contribution.")
    imp=pd.DataFrame(R["importance"])
    st.bar_chart(imp.set_index("label")[["importance"]],horizontal=True,color="#087d6b")
    st.dataframe(imp[["label","importance","std"]].rename(columns={"label":"Feature","importance":"MAE increase (pp)","std":"Standard deviation"}).style.format({"MAE increase (pp)":"{:.7f}","Standard deviation":"{:.7f}"}),hide_index=True,width="stretch")
    st.info(f"{imp.iloc[0]['label']} has the highest measured importance, but all changes are small. The findings indicate weak incremental predictive information, not a causal relationship.")

elif page == "Prediction":
    st.title("Exchange rate prediction")
    st.write("Choose a currency to use the latest complete historical example in the dataset, then edit the inputs if needed. All features must correspond to the same observation date.")
    cur=st.selectbox("Foreign currency",info["currencies"],index=info["currencies"].index("USD"),key="prediction_currency")
    example=R["examples"][cur]
    numeric=["change_1","change_5","gap_ma7","gap_ma30","vol7","vol30"]
    with st.form("forecast_"+cur):
        a,b=st.columns(2)
        with a:
            obs_date=st.date_input("Observation date",value=date.fromisoformat(example["date"]),key=cur+"_date")
        with b:
            current=st.number_input(f"Current rate (LKR per {cur})",min_value=0.00001,max_value=1000000.0,value=float(example["rate_lkr"]),format="%.6f",key=cur+"_rate")
        st.subheader("Historical features (%)")
        vals={}
        cols=st.columns(2)
        for i,k in enumerate(numeric):
            with cols[i%2]:
                vals[k]=st.number_input(feature_names[k],min_value=0.0 if k.startswith("vol") else -1000.0,max_value=1000.0,value=float(example[k]),format="%.6f",key=cur+k)
        submitted=st.form_submit_button("Predict next rate",type="primary",width="stretch")
    if submitted:
        try:
            inputs={"currency":cur,"rate_lkr":current,"month":obs_date.month,"day_of_week":obs_date.weekday(),**vals}
            forecast=predict(inputs)
            st.subheader(f"Next reporting day — LKR per {cur}")
            metric_cards([("Extra Trees",f"{forecast['extra']:.6f}"),("Linear Regression",f"{forecast['linear']:.6f}"),("Persistence",f"{forecast['persistence']:.6f}")])
            st.write(f"Extra Trees estimated change: {forecast['return']:+.6f}%")
            st.subheader("Local feature sensitivity")
            effects=pd.DataFrame(forecast["effects"])
            effects["Feature"]=effects["feature"].map(feature_names)
            effects["Change (LKR)"]=effects["delta"]
            st.bar_chart(effects.set_index("Feature")[["Change (LKR)"]],horizontal=True,color="#087d6b")
            st.dataframe(effects[["Feature","Change (LKR)"]].style.format({"Change (LKR)":"{:.7f}"}),hide_index=True,width="stretch")
            st.caption("One-at-a-time effect: prediction minus the prediction with that feature replaced by its training median for the selected currency. Effects are not additive; this is not SHAP.")
        except (ValueError,KeyError,TypeError) as exc:
            st.error(str(exc))

else:
    st.title("Critical discussion")
    a,b=st.columns(2)
    with a:
        st.subheader("Advantages")
        st.markdown("- Models nonlinear relationships and interactions.\n- Relative inputs allow comparison across currencies.\n- Fast inference and saved preprocessing pipelines.\n- Permutation importance supports interpretation.")
    with b:
        st.subheader("Disadvantages")
        st.markdown("- Less interpretable than Linear Regression.\n- Noise, policy announcements and abrupt regime changes are not reliably modeled.\n- Historical rates alone omit economic indicators.\n- No convincing improvement over persistence.")
    st.subheader("Limitations and improvements")
    st.write("Historical indicative rates may be rounded or rebased by the source service. The forecasts are one-step estimates and not live transaction quotes. Currency-specific errors are important because currencies have different rate scales. Further work should use verified macroeconomic variables, rolling-origin validation, and newer independent test periods.")
st.divider()
st.caption("Source: CBSL via Frankfurter · Historical observations 2016–2025")
