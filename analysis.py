"""P06 - Diabetes risk stratification: model, risk tiers and outreach targeting value."""
import sys, os, numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt, plotly.graph_objects as go
from kit import theme, dash, xl, readme
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
HERE=os.path.dirname(os.path.abspath(__file__)); SRC="Pima Indians Diabetes dataset (NIDDK via UCI/Kaggle); 768 patients, 8 measurements"
d=pd.read_csv(os.path.join(HERE,'data','pima_raw.csv')); z=['glucose','blood_pressure','skin_thickness','insulin','bmi']; d[z]=d[z].replace(0,np.nan)
X=d.drop(columns='diabetic'); y=d.diabetic.values; cv=StratifiedKFold(5,shuffle=True,random_state=0)
M={"Logistic regression":make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=2000)),"Gradient boosting":HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=150,random_state=0)}
P={k:cross_val_predict(m,X,y,cv=cv,method='predict_proba')[:,1] for k,m in M.items()}; auc={k:roc_auc_score(y,p) for k,p in P.items()}
gl=roc_auc_score(y,X.glucose.fillna(X.glucose.median())); print(auc,"glucose-only AUC",gl)
best=max(auc,key=auc.get); p=P[best]
S=d.copy(); S['patient_id']=np.arange(1,len(S)+1); S['prob']=p.round(4); S['risk_rank']=pd.qcut(S.prob.rank(method='first',ascending=False),4,labels=[4,3,2,1]).astype(int)  # 1 = highest
S['risk_rank']=5-S.risk_rank; S['risk_tier']=S.risk_rank.map({1:'1 Very high',2:'2 High',3:'3 Moderate',4:'4 Low'}); S['risk_rank']=S.risk_rank.astype(int)
con=duckdb.connect(); con.register('scored',S); Q=open(os.path.join(HERE,'queries.sql')).read().split('-- name: capture')
tier=con.sql(Q[0].split('\n',2)[2]).df(); cap=con.sql(Q[1].split('\n',1)[1]).df(); print(tier); print(cap)
prev=y.mean(); top=tier.iloc[0]; c30=float(cap[cap.pct_covered==30].cases_reached_pct.iloc[0]); lift=top.prevalence_pct/100/prev
# importance on held-out data
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=1); m=M[best].fit(Xtr,ytr)
pi=permutation_importance(m,Xte,yte,scoring='roc_auc',n_repeats=20,random_state=0); imp=pd.Series(pi.importances_mean,index=X.columns).sort_values(ascending=False)*1; print(imp.round(3))
for n,x in dict(scored=S,tier_summary=tier,capture_curve=cap,feature_importance=imp.round(4).rename('auc_drop').reset_index().rename(columns={'index':'feature'})).items(): x.to_csv(os.path.join(HERE,'data',n+'.csv'),index=False)
# charts
fig,ax=plt.subplots(figsize=(8.5,4.8)); ax.bar(tier.risk_tier.str[2:],tier.prevalence_pct,color=[theme.RED,theme.AMBER,theme.SKY,theme.GREY]); ax.axhline(prev*100,color=theme.NAVY,ls='--'); ax.text(3.45,prev*100+1.5,f"Average {prev:.0%}",ha='right',color=theme.NAVY)
[ax.text(i,v+1.5,f"{v:.0f}%",ha='center') for i,v in enumerate(tier.prevalence_pct)]; ax.set_ylabel("Patients with diabetes (%)")
theme.titled(fig,f"The top risk tier has {top.prevalence_pct:.0f}% diabetes prevalence, {lift:.1f}x the population average","Diabetes prevalence by model risk tier (equal-sized quartiles)",SRC); theme.save(fig,os.path.join(HERE,'charts','01_risk_tiers.png'))
fig,ax=plt.subplots(figsize=(8.5,4.8)); ax.plot(cap.pct_covered,cap.cases_reached_pct,color=theme.BLUE,lw=2.6,marker='o'); ax.plot([0,100],[0,100],color=theme.GREY,ls='--'); ax.set_xlabel("Share of patients contacted (highest risk first, %)"); ax.set_ylabel("Share of diabetic cases reached (%)")
theme.titled(fig,f"Contacting the top 30% of patients by risk reaches {c30:.0f}% of diabetic cases","Outreach capture curve versus random contact (dashed)",SRC); theme.save(fig,os.path.join(HERE,'charts','02_capture_curve.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); ii=imp[::-1]; ax.barh(ii.index,ii.values,color=theme.NAVY); ax.set_xlabel("Drop in AUC when the measurement is shuffled")
theme.titled(fig,f"{imp.index[0].replace('_',' ').title()} is the dominant driver of predicted risk","Permutation importance on held-out patients",SRC); theme.save(fig,os.path.join(HERE,'charts','03_drivers.png'))
# dashboard
f1=go.Figure(go.Bar(x=tier.risk_tier,y=tier.prevalence_pct,marker_color=[theme.RED,theme.AMBER,theme.SKY,theme.GREY])); f1.update_yaxes(title="Prevalence %")
f2=go.Figure([go.Scatter(x=cap.pct_covered,y=cap.cases_reached_pct,name='Model targeting',line=dict(color=theme.BLUE)),go.Scatter(x=[0,100],y=[0,100],name='Random',line=dict(dash='dash',color=theme.GREY))]); f2.update_xaxes(title="% contacted"); f2.update_yaxes(title="% of cases reached")
f3=go.Figure(go.Bar(x=imp.values[::-1],y=list(imp.index[::-1]),orientation='h',marker_color=theme.NAVY))
dash.page(os.path.join(HERE,'dashboard.html'),"Diabetes Risk Stratification: Where to Focus Outreach",f"Calling the top 30% by predicted risk reaches {c30:.0f}% of diabetic patients. The highest tier has {top.prevalence_pct:.0f}% prevalence.",
 [("Model AUC (CV)",f"{auc[best]:.2f}",best),("Top-tier prevalence",f"{top.prevalence_pct:.0f}%",f"{lift:.1f}x average"),("Cases reached at 30% contact",f"{c30:.0f}%","vs 30% random"),("Patients scored",f"{len(S)}","")],
 [("Prevalence by risk tier",f1,1),("Outreach capture curve",f2,1),("What drives risk",f3,1)],
 ["Prioritise care-management outreach by risk tier, starting with the top tier.","Screen first on glucose and BMI, the strongest and cheapest signals.","Validate on the health system's own population before deployment."],SRC)
n=len(S); r=n+1; cols=['patient_id','glucose','bmi','age','diabetic','prob','risk_tier']
xl.build(os.path.join(HERE,'excel','P06_Executive_Dashboard.xlsx'),"Diabetes risk stratification","Formula-driven KPIs over 768 scored patients.",
 [("Patients",f"=COUNTA(Data!A2:A{r})","0"),("Diabetic cases",f"=SUM(Data!E2:E{r})","0"),("Prevalence",f"=SUM(Data!E2:E{r})/COUNTA(Data!A2:A{r})","0.0%"),("Top-tier prevalence",f'=SUMIFS(Data!E2:E{r},Data!G2:G{r},"1 Very high")/COUNTIFS(Data!G2:G{r},"1 Very high")',"0.0%"),("Average risk score",f"=AVERAGE(Data!F2:F{r})","0.00")],
 {"Data":S[cols].fillna(''),"Tier_summary":tier,"Capture_curve":cap},
 [dict(table="Tier_summary",type="bar",cat="risk_tier",vals=["prevalence_pct"],title="Prevalence by risk tier (%)",anchor="B10",w=560,h=320),dict(table="Capture_curve",type="line",cat="pct_covered",vals=["cases_reached_pct"],title="Cases reached vs % contacted",anchor="J10",w=520,h=320)],
 ["Target outreach by tier.","Screen on glucose and BMI.","Validate locally."],SRC)
xl.pivot_workbook(os.path.join(HERE,'excel','P06_Pivot_Analysis.xlsx'),S[['risk_tier','diabetic','prob','age','bmi']],[
  dict(name="Patients by risk tier",rows=["risk_tier"],cols=[],data=[("diabetic","count")],row=0,col=0),
  dict(name="Diabetic cases by risk tier",rows=["risk_tier"],cols=[],data=[("diabetic","sum")],row=10,col=0),
  dict(name="Average BMI by risk tier",rows=["risk_tier"],cols=[],data=[("bmi","avg")],row=20,col=0)])
readme.write(os.path.join(HERE,'README.md'),"Diabetes risk stratification: where to focus outreach",
 f"**A cross-validated model (AUC {auc[best]:.2f}) lets a care team reach {c30:.0f}% of diabetic patients by contacting the top 30% by risk, versus 30% with random contact.**",
 [f"**The top risk tier has {top.prevalence_pct:.0f}% prevalence**, {lift:.1f}x the {prev:.0%} average; the bottom tier has {tier.prevalence_pct.iloc[-1]:.0f}%.",
  f"**A single measurement already ranks well:** glucose alone gives AUC {gl:.2f}; the model adds a little ({auc[best]:.2f}).",
  f"**{imp.index[0].replace('_',' ').title()} is the main driver**, followed by {imp.index[1].replace('_',' ')} and {imp.index[2].replace('_',' ')} (permutation importance on held-out patients).",
  f"**Data quality matters:** several fields record 0 for missing (insulin missing for {int((d.insulin.isna()).sum())} of {len(d)} patients), handled as missing."],
 ["Prioritise outreach by risk tier.","Screen first on glucose and BMI.","Validate on the health system's own population before deployment."],
 "1. Treat impossible zeros as missing.\n2. Score patients with 5-fold cross-validation (logistic regression vs gradient boosting).\n3. Group by predicted risk into four tiers and compute targeting value with SQL (DuckDB).\n4. Explain drivers with permutation importance (see `ML_EXPLAINED.md`).",
 SRC,[("analysis.py","Pipeline"),("queries.sql","SQL summaries"),("ML_EXPLAINED.md","Plain-English guide + interview Q&A"),("dashboard.html","Interactive dashboard"),("charts/","Three charts"),("excel/","Formula dashboard + native PivotTables"),("data/","Outputs")],
 "pip install pandas scikit-learn matplotlib plotly xlsxwriter duckdb\npython analysis.py",
 caveat="768 women of Pima Indian heritage; results do not transfer to other populations without validation. Research dataset, not a clinical tool.")
print("DONE")
