"""Oraliq nazorat (2-topshiriq): US Regional Sales Data tahlili.
Ishga tushirish:  python oraliq2_tahlil.py <sales_clean.csv> <US_Regional_Sales_Data.csv>
Natija: results.json, weekly.csv, ts_forecasts.csv va 1-4 rasmlar (joriy papkaga yoziladi).
Talab: pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib (random_state=0 hamma joyda).
"""
import sys
CLEAN = sys.argv[1] if len(sys.argv) > 1 else "data/sales_clean.csv"
RAW = sys.argv[2] if len(sys.argv) > 2 else "data/US_Regional_Sales_Data.csv"
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix, silhouette_score, davies_bouldin_score, r2_score)
from sklearn.cluster import KMeans, AgglomerativeClustering
R={}
P=CLEAN
d=pd.read_csv(P,parse_dates=["order_date","ship_date","delivery_date","procured_date","order_month"])
raw=pd.read_csv(RAW)
R["n_rows"]=len(d); R["n_cust"]=int(d.customer_id.nunique()); R["n_prod"]=int(d.product_id.nunique())
R["date_min"]=str(d.order_date.min().date()); R["date_max"]=str(d.order_date.max().date())
R["missing"]=int(raw.isna().sum().sum()); R["dup_rows"]=int(raw.duplicated().sum()); R["dup_orderno"]=int(raw.OrderNumber.duplicated().sum())
R["outliers_iqr"]=int(d.is_outlier.sum()); R["outliers_pct"]=float(d.is_outlier.mean())
R["orders_per_customer"]=d.groupby("customer_id").size().describe().round(1).to_dict()
# check consistency of revenue
R["revenue_check_maxabs"]=float((d.revenue-d.order_quantity*d.unit_price*(1-d.discount_applied)).abs().max())

# ---------- tavsifiy ----------
def desc(s):
    return dict(mean=s.mean(),median=s.median(),std=s.std(),cv=s.std()/s.mean(),skew=s.skew(),min=s.min(),max=s.max())
R["desc"]={c:desc(d[c]) for c in ["revenue","order_quantity","discount_applied","margin","lead_time_days","unit_price"]}
R["mode_channel"]=d.sales_channel.mode()[0]; R["mode_discount"]=float(d.discount_applied.mode()[0])
R["channel_share"]=d.sales_channel.value_counts(normalize=True).round(3).to_dict()
cols=["revenue","order_quantity","discount_applied","margin","lead_time_days","unit_price"]
R["corr_pearson"]=d[cols].corr().round(3).to_dict(); R["corr_spearman"]=d[cols].corr(method="spearman").round(3).to_dict()

# ---------- H1: chegirma ----------
rho,p=stats.spearmanr(d.discount_applied,d.order_quantity); R["h1_qty_spearman"]=(float(rho),float(p))
groups=[g.order_quantity.values for _,g in d.groupby("discount_applied")]
kw=stats.kruskal(*groups); R["h1_qty_kruskal"]=(float(kw.statistic),float(kw.pvalue))
rho2,p2=stats.spearmanr(d.discount_applied,d.margin); R["h1_margin_spearman"]=(float(rho2),float(p2))
m1=smf.ols("margin ~ discount_applied + C(sales_channel)",data=d).fit()
R["h1_ols_margin"]=dict(coef=float(m1.params["discount_applied"]),ci=[float(x) for x in m1.conf_int().loc["discount_applied"]],r2=float(m1.rsquared),p=float(m1.pvalues["discount_applied"]))
m2=smf.ols("order_quantity ~ discount_applied + C(sales_channel)",data=d).fit()
R["h1_ols_qty"]=dict(coef=float(m2.params["discount_applied"]),ci=[float(x) for x in m2.conf_int().loc["discount_applied"]],r2=float(m2.rsquared),p=float(m2.pvalues["discount_applied"]))
bydisc=d.groupby("discount_applied").agg(orders=("revenue","size"),qty=("order_quantity","mean"),margin=("margin","mean"),revenue=("revenue","sum"),profit=("profit","sum"))
bydisc["profit_share"]=bydisc.profit/bydisc.profit.sum(); bydisc["order_share"]=bydisc.orders/bydisc.orders.sum()
R["by_discount"]=bydisc.round(4).reset_index().to_dict("records")
R["neg_margin_orders"]=int((d.margin<0).sum()); R["neg_margin_disc"]=sorted(d[d.margin<0].discount_applied.unique().tolist())
R["total_profit"]=float(d.profit.sum()); R["total_revenue"]=float(d.revenue.sum())
# what-if: cheklov 20%
cap=0.20; hi=d[d.discount_applied>cap]
gain=float((hi.order_quantity*hi.unit_price*(hi.discount_applied-cap)).sum())
R["whatif_cap20"]=dict(orders=int(len(hi)),share=float(len(hi)/len(d)),gain=gain,gain_pct=gain/R["total_profit"],profit_share_hi=float(hi.profit.sum()/d.profit.sum()))
# kanal bo'yicha
R["by_channel"]=d.groupby("sales_channel").agg(orders=("revenue","size"),rev_median=("revenue","median"),margin=("margin","mean"),disc=("discount_applied","mean"),lead=("lead_time_days","mean")).round(3).reset_index().to_dict("records")
kwc=stats.kruskal(*[g.revenue.values for _,g in d.groupby("sales_channel")]); R["channel_rev_kruskal"]=(float(kwc.statistic),float(kwc.pvalue))
kwm=stats.kruskal(*[g.margin.values for _,g in d.groupby("sales_channel")]); R["channel_margin_kruskal"]=(float(kwm.statistic),float(kwm.pvalue))

# ---------- Vaqt qatori ----------
wk=d.set_index("order_date").revenue.resample("W-SUN").sum()
wk=wk[(wk.index>="2018-06-10")&(wk.index<="2020-12-27")]   # to'liq haftalar (dush-yak)
R["weeks"]=len(wk); 
adf=adfuller(wk,autolag="AIC"); R["adf"]=(float(adf[0]),float(adf[1]))
kp=kpss(wk,regression="c",nlags="auto"); R["kpss"]=(float(kp[0]),float(kp[1]))
t=np.arange(len(wk)); lr=stats.linregress(t,wk.values); R["trend"]=dict(slope=float(lr.slope),p=float(lr.pvalue),rel_per_year=float(lr.slope*52/wk.mean()))
# oylik mavsumiylik
mo=d[~d.partial_month].groupby("order_month").revenue.sum()
mo_by=[g.values for _,g in mo.groupby(mo.index.month)]
R["season_month_kruskal"]=tuple(float(x) for x in stats.kruskal(*mo_by)); R["monthly_cv"]=float(mo.std()/mo.mean()); R["monthly_min_max"]=(float(mo.min()),float(mo.max()),float(mo.mean()))
wk_by=[g.values for _,g in wk.groupby(wk.index.month)]; R["season_weekly_month_kruskal"]=tuple(float(x) for x in stats.kruskal(*wk_by))
dow=d.groupby(d.order_date.dt.dayofweek).size(); R["dow_orders"]=dow.to_dict()
dd=d.groupby("order_date").revenue.sum(); dd=dd[(dd.index>="2018-06-04")&(dd.index<="2020-12-27")]
R["dow_kruskal"]=tuple(float(x) for x in stats.kruskal(*[g.values for _,g in dd.groupby(dd.index.dayofweek)]))
ac=acf(wk,nlags=52,fft=True); R["acf"]={k:float(ac[k]) for k in (1,2,4,13,26,52)}; R["acf_ci"]=float(1.96/np.sqrt(len(wk)))
stl=STL(wk,period=52,robust=True).fit(); 
R["stl_seasonal_strength"]=float(max(0,1-stl.resid.var()/(stl.seasonal+stl.resid).var())); R["stl_trend_strength"]=float(max(0,1-stl.resid.var()/(stl.trend+stl.resid).var()))
split=int(len(wk)*0.8); tr,te=wk.iloc[:split],wk.iloc[split:]; R["split"]=dict(train=len(tr),test=len(te),train_end=str(tr.index[-1].date()),test_start=str(te.index[0].date()))
def metrics(y,f): 
    y=np.asarray(y);f=np.asarray(f); return dict(MAE=float(mean_absolute_error(y,f)),RMSE=float(np.sqrt(mean_squared_error(y,f))),WAPE=float(np.abs(y-f).sum()/np.abs(y).sum()))
def cal(idx,t0):
    X=pd.DataFrame({"t":(np.arange(len(idx))+t0)},index=idx)
    X["woy"]=idx.isocalendar().week.values.astype(int); X["month"]=idx.month
    return X
def fc_all(train,h,t_start):
    out={}
    out["O'rtacha (train)"]=np.full(h,train.mean())
    out["Naive (oxirgi hafta)"]=np.full(h,train.iloc[-1])
    out["Seasonal naive (52 hafta)"]=train.iloc[-52:].values[:h] if h<=52 else None
    # ARIMA AIC grid
    best=None
    for p in range(3):
        for q in range(3):
            for dd_ in (0,1):
                try:
                    mdl=ARIMA(train,order=(p,dd_,q)).fit()
                    if best is None or mdl.aic<best[0]: best=(mdl.aic,(p,dd_,q),mdl)
                except Exception: pass
    out["ARIMA"]=np.asarray(best[2].forecast(h)); out["_arima_order"]=best[1]
    idx=pd.date_range(train.index[-1]+pd.Timedelta(weeks=1),periods=h,freq="W-SUN")
    Xtr=cal(train.index,0); Xte=cal(idx,len(train))
    Ztr=pd.concat([Xtr[["t"]],pd.get_dummies(Xtr.month,prefix="m",drop_first=True,dtype=float)],axis=1)
    Zte=pd.concat([Xte[["t"]],pd.get_dummies(Xte.month,prefix="m",drop_first=True,dtype=float)],axis=1).reindex(columns=Ztr.columns,fill_value=0.0)
    out["Chiziqli regressiya (trend+oy)"]=LinearRegression().fit(Ztr,train.values).predict(Zte)
    rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=5,random_state=0).fit(Xtr[["t","woy"]],train.values)
    out["Random Forest (trend+hafta)"]=rf.predict(Xte[["t","woy"]])
    return out,idx
fc,idx=fc_all(tr,len(te),0)
R["arima_order"]=list(fc.pop("_arima_order"))
res={k:metrics(te.values,v) for k,v in fc.items()}
R["ts_test"]=res
arima_fit=ARIMA(tr,order=tuple(R["arima_order"])).fit(); lb=acorr_ljungbox(arima_fit.resid,lags=[10],return_df=True); R["arima_ljung_p"]=float(lb.lb_pvalue.iloc[0])
# rolling origin: 5 fold x 13 hafta
folds=[]; 
for k in range(5):
    end=len(wk)-13*(5-k); trk=wk.iloc[:end]; tek=wk.iloc[end:end+13]
    f,_=fc_all(trk,13,0); f.pop("_arima_order"); 
    if f["Seasonal naive (52 hafta)"] is None or len(trk)<52: continue
    folds.append({m:metrics(tek.values,v)["MAE"] for m,v in f.items()})
roll=pd.DataFrame(folds); R["ts_roll_mae_mean"]=roll.mean().round(1).to_dict(); R["ts_roll_mae_std"]=roll.std().round(1).to_dict(); R["roll_folds"]=len(roll)
wk.to_csv("weekly.csv"); pd.DataFrame(fc,index=idx).assign(actual=te.values).to_csv("ts_forecasts.csv")
json.dump(res,open("ts_res.json","w"))

# ---------- Takroriy xarid mumkinmi? ----------
cm=d.assign(m=d.order_date.dt.to_period("M")).groupby(["customer_id","m"]).size().unstack(fill_value=0)
cm=cm.iloc[:,1:-1]
R["cust_month_zero_share"]=float((cm==0).mean().mean()); R["cust_months"]=cm.shape[1]
# ---------- Klassifikatsiya: kech yetkazib berish ----------
thr=float(d.lead_time_days.quantile(0.75)); R["late_threshold"]=thr
dd2=d.copy(); dd2["late"]=(dd2.lead_time_days>thr).astype(int)
dd2["month"]=dd2.order_date.dt.month; dd2["weekday_n"]=dd2.order_date.dt.dayofweek
cat=["sales_channel","warehouse_code","product_id","sales_team_id"]; num=["order_quantity","discount_applied","unit_price","month","weekday_n"]
dd2[cat]=dd2[cat].astype(str)
trn=dd2[dd2.order_date<"2020-01-01"]; tst=dd2[dd2.order_date>="2020-01-01"]
R["cls_split"]=dict(train=len(trn),test=len(tst),base_rate_train=float(trn.late.mean()),base_rate_test=float(tst.late.mean()))
pre=ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat),("n",StandardScaler(),num)])
models={"Dummy (taqsimot bo'yicha)":DummyClassifier(strategy="prior"),
 "Logistik regressiya":LogisticRegression(max_iter=1000,class_weight="balanced"),
 "Qaror daraxti":DecisionTreeClassifier(max_depth=4,min_samples_leaf=50,class_weight="balanced",random_state=0),
 "Random Forest":RandomForestClassifier(n_estimators=300,min_samples_leaf=20,class_weight="balanced",random_state=0,n_jobs=2),
 "Gradient Boosting":HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=200,class_weight="balanced",random_state=0)}
cls={}; cms={}
for n,m in models.items():
    pipe=Pipeline([("p",pre),("m",m)]).fit(trn[cat+num],trn.late)
    pr=pipe.predict_proba(tst[cat+num])[:,1]; 
    pred=(pr>=0.5).astype(int) if not n.startswith("Dummy") else pipe.predict(tst[cat+num])
    cls[n]=dict(precision=float(precision_score(tst.late,pred,zero_division=0)),recall=float(recall_score(tst.late,pred)),f1=float(f1_score(tst.late,pred)),
        pr_auc=float(average_precision_score(tst.late,pr)),roc_auc=float(roc_auc_score(tst.late,pr)) if n!="Dummy (taqsimot bo'yicha)" else 0.5)
    cms[n]=confusion_matrix(tst.late,pred).tolist()
R["cls"]=cls; R["cls_cm"]=cms
# lead_time bog'liqlik (kanal, ombor)
R["lead_by_channel_kw_p"]=float(stats.kruskal(*[g.lead_time_days.values for _,g in d.groupby("sales_channel")]).pvalue)
R["lead_by_wh_kw_p"]=float(stats.kruskal(*[g.lead_time_days.values for _,g in d.groupby("warehouse_code")]).pvalue)
R["lead_ship_corr"]=float(d[["lead_time_days","ship_days"]].corr().iloc[0,1])
# ---------- Klasterlash ----------
def clus(F,name):
    X=StandardScaler().fit_transform(np.log1p(F) if (F>=0).all().all() else F)
    rows=[]
    for k in range(2,7):
        km=KMeans(n_clusters=k,n_init=20,random_state=0).fit(X); ag=AgglomerativeClustering(n_clusters=k,linkage="ward").fit(X)
        rows.append(dict(k=k,km_sil=float(silhouette_score(X,km.labels_)),km_db=float(davies_bouldin_score(X,km.labels_)),ag_sil=float(silhouette_score(X,ag.labels_)),ag_db=float(davies_bouldin_score(X,ag.labels_)),inertia=float(km.inertia_)))
    return rows
cu=d.groupby("customer_id").agg(orders=("revenue","size"),revenue=("revenue","sum"),avg_discount=("discount_applied","mean"),avg_margin=("margin","mean"),online_share=("sales_channel",lambda s:(s=="Online").mean()),avg_lead=("lead_time_days","mean"))
cu["recency_days"]=(d.order_date.max()-d.groupby("customer_id").order_date.max()).dt.days
R["cust_feats"]=cu.describe().loc[["mean","std","min","max"]].round(3).to_dict()
cu_f=cu[["recency_days","orders","revenue","avg_discount","avg_margin","online_share"]].copy(); cu_f["recency_days"]+=1
R["clus_cust"]=clus(cu_f,"cust")
pr_=d.groupby("product_id").agg(orders=("revenue","size"),revenue=("revenue","sum"),avg_price=("unit_price","mean"),avg_margin=("margin","mean"),avg_discount=("discount_applied","mean"),avg_qty=("order_quantity","mean"))
R["clus_prod"]=clus(pr_,"prod")
R["prod_feats_corr_price_margin"]=float(pr_[["avg_price","avg_margin"]].corr().iloc[0,1])
# eng yaxshi k bo'yicha mahsulot klasterlari
bp=max(R["clus_prod"],key=lambda r:r["km_sil"]); kbest=bp["k"]; Xp=StandardScaler().fit_transform(np.log1p(pr_)); lab=KMeans(n_clusters=kbest,n_init=20,random_state=0).fit_predict(Xp)
pr_["cluster"]=lab; R["prod_best_k"]=kbest; R["prod_cluster_profile"]=pr_.groupby("cluster").agg(n=("orders","size"),revenue=("revenue","sum"),avg_price=("avg_price","mean"),avg_margin=("avg_margin","mean"),avg_discount=("avg_discount","mean")).round(3).reset_index().to_dict("records")
# mijozlar: eng yaxshi k
bc=max(R["clus_cust"],key=lambda r:r["km_sil"]); R["cust_best_k"]=bc["k"]
# xavfsizlik zaxirasi misoli (haftalik xato)
best_name=min(res,key=lambda k:res[k]["MAE"]); R["best_ts"]=best_name
json.dump(R,open("results.json","w"),indent=1,default=lambda o:o.item() if hasattr(o,"item") else str(o))
print("results.json saqlandi")


# ================= Rasmlar =================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
C1,C2,C3,C4="#2F5D8A","#D9822B","#4C9F70","#8A8F98"
R=json.load(open("results.json"))
d=pd.read_csv(CLEAN,parse_dates=["order_date"])

# ---- 1-rasm sxema
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,52); ax.axis("off")
def box(x,y,w,h,t,fc,ec,fs=8.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=1.2)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,linespacing=1.25)
def arr(x1,y1,x2,y2,c=C1): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,color=c,lw=1.2))
xs=[2,27,52,77]
for t,x in zip(["1. Biznes\nmuammo","2. Savol va\ngipotezalar","3. Ma'lumot\nyig'ish","4. Tozalash va\ntavsif (EDA)"],xs): box(x,38,21,11,t,"#EAF1F8",C1)
for x in xs[:-1]: arr(x+21.6,43.5,x+25.4,43.5)
box(2,16,28,14,"5a. Regressiya / vaqt qatori\n(haftalik daromad)\nbaza: o'rtacha, naive","#FDF1E3",C2)
box(36,16,28,14,"5b. Klassifikatsiya\n(kech yetkazib berish)\nbaza: logistik regressiya","#FDF1E3",C2)
box(70,16,28,14,"5c. Klasterlash\n(mijoz va mahsulot\nsegmentlari)","#FDF1E3",C2)
ax.plot([87.5,87.5],[37.6,33.2],c=C1,lw=1.2); ax.plot([16,87.5],[33.2,33.2],c=C1,lw=1.2)
for x in (16,50,84): arr(x,33.2,x,30.6)
box(2,2,44,9,"6. Baholash: MAE/RMSE, F1/PR-AUC, silhouette\nbo'lish: vaqt bo'yicha, leakage nazorati","#EAF5EE",C3)
box(54,2,44,9,"7. Biznes tavsiyalar + cheklovlar\n(qayta tekshirish shartlari bilan)","#EAF5EE",C3)
for x in (16,50,84): ax.plot([x,x],[16,13.5],c=C1,lw=1.2)
ax.plot([16,84],[13.5,13.5],c=C1,lw=1.2); arr(24,13.5,24,11.6); arr(46.6,6.5,53.4,6.5)
ax.set_xlim(0,100); fig.tight_layout(pad=0.3); fig.savefig("fig1_schema.png",dpi=200); plt.close()

# ---- 2-rasm: EDA
fig,axs=plt.subplots(1,3,figsize=(7.6,2.8))
ax=axs[0]; ax.hist(d.revenue/1000,bins=40,color=C1,alpha=.85)
ax.axvline(d.revenue.mean()/1000,c=C2,lw=1.6,label=f"o'rtacha {d.revenue.mean()/1000:.1f}"); ax.axvline(d.revenue.median()/1000,c=C3,lw=1.6,ls="--",label=f"mediana {d.revenue.median()/1000:.1f}")
ax.set_title("(a) Buyurtma tushumi taqsimoti",fontsize=8.5); ax.set_xlabel("ming $"); ax.set_ylabel("buyurtmalar soni"); ax.legend(frameon=False,fontsize=7)
ax=axs[1]; g=d.groupby("discount_applied").agg(m=("margin","mean"),q=("order_quantity","mean"),n=("margin","size"))
x=np.arange(len(g)); ax.bar(x,g.m*100,color=C1,alpha=.9); ax.axhline(0,c="black",lw=.6)
ax.set_xticks(x); ax.set_xticklabels([f"{v*100:g}" for v in g.index],fontsize=7); ax.set_xlabel("chegirma, %"); ax.set_ylabel("o'rtacha marja, %",color=C1)
ax2=ax.twinx(); ax2.plot(x,g.q,c=C2,marker="o",lw=1.6); ax2.set_ylim(0,6); ax2.set_ylabel("o'rt. miqdor, dona",color=C2); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
ax.set_title("(b) Chegirma: marja va miqdor",fontsize=8.5)
ax=axs[2]; cols=["revenue","order_quantity","discount_applied","margin","lead_time_days","unit_price"]; nm=["tushum","miqdor","chegirma","marja","yetkazish\nmuddati","narx"]
M=d[cols].corr(method="spearman").values; im=ax.imshow(M,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(nm,fontsize=6,rotation=45,ha="right"); ax.set_yticklabels(nm,fontsize=6)
for i in range(6):
    for j in range(6): ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=5.5,color="white" if abs(M[i,j])>.55 else "black")
ax.set_title("(c) Spearman korrelyatsiyasi",fontsize=8.5)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(pad=0.6); fig.savefig("fig2_eda.png",dpi=200); plt.close()

# ---- 3-rasm: vaqt qatori
wk=pd.read_csv("weekly.csv",index_col=0,parse_dates=True).iloc[:,0]; f=pd.read_csv("ts_forecasts.csv",index_col=0,parse_dates=True)
cut=R["split"]["train"]
fig,ax=plt.subplots(figsize=(7.2,2.9))
ax.plot(wk.index[:cut],wk.values[:cut]/1000,c=C1,lw=1.2,label="o'qitish (train)")
ax.plot(wk.index[cut-1:],wk.values[cut-1:]/1000,c=C2,lw=1.2,label="sinov (test): haqiqiy")
ax.plot(f.index,f["ARIMA"]/1000,c=C3,lw=1.6,ls="--",label="ARIMA(0,1,2) bashorati")
ax.plot(f.index,f["Seasonal naive (52 hafta)"]/1000,c=C4,lw=1.2,ls=":",label="seasonal naive (52 hafta)")
ax.axhline(wk.iloc[:cut].mean()/1000,c="black",lw=.7,ls="-.",alpha=.6,label="train o'rtachasi")
ax.axvline(wk.index[cut-1]+pd.Timedelta(days=3),c="black",lw=.8)
ax.set_ylabel("haftalik tushum, ming $"); ax.set_xlabel("hafta"); ax.legend(frameon=False,fontsize=7,ncol=2,loc="upper left")
ax.set_ylim(150,1050); fig.tight_layout(pad=0.4); fig.savefig("fig3_ts.png",dpi=200); plt.close()

# ---- 4-rasm: modellar solishtirish
fig,axs=plt.subplots(1,2,figsize=(7.4,2.7),gridspec_kw={"width_ratios":[1.25,1]})
ax=axs[0]; names=list(R["ts_test"].keys()); short=["O'rtacha","Naive","Seasonal\nnaive","ARIMA","Chiziqli\nregr.","Random\nForest"]
te=[R["ts_test"][n]["MAE"]/1000 for n in names]; ro=[R["ts_roll_mae_mean"][n]/1000 for n in names]; x=np.arange(len(names)); w=.38
ax.bar(x-w/2,te,w,color=C1,label="sinov (27 hafta)"); ax.bar(x+w/2,ro,w,color=C2,label="5 marta siljitib tekshirish")
ax.set_xticks(x); ax.set_xticklabels(short,fontsize=7); ax.set_ylabel("MAE, ming $"); ax.set_ylim(0,120); ax.legend(frameon=False,fontsize=7,loc="upper left",ncol=2)
for i,v in enumerate(te): ax.text(i-w/2,v+1.5,f"{v:.0f}",ha="center",fontsize=6.5)
ax.set_title("(a) Haftalik tushum bashorati",fontsize=8.5)
ax=axs[1]; cn=["Logistik\nregr.","Qaror\ndaraxti","Random\nForest","Gradient\nBoosting"]; ks=["Logistik regressiya","Qaror daraxti","Random Forest","Gradient Boosting"]
auc=[R["cls"][k]["roc_auc"] for k in ks]; ax.bar(range(4),auc,color=C1); ax.axhline(0.5,c="red",lw=1,ls="--"); ax.text(3.45,0.505,"tasodifiy (0.5)",color="red",fontsize=7,ha="right",va="bottom")
for i,v in enumerate(auc): ax.text(i,v/2,f"{v:.2f}",ha="center",color="white",fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(cn,fontsize=7); ax.set_ylim(0,1); ax.set_ylabel("ROC-AUC (test 2020)"); ax.set_title("(b) Kech yetkazishni bashorat qilish",fontsize=8.5)
fig.tight_layout(pad=0.6); fig.savefig("fig4_models.png",dpi=200); plt.close()
