"""Leakage-safe, one-day-ahead energy experiment. Run from repository root."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path('tmp/matplotlib').resolve()))
import json, time, hashlib, platform, importlib.metadata as md
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import holidays
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
import joblib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'; TABLE=OUT/'tables'; FIG=OUT/'figures'
for p in [TABLE,FIG]: p.mkdir(parents=True,exist_ok=True)
SOURCE='https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip'
INDOOR=['T1','T2','T3','T4','T5','T7','T8','T9']
RAW_COLUMNS=['Appliances','lights']+[c for i in range(1,10) for c in [f'T{i}',f'RH_{i}']]+['T_out','Press_mm_hg','RH_out','Windspeed','Visibility','Tdewpoint','rv1','rv2']

def aggregate(raw):
    r=raw.copy(); r['date']=pd.to_datetime(r['date']); r=r.sort_values('date').set_index('date')
    if r.index.duplicated().any(): raise ValueError('Duplicate timestamps: manual inspection required')
    if not (r.index.second==0).all() or not (r.index.minute%10==0).all(): raise ValueError('Off-grid timestamps')
    if set(RAW_COLUMNS)-set(r): raise ValueError('Schema mismatch')
    d=pd.DataFrame(index=pd.date_range(r.index.min().normalize(),r.index.max().normalize(),freq='D'))
    d['measurement_count']=r.resample('D').size(); d['expected_count']=144
    d['coverage']=d.measurement_count/144
    d['energy_valid_count']=r.Appliances.resample('D').count()
    d['observed_energy_kwh']=r.Appliances.resample('D').sum(min_count=1)/1000
    d['daily_energy_kwh']=d.observed_energy_kwh.where((d.coverage==1)&(d.energy_valid_count==144))
    for source,prefix in [('T_out','out_temp'),('T1','indoor_temp')]:
        g=r[source].resample('D'); d[prefix+'_mean']=g.mean(); d[prefix+'_min']=g.min(); d[prefix+'_max']=g.max(); d[prefix+'_range']=g.max()-g.min()
    d['indoor_temp_mean']=r[INDOOR].mean(axis=1).resample('D').mean()
    d['indoor_temp_min']=r[INDOOR].min(axis=1).resample('D').min()
    d['indoor_temp_max']=r[INDOOR].max(axis=1).resample('D').max()
    d['indoor_temp_range']=d.indoor_temp_max-d.indoor_temp_min
    for col in ['RH_out','RH_1']:
        d[col+'_mean']=r[col].resample('D').mean(); d[col+'_std']=r[col].resample('D').std()
    for col in ['Press_mm_hg','Windspeed','Visibility','Tdewpoint']:
        d[col+'_mean']=r[col].resample('D').mean()
    d['temp_gap']=d.indoor_temp_mean-d.out_temp_mean
    d['lights_kwh']=r.lights.resample('D').sum(min_count=1)/1000
    # Never use partial-day predictors as full-day aggregates.
    environmental=[c for c in d if c not in ['measurement_count','expected_count','coverage','energy_valid_count','observed_energy_kwh','daily_energy_kwh']]
    d.loc[d.coverage.ne(1),environmental]=np.nan
    d.index.name='date'
    return r,d,environmental

def features(d,environmental):
    x=pd.DataFrame(index=d.index)
    x['day_of_week']=x.index.day_of_week; x['weekend']=(x.index.day_of_week>=5).astype(int); x['month']=x.index.month
    be=holidays.BE(years=sorted(set(x.index.year)))
    x['holiday_be']=[int(t.date() in be) for t in x.index]
    y=d.daily_energy_kwh
    x['lag_1']=y.shift(1); x['lag_7']=y.shift(7)
    past=y.shift(1)
    x['rolling_3_mean']=past.rolling(3).mean()
    for stat in ['mean','std','max']: x['rolling_7_'+stat]=getattr(past.rolling(7),stat)()
    for c in environmental: x[c+'_lag1']=d[c].shift(1)
    return x

def metrics(y,p,high):
    y=np.asarray(y); p=np.asarray(p); err=p-y; mask=y>=high
    return {'MAE_kwh':float(mean_absolute_error(y,p)), 'RMSE_kwh':float(np.sqrt(mean_squared_error(y,p))), 'WAPE_pct':float(100*np.abs(err).sum()/np.abs(y).sum()), 'bias_kwh':float(err.mean()), 'high_MAE_kwh':float(np.abs(err[mask]).mean()) if mask.any() else None, 'high_bias_kwh':float(err[mask].mean()) if mask.any() else None}

def plot(name,title,xlabel,ylabel,draw):
    fig,ax=plt.subplots(figsize=(9,3.8)); draw(ax); ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.18); fig.tight_layout(); fig.savefig(FIG/(name+'.png'),dpi=160); plt.close(fig)

def run(reuse_final_test=False):
    rawpath=ROOT/'data/raw/energydata_complete.csv'; raw=pd.read_csv(rawpath)
    r,d,env=aggregate(raw); x=features(d,env); y=d.daily_energy_kwh
    valid=y.notna()&x[['lag_1','lag_7','rolling_7_mean','rolling_7_std','rolling_7_max']].notna().all(axis=1)
    x=x.loc[valid]; y=y.loc[valid]; assert len(d.dropna(subset=['daily_energy_kwh']))>=90
    n=len(x); a=int(n*.67); b=a+int(n*.165)
    tr=x.index[:a]; va=x.index[a:b]; te=x.index[b:]
    assert max(tr)<min(va)<min(te)
    q25,q75=y.loc[tr].quantile([.25,.75]); high=float(q75)
    basic=[c for c in x if not c.endswith('_lag1')]
    weather=[c for c in x if c.endswith('_lag1') and c!='lights_kwh_lag1']
    sets={'history':basic,'history_weather':basic+weather,'full':list(x)}
    rows=[]; fitted={}; valpred={}
    def record(name,family,fs,params,model=None,baseline=None):
        t=time.perf_counter()
        if model is not None:
            model.fit(x.loc[tr,sets[fs]],y.loc[tr]); p=model.predict(x.loc[va,sets[fs]])
        else: p=x.loc[va,baseline].to_numpy()
        elapsed=time.perf_counter()-t
        m=metrics(y.loc[va],p,high)
        rows.append(dict(name=name,family=family,feature_set=fs,parameters=json.dumps(params),train_seconds=elapsed,**m))
        fitted[name]=(model,fs,baseline); valpred[name]=np.asarray(p)
    record('Naive_lag1','Naive','history',{},baseline='lag_1'); record('Naive_lag7','Naive','history',{},baseline='lag_7')
    # Small, declared grid; every feature ablation receives the same Ridge grid.
    for fs in sets:
        for alpha in [1.,10.,100.]:
            record(f'Ridge_{fs}_{alpha:g}','Ridge',fs,{'alpha':alpha},make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=alpha)))
    for leaf in [3,7]:
        for depth in [3,None]:
            params={'n_estimators':300,'min_samples_leaf':leaf,'max_depth':depth,'max_features':.8,'random_state':42,'n_jobs':1}
            record(f'RF_leaf{leaf}_depth{depth}','RandomForest','full',params,make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(**params)))
    experiments=pd.DataFrame(rows).sort_values(['MAE_kwh','RMSE_kwh','name'])
    # No invented weighted score or percentage acceptance gate.
    # Examine the validation Pareto frontier across requested error criteria.
    criteria=experiments[['MAE_kwh','RMSE_kwh','high_MAE_kwh']].copy()
    criteria['absolute_high_bias']=experiments.high_bias_kwh.abs()
    values=criteria.to_numpy(); frontier=[]
    for i,a in enumerate(values):
        frontier.append(not any((b<=a).all() and (b<a).any() for j,b in enumerate(values) if j!=i))
    experiments['validation_pareto']=frontier
    candidates=experiments[experiments.validation_pareto].copy()
    candidates['complexity']=candidates.family.map({'Naive':0,'Ridge':1,'RandomForest':2})
    selected=candidates.sort_values(['complexity','MAE_kwh','RMSE_kwh']).iloc[0]['name']
    best_baseline=experiments[experiments.family.eq('Naive')].iloc[0]['name']
    # All choices below are frozen BEFORE opening the test labels for evaluation.
    residual=np.abs(y.loc[va].to_numpy()-valpred[selected]); rank=min(len(residual),int(np.ceil((len(residual)+1)*.9)))
    interval=float(np.sort(residual)[rank-1])
    chosen_model,chosen_fs,chosen_baseline=fitted[selected]
    importance=None; coefs=None
    if chosen_model is not None:
        imp=permutation_importance(chosen_model,x.loc[va,sets[chosen_fs]],y.loc[va],scoring='neg_mean_absolute_error',n_repeats=20,random_state=42)
        importance=pd.DataFrame({'feature':sets[chosen_fs],'MAE_increase_kwh':imp.importances_mean,'std':imp.importances_std}).sort_values('MAE_increase_kwh',ascending=False)
        if isinstance(chosen_model[-1],Ridge): coefs=pd.DataFrame({'feature':sets[chosen_fs],'standardized_coefficient_kwh':chosen_model[-1].coef_})
    else:
        rng=np.random.default_rng(42); vals=x.loc[va,chosen_baseline].to_numpy()
        changes=[mean_absolute_error(y.loc[va],rng.permutation(vals))-mean_absolute_error(y.loc[va],vals) for _ in range(20)]
        importance=pd.DataFrame({'feature':[chosen_baseline],'MAE_increase_kwh':[np.mean(changes)],'std':[np.std(changes)]})
    # Supplemental explanation of the best regularized candidate; no test labels involved.
    ridge_name=experiments[experiments.family.eq('Ridge')].iloc[0]['name']
    ridge_model,ridge_fs,_=fitted[ridge_name]
    pd.DataFrame({'feature':sets[ridge_fs],'standardized_coefficient_kwh':ridge_model[-1].coef_}).to_csv(TABLE/'candidate_ridge_coefficients.csv',index=False)
    frozen=list(dict.fromkeys([selected,best_baseline]))
    for name in [selected,best_baseline]:
        if name not in frozen: frozen.append(name)
    lock={'selected':selected,'best_baseline':best_baseline,'high_threshold_train_q75':high,'low_threshold_train_q25':float(q25),'interval_radius_validation':interval,'test_models_frozen':frozen,'rule':'Validation Pareto comparison: MAE, RMSE, high-day MAE, absolute high-day bias; simpler non-dominated method preferred; no weighted score or numeric improvement gate', 'train':list(map(str,tr)),'validation':list(map(str,va)),'test':list(map(str,te))}
    (OUT/'selection_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    # Single terminal test evaluation. Walk-forward one day: actual t-1 becomes known after day t-1 closes.
    cached_predictions=cached_metrics=None
    if reuse_final_test:
        previous=json.loads((OUT/'selection_lock_previous.json').read_text())
        if previous['selected']!=selected or previous['test']!=list(map(str,te)):
            raise ValueError('Cannot reuse a final test for a changed selected method or test period')
        cached_predictions=pd.read_csv(TABLE/'test_predictions.csv',index_col=0,parse_dates=True)
        cached_metrics=pd.read_csv(TABLE/'test_metrics.csv',index_col=0).set_index('name')
    predictions=pd.DataFrame({'actual_kwh':y.loc[te]}); testrows=[]
    for name in frozen:
        model,fs,baseline=fitted[name]
        if reuse_final_test: p=cached_predictions.loc[te,name].to_numpy()
        elif model is None: p=x.loc[te,baseline].to_numpy()
        else:
            model.fit(x.loc[tr.union(va),sets[fs]],y.loc[tr.union(va)]); p=model.predict(x.loc[te,sets[fs]])
        predictions[name]=p
        if reuse_final_test: testrows.append({'name':name,**cached_metrics.loc[name].to_dict()})
        else: testrows.append({'name':name,**metrics(y.loc[te],p,high)})
    final=pd.DataFrame(testrows); basermse=float(final.set_index('name').loc[best_baseline,'RMSE_kwh']); basemae=float(final.set_index('name').loc[best_baseline,'MAE_kwh'])
    final['RMSE_improvement_pct']=100*(1-final.RMSE_kwh/basermse); final['MAE_improvement_pct']=100*(1-final.MAE_kwh/basemae)
    predictions['prediction_kwh']=predictions[selected]; predictions['error_kwh']=predictions.prediction_kwh-predictions.actual_kwh
    predictions['absolute_error_kwh']=predictions.error_kwh.abs(); predictions['lower_kwh']=(predictions.prediction_kwh-interval).clip(lower=0); predictions['upper_kwh']=predictions.prediction_kwh+interval
    predictions['segment']=np.select([predictions.actual_kwh>=high,predictions.actual_kwh<=q25],['high','low'],default='middle')
    segments=[]
    for seg,g in predictions.groupby('segment'): segments.append({'segment':seg,'days':len(g),**metrics(g.actual_kwh,g.prediction_kwh,high)})
    cases=[]
    for label,idx in [('En yüksek tüketim',predictions.actual_kwh.idxmax()),('En düşük tüketim',predictions.actual_kwh.idxmin()),('En büyük pozitif hata',predictions.error_kwh.idxmax()),('En büyük negatif hata',predictions.error_kwh.idxmin())]:
        cases.append({'case':label,'date':str(idx.date()),**predictions.loc[idx,['actual_kwh','prediction_kwh','error_kwh']].to_dict(),**x.loc[idx,['lag_1','lag_7','out_temp_mean_lag1','lights_kwh_lag1','weekend']].to_dict()})
    numeric=r.select_dtypes('number')
    quality={'raw_rows':len(r),'columns':len(raw.columns),'start':str(r.index.min()),'end':str(r.index.max()),'duplicate_timestamps':int(r.index.duplicated().sum()),'missing_cells':int(r.isna().sum().sum()),'missing_timestamps':len(pd.date_range(r.index.min(),r.index.max(),freq='10min').difference(r.index)),'negative_energy':int((r[['Appliances','lights']]<0).sum().sum()),'zero_appliances':int(r.Appliances.eq(0).sum()),'humidity_outside_0_100':int(((r.filter(regex='^RH')<0)|(r.filter(regex='^RH')>100)).sum().sum()),'temperature_below_absolute_zero':int((r.filter(regex='^T[1-9]$|^T_out$')< -273.15).sum().sum()),'valid_daily_records':int(d.daily_energy_kwh.notna().sum()),'feature_ready_records':n,'train_count':len(tr),'validation_count':len(va),'test_count':len(te),'daily_quantiles':d.daily_energy_kwh.quantile([0,.25,.5,.75,1]).to_dict(),'interval_empirical_coverage':float(((predictions.actual_kwh>=predictions.lower_kwh)&(predictions.actual_kwh<=predictions.upper_kwh)).mean())}
    daily=d.dropna(subset=['daily_energy_kwh']); q1,q3=daily.daily_energy_kwh.quantile([.25,.75]); quality['iqr_outlier_days']=list(map(str,daily.index[(daily.daily_energy_kwh<q1-1.5*(q3-q1))|(daily.daily_energy_kwh>q3+1.5*(q3-q1))].date))
    quality['weekend_means']=daily.groupby(daily.index.day_of_week>=5).daily_energy_kwh.mean().to_dict()
    quality['lag1_train_correlation']=float(x.loc[tr,'lag_1'].corr(y.loc[tr])); quality['weather_train_correlation']=float(x.loc[tr,'out_temp_mean_lag1'].corr(y.loc[tr]))
    quality['monthly_mean_kwh']=daily.groupby(daily.index.month).daily_energy_kwh.mean().to_dict()
    quality['naive_all_day_mean_kwh']=float(d.observed_energy_kwh.mean()); quality['complete_day_mean_kwh']=float(daily.daily_energy_kwh.mean())
    for name,table in [('daily',d),('features',x),('experiments',experiments),('test_metrics',final),('test_predictions',predictions),('segments',pd.DataFrame(segments)),('cases',pd.DataFrame(cases)),('importance',importance),('raw_dictionary',pd.DataFrame({'column':raw.columns,'dtype':raw.dtypes.astype(str).values,'missing':raw.isna().sum().values})),('ranges',numeric.agg(['min','max','mean']).T),('missing_by_day',r.isna().resample('D').sum())]: table.to_csv(TABLE/(name+'.csv'),index=True)
    if coefs is not None: coefs.to_csv(TABLE/'ridge_coefficients.csv',index=False)
    manifest={'source':SOURCE,'source_page':'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction','download_date':json.loads((ROOT/'data/raw/download_metadata.json').read_text())['download_date'],'filename':rawpath.name,'sha256':hashlib.sha256(rawpath.read_bytes()).hexdigest(),'license':'CC BY 4.0','doi':'10.24432/C5VC8G','citation':'Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G','python':platform.python_version(),'packages':{p:md.version(p) for p in ['pandas','numpy','scikit-learn','matplotlib','reportlab','pymupdf','holidays','joblib','pytest']}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)); (OUT/'quality.json').write_text(json.dumps(quality,indent=2,ensure_ascii=False))
    # Historical next-day demonstration: no post-May-26 data enters its predictors.
    last=daily.index.max(); future=last+pd.Timedelta(days=1)
    future_x=features(d.reindex(pd.date_range(d.index.min(),future)),env).loc[[future]]
    if chosen_model is not None:
        chosen_model.fit(x[sets[chosen_fs]],y); point=float(chosen_model.predict(future_x[sets[chosen_fs]])[0]); joblib.dump({'model':chosen_model,'features':sets[chosen_fs],'interval_radius':interval,'selection':selected,'training_end_date':str(y.index.max().date()),'feature_min':x.min().to_dict(),'feature_max':x.max().to_dict()},OUT/'model.joblib')
    else: point=float(future_x[chosen_baseline].iloc[0]); joblib.dump({'baseline':chosen_baseline,'interval_radius':interval,'selection':selected,'training_end_date':str(y.index.max().date()),'feature_min':x.min().to_dict(),'feature_max':x.max().to_dict()},OUT/'model.joblib')
    (OUT/'historical_forecast.json').write_text(json.dumps({'target_date':str(future.date()),'information_cutoff':str(last.date())+' 23:59:59 (source clock, timezone unspecified)','forecast_kwh':point,'lower_kwh':max(0,point-interval),'upper_kwh':point+interval,'status':'historical demonstration, not a current office forecast','nominal_interval':.9,'empirical_test_coverage':quality['interval_empirical_coverage']},indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    plot('01_time','Tam gün cihaz enerjisi','Tarih','Enerji (kWh/gün)',lambda ax:ax.plot(d.index,d.daily_energy_kwh,color='#176b72'))
    plot('02_distribution','Günlük hedef dağılımı','Enerji (kWh/gün)','Gün sayısı',lambda ax:ax.hist(daily.daily_energy_kwh,bins=16,color='#176b72',edgecolor='white'))
    plot('03_weather','Önceki gün hava sıcaklığı ve hedef','Önceki gün ortalama dış sıcaklık (°C)','Hedef gün enerjisi (kWh)',lambda ax:ax.scatter(x.out_temp_mean_lag1,y,alpha=.65,color='#176b72'))
    labels=['Pzt','Sal','Çar','Per','Cum','Cmt','Paz']
    def weekday(ax):
        ax.boxplot([daily.loc[daily.index.day_of_week==i,'daily_energy_kwh'] for i in range(7)],tick_labels=labels)
    plot('04_weekday','Haftanın gününe göre tüketim','Haftanın günü','Enerji (kWh/gün)',weekday)
    plot('05_coverage','Günlük ölçüm kapsaması (144 kayıt/gün)','Tarih','Kapsama (%)',lambda ax:ax.plot(d.index,d.coverage*100,color='#176b72',marker='.',markersize=3))
    plot('06_lag','Geçmiş tüketim sinyali','Önceki gün enerjisi (kWh)','Hedef gün enerjisi (kWh)',lambda ax:ax.scatter(x.lag_1,y,alpha=.65,color='#176b72'))
    def timeline(ax):
        ax.plot(te,predictions.actual_kwh,label='Gerçek'); ax.plot(te,predictions.prediction_kwh,label='Tahmin'); ax.legend(fontsize=8); ax.tick_params(axis='x',rotation=20)
    plot('07_predictions','Final test: gerçek ve tahmin','Tarih','Enerji (kWh/gün)',timeline)
    def errors(ax):
        ax.axhline(0,color='gray'); ax.plot(te,predictions.error_kwh,marker='o',color='#176b72'); ax.tick_params(axis='x',rotation=20)
    plot('08_errors','Final test: işaretli hata (tahmin - gerçek)','Tarih','Hata (kWh)',errors)
    plot('09_error_hist','Final test hata dağılımı','Hata (kWh; negatif = eksik tahmin)','Gün sayısı',lambda ax:ax.hist(predictions.error_kwh,bins=9,color='#176b72',edgecolor='white'))
    def scatter(ax):
        ax.scatter(predictions.actual_kwh,predictions.prediction_kwh,color='#176b72'); lim=[min(predictions.actual_kwh.min(),predictions.prediction_kwh.min()),max(predictions.actual_kwh.max(),predictions.prediction_kwh.max())]; ax.plot(lim,lim,'--',color='gray')
    plot('10_actual_predicted','Final test: gerçek-tahmin karşılaştırması','Gerçek enerji (kWh)','Tahmin edilen enerji (kWh)',scatter)
    def impplot(ax):
        g=importance.head(10).iloc[::-1]; ax.barh(g.feature,g.MAE_increase_kwh,color='#176b72'); ax.tick_params(axis='y',labelsize=8)
    plot('11_importance','Doğrulama: permutation importance','Karıştırınca MAE artışı (kWh)','Özellik',impplot)
    print(json.dumps({'selected':selected,'quality':quality,'test':final.to_dict('records')},ensure_ascii=False,indent=2))
    from report import build_report
    build_report(ROOT)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-final-test',action='store_true');run(parser.parse_args().reuse_final_test)
