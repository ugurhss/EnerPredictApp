"""Historical/local next-day prediction with explicit fail-closed data checks.
Usage: python src/predict.py --csv data/raw/energydata_complete.csv --date 2016-05-27
Only source measurements strictly before --date are consumed.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import joblib
from analysis import aggregate,features

def predict(csv,date,model_path):
    target=pd.Timestamp(date).normalize()
    raw=pd.read_csv(csv); raw['date']=pd.to_datetime(raw.date)
    raw=raw.loc[raw.date<target].copy()
    if raw.empty: raise ValueError('No historical measurements')
    if raw.drop(columns='date').isna().any().any(): raise ValueError('Missing sensor value: publication blocked')
    if (raw[['Appliances','lights']]<0).any().any(): raise ValueError('Negative energy: publication blocked')
    rh=raw.filter(regex='^RH')
    if ((rh<0)|(rh>100)).any().any(): raise ValueError('Humidity outside physical bounds')
    temp=raw.filter(regex='^T[1-9]$|^T_out$')
    if (temp< -273.15).any().any(): raise ValueError('Temperature below absolute zero')
    _,d,env=aggregate(raw)
    required=pd.date_range(target-pd.Timedelta(days=7),target-pd.Timedelta(days=1))
    if d.reindex(required).daily_energy_kwh.isna().any(): raise ValueError('Last seven complete days required; publication blocked')
    x=features(d.reindex(pd.date_range(d.index.min(),target)),env).loc[[target]]
    bundle=joblib.load(model_path)
    if target<=pd.Timestamp(bundle['training_end_date']): raise ValueError('Target must be after the model training cutoff')
    if 'feature_min' in bundle:
        vals=x.iloc[0]; outside=(vals<pd.Series(bundle['feature_min']))|(vals>pd.Series(bundle['feature_max']))
        if outside.any(): raise ValueError('Outside reference training range: '+','.join(outside[outside].index))
    if 'model' in bundle:
        if x[bundle['features']].isna().any().any(): raise ValueError('Missing predictor; publication blocked')
        if 'feature_min' in bundle:
            vals=x[bundle['features']].iloc[0]
            outside=(vals<pd.Series(bundle['feature_min']))|(vals>pd.Series(bundle['feature_max']))
            if outside.any(): raise ValueError('Outside reference training range: '+','.join(outside[outside].index))
        point=float(bundle['model'].predict(x[bundle['features']])[0])
    else: point=float(x[bundle['baseline']].iloc[0])
    radius=bundle['interval_radius']
    return {'target_date':str(target.date()),'forecast_kwh':point,'lower_kwh':max(0,point-radius),'upper_kwh':point+radius,'selection':bundle['selection'],'note':'Decision support; requires human review. Interval coverage is not guaranteed.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--csv',type=Path,required=True); parser.add_argument('--date',required=True); parser.add_argument('--model',type=Path,default=Path('output/model.joblib')); args=parser.parse_args()
    try: print(json.dumps(predict(args.csv,args.date,args.model),ensure_ascii=False,indent=2))
    except ValueError as e: parser.exit(2,'Prediction withheld: '+str(e)+'\n')
