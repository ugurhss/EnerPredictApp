import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import pytest
from analysis import aggregate, features
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

@pytest.fixture
def raw():
    return pd.read_csv(Path(__file__).resolve().parents[1]/'data/raw/energydata_complete.csv')

def test_wh_conversion_and_partial_day(raw):
    _,d,_=aggregate(raw)
    assert d.daily_energy_kwh.notna().sum()>=90
    assert d.iloc[0].coverage<1 and pd.isna(d.iloc[0].daily_energy_kwh)
    full=d.daily_energy_kwh.first_valid_index()
    expected=raw.loc[pd.to_datetime(raw.date).dt.normalize().eq(full),'Appliances'].sum()/1000
    assert d.loc[full,'daily_energy_kwh']==pytest.approx(expected)

def test_no_present_or_future_measurement_enters_features(raw):
    _,d,e=aggregate(raw); x=features(d,e); target=d.index[30]
    changed=raw.copy(); numeric=changed.columns.drop('date')
    changed.loc[pd.to_datetime(changed.date)>=target,numeric]=9999
    _,d2,e2=aggregate(changed); x2=features(d2,e2)
    pd.testing.assert_series_equal(x.loc[target],x2.loc[target])

def test_rolling_calendar_and_missing_days(raw):
    _,d,e=aggregate(raw); x=features(d,e); target=d.index[30]
    assert x.loc[target,'lag_7']==d.loc[target-pd.Timedelta(days=7),'daily_energy_kwh']
    past=d.loc[target-pd.Timedelta(days=7):target-pd.Timedelta(days=1),'daily_energy_kwh']
    assert x.loc[target,'rolling_7_mean']==pytest.approx(past.mean())
    assert x.loc[target,'rolling_7_std']==pytest.approx(past.std())
    d.loc[target-pd.Timedelta(days=1),'daily_energy_kwh']=np.nan
    assert pd.isna(features(d,e).loc[target,'rolling_7_mean'])

def test_duplicate_and_off_grid_rejected(raw):
    with pytest.raises(ValueError,match='Duplicate'): aggregate(pd.concat([raw,raw.iloc[[0]]]))
    changed=raw.copy(); changed.loc[0,'date']='2016-01-11 17:01:00'
    with pytest.raises(ValueError,match='Off-grid'): aggregate(changed)

def test_pipeline_uses_training_statistics_only():
    train=pd.DataFrame({'x':[1.,3.,np.nan]}); hold=pd.DataFrame({'x':[1000.,np.nan]})
    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge())
    model.fit(train,[1,2,3]); before=model[0].statistics_.copy(); model.predict(hold)
    assert before[0]==2
    np.testing.assert_array_equal(before,model[0].statistics_)

def test_temporal_split_and_saved_predictions():
    import json
    root=Path(__file__).resolve().parents[1]/'output'
    lock=json.loads((root/'selection_lock.json').read_text())
    assert max(lock['train'])<min(lock['validation'])<min(lock['test'])
    pred=pd.read_csv(root/'tables/test_predictions.csv')
    assert len(pred)==len(lock['test'])
    np.testing.assert_allclose(pred.error_kwh,pred.prediction_kwh-pred.actual_kwh)

def test_prediction_ignores_incomplete_target_day(raw):
    from predict import predict
    root=Path(__file__).resolve().parents[1]
    result=predict(root/'data/raw/energydata_complete.csv','2016-05-27',root/'output/model.joblib')
    assert result['forecast_kwh']==pytest.approx(9.32)

def test_prediction_blocks_missing_previous_day(raw,tmp_path):
    from predict import predict
    subset=raw[~raw.date.str.startswith('2016-05-26')]
    csv=tmp_path/'missing.csv'; subset.to_csv(csv,index=False)
    root=Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError,match='seven complete'): predict(csv,'2016-05-27',root/'output/model.joblib')

def test_prediction_blocks_outside_reference_range(raw,tmp_path):
    from predict import predict
    raw.loc[raw.date.str.startswith('2016-05-26'),'T_out']=59.
    csv=tmp_path/'drift.csv'; raw.to_csv(csv,index=False)
    root=Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError,match='Outside reference'): predict(csv,'2016-05-27',root/'output/model.joblib')
