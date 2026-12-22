"""
Same preprocessing as Preprocessing.ipynb, in a file so saved models can be loaded anywhere
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

addons = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
cat_cols = ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService'] + addons + [
    'Contract','PaperlessBilling','PaymentMethod']


def clean_and_engineer(data, add_features=True, drop_total=False):
    data = data.copy()
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
    data.loc[data.tenure == 0, 'TotalCharges'] = data.loc[data.tenure == 0, 'TotalCharges'].fillna(0)
    data = data.replace({'No internet service':'No', 'No phone service':'No'})
    data = data.drop(columns=['customerID','Churn'], errors='ignore')
    if add_features:
        data['num_addons'] = (data[addons] == 'Yes').sum(axis=1)
        data['is_new_customer'] = (data.tenure <= 12).astype(int)
        data['monthly_fiber'] = ((data.Contract == 'Month-to-month') &
                                 (data.InternetService == 'Fiber optic')).astype(int)
    if drop_total:
        data = data.drop(columns='TotalCharges')
    return data


def build_preprocessor(add_features=True, drop_total=False, scale=True):
    nums = ['tenure','MonthlyCharges'] + ([] if drop_total else ['TotalCharges']) + (['num_addons'] if add_features else [])
    flags = ['SeniorCitizen'] + (['is_new_customer','monthly_fiber'] if add_features else [])

    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale:
        num_steps.append(('scaler', StandardScaler()))

    encode_scale = ColumnTransformer([
        ('num', Pipeline(num_steps), nums),
        ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), cat_cols),
        ('flag', 'passthrough', flags)
    ], verbose_feature_names_out=False)

    return Pipeline([
        ('clean', FunctionTransformer(clean_and_engineer,
                                      kw_args={'add_features':add_features, 'drop_total':drop_total})),
        ('encode_scale', encode_scale)
    ])
