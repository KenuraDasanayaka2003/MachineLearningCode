import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression

df = pd.read_excel("ML_sample_data.xlsx")
print(df.head())
print(df.corr())

x=df.drop('income',axis=1)
y=df['income']

regression = LinearRegression()
regression.fit(x,y)

y_pred = regression.predict(x)
y_p=np.array(y_pred)
y_t=np.array(y)
print(f'{y_p.T}{y_t.T}')
print(np.mean(y_t))

from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

print(r2_score(y,y_pred))
print(np.sqrt(mean_squared_error(y,y_pred)))
print(mean_absolute_error(y,y_pred))



