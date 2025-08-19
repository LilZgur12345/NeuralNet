import pandas as pd
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.layers import LeakyReLU
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error as mse

df = pd.read_csv('data/concrete.csv')

x=df.drop(['strength'], axis=1).values
y=df['strength'].values

kf = KFold(n_splits=5, shuffle=True, random_state=123)
scale = StandardScaler()

for idxtrain, idxtest in kf.split(x,y):
  xtrain = x[idxtrain]
  xtrain = scale.fit_transform(xtrain)
  xtest = x[idxtest]
  xtest = scale.transform(xtest)
  ytrain = y[idxtrain]
  ytest = y[idxtest]

model = Sequential()
model.add(Dense(30, activation=LeakyReLU(alpha=0.1), use_bias=True, input_dim=x.shape[1]))
model.add(Dense(27, activation=LeakyReLU(alpha=0.1), use_bias=True))
model.add(Dense(20, activation='gelu', use_bias=True))
model.add(Dense(1, activation='linear'))

opt = Adam(learning_rate=0.01)
model.compile(loss='mse', optimizer=opt)
model.fit(xtrain, ytrain, epochs=250, batch_size=7, verbose=1)

mse(ytest, model.predict(xtest))
