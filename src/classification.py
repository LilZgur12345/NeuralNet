import pandas as pd
from sklearn.metrics import accuracy_score as acc
from keras.regularizers import l1, l2, l1_l2
from sklearn.model_selection import KFold
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.layers import LeakyReLU, ReLU
from keras import initializers
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('data/UCI_Credit_Card.csv')

x=df.drop('default.payment.next.month', axis=1).values
y=df['default.payment.next.month'].values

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
model.add(Dense(9, activation=LeakyReLU(alpha=0.01), input_dim=x.shape[1]))
model.add(Dense(8, activation=ReLU(), kernel_initializer= initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=123)))
model.add(Dense(4, activation=LeakyReLU(alpha=0.01)))
model.add(Dense(1, kernel_regularizer=l2(0.01), activation='sigmoid'))

opt = Adam(learning_rate=0.01)
model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
model.fit(xtrain, ytrain, epochs=100, batch_size=16, verbose=1)

Xs = scale.fit_transform(x)
model.evaluate(Xs,y)