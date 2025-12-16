

# importing the dependencies
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn import metrics

# data collection and processing
dataset = pd.read_csv('data/car data.csv')

# check the 1st 5 row
dataset.head()

# cheking the number of data points
dataset.shape

# getting some of the information about the dataset
dataset.info()

#checking the number of missing values
dataset.isnull().sum()

# checking the distributaion the categorial data
print(dataset.fuel.value_counts())
print(dataset.seller_type.value_counts())
print(dataset.transmission.value_counts())

# encoding the data for fuel
dataset.replace({'fuel':{'Petrol':0,'Diesel':1,'CNG':2,'LPG':3,'Electric':4}},inplace=True)

# encode the seller_type
dataset.replace({'seller_type':{'Individual':0,'Dealer':1,'Trustmark Dealer':2}},inplace=True)

# encode for the transmission column
dataset.replace({'transmission':{'Manual':0,'Automatic':1}},inplace=True)

# encode for the owner
dataset.replace({'owner':{'First Owner':0,'Second Owner':1,'Third Owner':2,'Fourth & Above Owner':3,'Test Drive Car':4}},inplace=True)

dataset.head()

# spiting the data and the target
X = dataset.drop(['name','selling_price'],axis=1)
Y = dataset['selling_price']

print(X)

print(Y)

# train and the split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.1,random_state=2)

# model training linear Regression
lin_reg_model = LinearRegression()

lin_reg_model.fit(X_train,Y_train)

#model evaluation
# prediction of teh training data
training_data_prediction = lin_reg_model.predict(X_train)

# R square error
error_score = metrics.r2_score(Y_train,training_data_prediction)
print("R square error : ",error_score)

# graph b/w the actual price and the predicted prices
plt.scatter(Y_train,training_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()

training_data_prediction = lin_reg_model.predict(X_test)

# r_2 error
error_score = metrics.r2_score(Y_test,training_data_prediction)
print("R square error : ",error_score)

# graph b/w the actual price and the predicted prices
plt.scatter(Y_test,training_data_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
plt.show()