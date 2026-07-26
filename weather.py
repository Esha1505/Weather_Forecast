import numpy as np
import pandas as pd

#Loading the dataset
df = pd.read_csv('C://Users//Esha//OneDrive//Desktop//archive//weatherAUS.csv')
print("Size of weather data frame: ",df.shape)

#Displaying the first 5 rows of the data frame
print(df[0:5])

#check null values 
print(df.count().sort_values())
df = df.drop(columns=['Sunshine','Evaporation','Cloud3pm','Cloud9am','Location','RISK_MM','Date'],axis=1)
print("Size of weather data frame now: ",df.shape)
df = df.dropna(how='any')
print(df.shape)

#Removing outliers using z-score
from scipy import stats 
z = np.abs(stats.zscore(df._get_numeric_data()))
print(z)

df = df[(z < 3).all(axis=1)]
print(df.shape)

#change yes/no to 1/0
df['RainToday'].replace({'No':0,'Yes':1},inplace=True)
df['RainTomorrow'].replace({'No':0,'Yes':1},inplace=True)

#See unique value and convert them to int using pd.getDummies
categorical_columns = ['WindGustDir','WindDir9am','WindDir3pm']
for col in categorical_columns:
    print(np.unique(df[col]))

#transform the categorical columns to int using pd.get_dummies
df = pd.get_dummies(df,columns=categorical_columns)
print(df.iloc[4:9])


#Standardize our data using MinMaxScaler
from sklearn import preprocessing
scaler = preprocessing.MinMaxScaler()
scaler.fit(df)
df = pd.DataFrame(scaler.transform(df), index=df.index, columns=df.columns)
print(df.iloc[4:10])

#Exploratory Data Analysis
from sklearn.feature_selection import SelectKBest, chi2
x = df.loc[:, df.columns != 'RainTomorrow']
y = df['RainTomorrow']
selector = SelectKBest(chi2, k=3)
selector.fit(x, y)  
x_new = selector.transform(x)
print(x.columns[selector.get_support(indices=True)])

#Assign them to x and y for model building
df = df[['Rainfall','Humidity3pm','RainToday','RainTomorrow']]
x = df[['Humidity3pm']]
y = df[['RainTomorrow']]

#Data Modelling 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

#Calculate the accuracy and time taken by the classifier
t0 = time.time()

#data slicing 
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)
clf_logreg = LogisticRegression(random_state=0)
clf_logreg.fit(x_train, y_train)

#Evaluating the model using testing data set
y_pred = clf_logreg.predict(x_test)
score = accuracy_score(y_test, y_pred)

#Printing the accuracy and time taken by the classifier
print("Accuracy score of Random Forest Classifier: ",score)
print("Time taken using Random Forest Classifier: ",time.time()-t0)

#Random Forest Classifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

t0 = time.time()
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)
clf_rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=0)
clf_rf.fit(x_train, y_train)
y_pred = clf_rf.predict(x_test)
score = accuracy_score(y_test, y_pred)
print("Accuracy using Random Forest Classifier: ",score)
print("Time taken using Random Forest Classifier: ",time.time()-t0)