#Weather Prediction Program of Australia
import numpy as np
import pandas as pd

#Load the dataset and read the data from the CSV file
df = pd.read_csv('C://Users//Esha//OneDrive//Desktop//archive//weatherAUS.csv')
print("Size of weather data frame: ",df.shape)  #Print the size of the data frame in rows and columns form
print(df[0:6])  #print top 5 data of the data frame

#Checking for null values in the data frame
print(df.count().sort_values())

#There are many null values in the data frame, so we will drop the rows with null values 
#with the help of 'drop()' function and store the new data frame in a new variable
df = df.drop(columns=['Evaporation','Sunshine','Cloud3pm','Cloud9am','Location','Date'])
print("Size of weather data frame after dropping null values: ",df.shape)  

#To remove all the null values from the dataframe
#We will use the 'dropna()' function, it will remove the complete row if any of the column has null value
df = df.dropna(how='any')
print("Size of the dataframe after removing all the null values: ",df.shape)  

#Now remove the outliers from the dataset
#Outliers means the values which are very far from the mean value of the data.
#We will use the 'zscore()' function from the 'scipy.stats' library to remove the outliers from the dataset
from scipy import stats
z = np.abs(stats.zscore(df._get_numeric_data()))  #Get the numeric data it will remove all the non-numeric data from the data frame and then calculate the z-score of the numeric data
print(z)
df = df[(z < 3).all(axis=1)]  #Remove the out
print("Size of the dataframe after removing the outliers: ",df.shape)  

#Convert the Yes/No values of the 'RainToday' and 'RainTomorrow' columns to 1/0 values
df.replace({'RainToday': {'No': 0, 'Yes': 1}, 'RainTomorrow': {'No': 0, 'Yes': 1}}, inplace=True)

#See the unique value and convert into int using 'pd.getDummies()' function
#This function is use to convert catergorical (text) data into numerical data 
#So, that machine learning model can understand the data and make predictions
categorical_columns = ['WindGustDir', 'WindDir9am', 'WindDir3pm']
for col in categorical_columns:
    print(np.unique(df[col]))
df = pd.get_dummies(df, columns = categorical_columns)
print(df.iloc[4:9])

#Next step is to Standardize the data, using Min-Max Scaler
from sklearn import preprocessing
scaler = preprocessing.MinMaxScaler()
scaler.fit(df)
scaler.transform(df)
df = pd.DataFrame(scaler.transform(df), index=df.index, columns=df.columns)
print(df.iloc[4:10])

#Feature Selection
#Choosing only the important features for the model to train on
from sklearn.feature_selection import SelectKBest, chi2
X = df.loc[:, df.columns != 'RainTomorrow']  #All the columns except 'RainTomorrow' column
y = df['RainTomorrow']  #Target column is 'RainTomorrow'
selector = SelectKBest(chi2, k=3)  #Select the top 3 features using chi-square test
selector.fit(X, y)  #Fit the selector on the data
X_selected = selector.transform(X)  #Transform the data to select the top 3 features
print(X.columns[selector.get_support(indices=True)])  #Print the top 3 features
df = df[['Humidity3pm','Rainfall','RainToday','RainTomorrow']]  #Select only the top 4 features and the target column
X = df[['Humidity3pm']]
y = df[['RainTomorrow']]

#Data Modeling
#Split the data into training and testing data (Logistic Regression)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

#Claculation the accuracy and time taken for the classifier
t0 = time.time()  #Start time

#Data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
clf_logreg = LogisticRegression(random_state=0)  #Create the Logistic Regression model

#Build the model using the training dataset
clf_logreg.fit(X_train, y_train)  #Fit the model on the training data

#Evaluate the model using the testing dataset
y_pred = clf_logreg.predict(X_test)  #Predict the target variable using the testing data
score = accuracy_score(y_test, y_pred)  #Calculate the accuracy score of the model

print("Accuracy of Logistic Regression model: ", score)  
print("Time taken for Logistic Regression model: ", time.time() - t0)

#Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

t0 = time.time()  #Start time
#data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
clf_rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=0)  #Create the Random Forest Classifier model

#Build the model using the training dataset
clf_rf.fit(X_train, y_train)  #Fit the model on the training data

#Evaluate the model using the testing dataset
y_pred = clf_rf.predict(X_test)  #Predict the target variable using the testing data
score = accuracy_score(y_test, y_pred)  #Calculate the accuracy score of the model

print("Accuracy of Random Forest Classifier model: ", score)
print("Time taken for Random Forest Classifier model: ", time.time() - t0)

#Decision Tree Classifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

t0 = time.time()  #Start time
#data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
clf_dt = DecisionTreeClassifier(random_state=0)  #Create the Decision Tree Classifier model

#Build the model using the training dataset
clf_dt.fit(X_train, y_train)  #Fit the model on the training data

#Evaluate the model using the testing dataset
y_pred = clf_dt.predict(X_test)  #Predict the target variable using the testing data
score = accuracy_score(y_test, y_pred)  #Calculate the accuracy score of the model

print("Accuracy of Decision Tree Classifier model: ", score)
print("Time taken for Decision Tree Classifier model: ", time.time() - t0)

#Support Vector Machine Classifier
from sklearn import svm
from sklearn.model_selection import train_test_split

t0 = time.time()  #Start time
#data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
clf_svc = svm.SVC(kernel = 'linear')

#Build the model using the training dataset
clf_svc.fit(X_train, y_train)  #Fit the model on the training data

#Evaluate the model using the testing dataset
y_pred = clf_svc.predict(X_test)  #Predict the target variable using the testing data
score = accuracy_score(y_test, y_pred)  #Calculate the accuracy score of the model

print("Accuracy of Support Vector Machine Classifier model: ", score)
print("Time taken for Support Vector Machine Classifier model: ", time.time() - t0)
