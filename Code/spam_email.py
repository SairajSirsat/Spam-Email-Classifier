# imports all the libraries required for this project
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# uses the pandas library to read the dataset
df = pd.read_csv('spam_ham_dataset.csv.')
# print(df)

# making a new DataFrame 'data' that has same shape as original df but NaN values replaced with empty strings
data = df.where((pd.notnull(df)), '')

# print first 10 rows of data
# print(data.head(10))

# prints the information of the DataFrame data
# print(data.info())

# prints the shape of DataFrame
# print(data.shape)

# According to the Dataset the spam mails are assigned '1' and ham mails are assigned '0'
data.loc[data['label'] == 'spam', 'label',] = 1
data.loc[data['label'] == 'ham', 'label',] = 0

# all rows under column 'text' are assigned to X
# all rows under column 'table' are assigned to Y
X = data['text']
Y = data['label']

# print(X)
# print(Y)

# uses sci-kit learn to split the Dataset into training and testing sets. test_size is the ratio between the size of
# the training and testing sets. In this case 80% of dataset if used for training set and 20% will be used for
# testing set. Setting random_state=3 here ensures that the same data points are in the training and testing sets
# every time you run this code with the same dataset.
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=3)
# print(Y.shape)
# print(Y_train.shape)
# print(Y_test.shape)

feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)

X_train_features = feature_extraction.fit_transform(X_train)
X_test_features = feature_extraction.transform(X_test)

Y_train = Y_train.astype('int')
Y_test = Y_test.astype('int')

# print(X_train)

# print(X_train_features)

model = LogisticRegression()
model.fit(X_train_features, Y_train)

prediction_on_training_data = model.predict(X_train_features)
accuracy_on_training_data = accuracy_score(Y_train, prediction_on_training_data)
# print('Accuracy on training data: ', accuracy_on_training_data)

prediction_on_test_data = model.predict(X_test_features)
accuracy_on_test_data = accuracy_score(Y_test, prediction_on_test_data)
# print('Accuracy on test data: ', accuracy_on_test_data)

# Uncomment from here

a = [input("Enter the email you received: ")]

input_data_features = feature_extraction.transform(a)

prediction = model.predict(input_data_features)

print(prediction)

if prediction[0]==1:
    print('Spam mail')
else:
    print('Ham mail')
