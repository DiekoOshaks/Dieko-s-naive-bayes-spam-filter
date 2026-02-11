import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,precision_score,f1_score,recall_score,confusion_matrix

df = pd.read_csv('emails.csv')
x = df.iloc[:,1:-1].values #word counts
y = df.iloc[:,-1].values    #spam=1,ham=0

# train test split
x_train,x_test,y_train,y_test = train_test_split(
x,
y,
test_size = 0.2,
random_state = 42,
stratify= y
)
# creating the bayes model
model = MultinomialNB(alpha=1.0)
model.fit(x_train,y_train)
#make prediction
y_pred = model.predict(x_test)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 score :", f1_score(y_test, y_pred))

print(confusion_matrix(y_test, y_pred))
