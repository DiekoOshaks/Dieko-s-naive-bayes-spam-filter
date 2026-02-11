import pandas as pd 
import numpy as np
df = pd.read_csv('emails.csv')

# verifying data
# print(df.shape)
# print(df.head())

#drop email column
email_ids = df.iloc[:, 0]
x = df.iloc[:,1:-1]
y = df.iloc[:,-1]

print(x.shape)
print(y.shape)

# conversion to numpy arraya
x = x.values
y= y.values

#making sure labels are binary
print (np.unique(y))

# making sure x values are positive integers
print(x.min(), x.max())

# training and splitting
np.random.seed(42)
indices = np.random.permutation(len(x))
split = int(0.8 * len (x))
train_idx = indices[:split]
test_idx = indices[split:]

x_train,x_test = x[train_idx], x[test_idx]
y_train,y_test = y[train_idx], y[test_idx]
# verifying
# print(x_train.shape,x_test.shape)
# print(y_train.shape,y_test.shape)

# separating spam and ham
x_train_spam = x_train[y_train == 1]
x_train_ham = x_train[y_train == 0]
#verifying
# print(x_train_spam.shape)
# print(x_train_ham.shape)

# calculatibg prior classes 
num_spam = x_train_spam.shape[0]
num_ham =x_train_ham.shape[0]
num_total = x_train.shape[0]
prior_spam = num_spam/ num_total
prior_ham = num_ham/ num_total
# verifying sum of probabilities = 1
print(prior_ham + prior_spam)

#counting total words
total_words_spam = x_train_spam.sum()
total_words_ham = x_train_ham.sum()

words_count_spam = x_train_spam.sum(axis=0)
words_count_ham = x_train_ham.sum(axis=0)
#print(words_count_ham.shape) 

# smoothing likelihoods
V = x_train.shape[1]
alpha = 1
prob_word_given_spam = (words_count_spam + alpha )/ (total_words_spam + alpha * V)
prob_word_given_ham = (words_count_ham + alpha)/ (total_words_ham + alpha * V)
# conversion to log probabilities
log_prob_word_given_spam = np.log(prob_word_given_spam)
log_prob_word_given_ham = np.log(prob_word_given_ham)

log_prior_spam = np.log(prior_spam)
log_prior_ham = np.log(prior_ham)

# prediction
def predict_email(x):
       spam_score = log_prior_spam + np.dot(x, log_prob_word_given_spam)
       ham_score = log_prior_ham + np.dot(x, log_prob_word_given_ham)
       return 1 if spam_score > ham_score else 0
#predicting all emails
y_pred = np.array([predict_email(x) for x in x_test])
#accuracy
accuracy = np.mean(y_pred == y_test)
print("Accuracy:", accuracy)





