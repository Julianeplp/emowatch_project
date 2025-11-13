"""
We used the RAVDESS Emotional speech audio dataset.

"The Ryerson Audio-Visual Database of Emotional Speech 
and Song (RAVDESS)" by Livingstone & Russo is licensed 
under CC BY-NA-SC 4.0.

"""
import pickle
import os
import numpy as np
from extract import extract_all

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import Perceptron
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

models = {"Logistic regression": LogisticRegression(),
          "SVC": SVC(),
          "Linear SVC": LinearSVC(),
          "Random Forest Classifier": RandomForestClassifier(),
          "K-Neighbors Classifier": KNeighborsClassifier(),
          "Gaussian NB": GaussianNB(),
          "Perceptron": Perceptron(),
          "SGD Classifier": SGDClassifier(),
          "Decision Tree Classifier": DecisionTreeClassifier()}


# Save the narrays for later so that we don't have to extract the features next time
def save_data():
    dataset_path = "../RAVDESS_AUDIO_DATASET/merged_audio_files/"
    features_list = []
    emotions_list = []

    print("Extracting features...")
    for file in os.listdir(dataset_path):
        emotion = int(file.split("-")[2])
        file_path = os.path.join(dataset_path, file)
        features = extract_all(file_path)
        features_list.append(features)
        emotions_list.append(emotion)
    features_narray = np.array(features_list)
    emotions_narray = np.array(emotions_list)

    with open("features_narray.pkl", "wb") as features_save:
        pickle.dump(features_narray, features_save)
    with open("emotions_narray.pkl", "wb") as emotions_save:
        pickle.dump(emotions_narray, emotions_save)
    features_save.close()
    emotions_save.close()



######################## MAIN PROGRAM #########################


#save_data()

with open("features_narray.pkl", "rb") as features_save:
    features_narray = pickle.load(features_save)
with open("emotions_narray.pkl", "rb") as emotions_save:
    emotions_narray = pickle.load(emotions_save)

print("Training the Random Forest classifier...")
X_train, X_test, y_train, y_test = train_test_split(features_narray, emotions_narray, test_size=0.2, stratify=emotions_narray)



rf = RandomForestClassifier(n_estimators=300,
    max_depth=20,
    min_samples_leaf=5,
    min_samples_split=10,
    max_features="sqrt",
    class_weight="balanced")
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print("Score: " + str(rf.score(X_test, y_test)))

print(classification_report(y_test, y_pred))




# This should save the trained ai
with open("ai.pkl", "wb") as ai_save:
    pickle.dump(rf, ai_save)


print("Model saved")
features_save.close()
emotions_save.close()



for model_name in models:
    print(model_name + " : ")
    model = models[model_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    accuracy = round(model.score(X_train, y_train) * 100, 2)
    print("=> Accuracy : " + str(accuracy) + "%")
