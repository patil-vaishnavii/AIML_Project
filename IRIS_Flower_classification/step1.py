#Load the dataset and explore it visually (scatter plots or histograms).

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

data = pd.read_csv("D:\\CODEXINTERN\\IRIS_Flower_classification\\IRIS.csv")

print(data.head())

print(data.describe())
#histograms

data.hist(figsize = (10,8), bins = 15)
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()

#Scatter Plot
sns.pairplot(data,hue="species")
plt.suptitle("Scatter Plots")
plt.show()

#Boxplots
plt.figure(figsize = (12,8))
for i , column in enumerate(data.columns[:-1],1):
    plt.subplot(2,2,i)
    sns.boxplot(x = "species", y = column,data = data)
    plt.title(f"{column} by species")
plt.tight_layout()
plt.show()

#Correlation Heatmap
plt.figure(figsize = (6,4))
sns.heatmap(data.drop("species", axis = 1).corr(),annot = True,cmap="coolwarm")
plt.title("Feature Correletion Heatmap")
plt.show()


# Training and testing
x = data.drop('species',axis=1)
y = data['species']

x_train, x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

print("Training set size: ",x_train.shape)
print("Test set size: ",x_test.shape)

# Logistic Regression
logis_reg = LogisticRegression(max_iter=200)
logis_reg.fit(x_train,y_train) 

#Predictions
y_pred = logis_reg.predict(x_test)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print(classification_report(y_test,y_pred))

cm = confusion_matrix(y_test,y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm , annot = True, cmap = "Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()