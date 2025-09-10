#Classify iris flowers into three species (Setosa, Versicolor, Virginica) based on 
#measurements of their petals and sepals.
import pandas as pd

data = pd.read_csv("IRIS.csv")
print("First 5 rows of the IRIS dataset: ")
print(data.head())

print("Colums: ",list(data.columns),"\n")

print("Information of dataset: ")
print(data.info(),"\n")

target_col = "species"

print("Class counts:")
print(data[target_col].value_counts())  #value_counts() : specifies hpw many types of flower are there




