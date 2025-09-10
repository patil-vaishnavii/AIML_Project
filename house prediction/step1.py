from sklearn.impute import SimpleImputer
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error



data = pd.read_csv("D:\\CODEXINTERN\\house prediction\\Housing.csv")

print(data.head())
print(data.describe())

data.hist(figsize = (10,8), bins = 15)
plt.suptitle("House Componants", fontsize=16)
plt.show()

sns.pairplot(data[['price', 'area', 'bathrooms', 'bedrooms']], diag_kind="kde")

plt.suptitle("Scatter Plots for House Price Prediction", y=1.02)
plt.show()


plt.figure(figsize = (6,4))
sns.boxplot(y = data['price'])
plt.title("House Price Distribution")
plt.show()

#step 3:

print(data.isnull().sum())

num_cols = data.select_dtypes(include = ['number']).columns

imputer  = SimpleImputer(strategy = 'mean')
data[num_cols]= imputer.fit_transform(data[num_cols])



x = data.drop('price' , axis = 1)
y = data['price']

x_num = x.select_dtypes(include = ['int64' , 'float64'])
x_num = x_num.fillna(x_num.mean())

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_num)

#step 4:
x_train , x_test , y_train , y_test = train_test_split(x_scaled , y ,test_size = 0.2 , random_state = 42)


model = LinearRegression()
model.fit(x_train , y_train)

#step 5 :
y_pred = model.predict(x_test)
mean_square_error = mean_squared_error(y_test , y_pred)
print("Mean Squared Error: ",mean_square_error)

print("First 10 Predictions :" , y_pred[:10])
print("Actual Prices: ",y_test[:10].values)





