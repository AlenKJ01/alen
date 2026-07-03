import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import accuracy_score,classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

data = pd.read_csv('telecomchurn.csv')

data.drop(columns=['customerID'],inplace=True)

data['TotalCharges'] = pd.to_numeric(data['TotalCharges'],errors='coerce')

data['TotalCharges'].fillna(data['TotalCharges'].mean(), inplace=True)

plt.figure(figsize=(8,6))
sns.countplot(x='Churn',data=data)
plt.title('Churn Distribution')
plt.show()

data['Churn'].value_counts(normalize=True)

churn_rate = (data['Churn'].value_counts(normalize=True)['Yes']) * 100
print(f'Churn Rate : {churn_rate:.2f} %')

for col in ['tenure','MonthlyCharges','TotalCharges']:
    plt.figure(figsize=(8,4))
    sns.histplot(data=data, x=col, hue='Churn', kde=True, multiple="layer", alpha=0.5)
    plt.title(f'Distribution of {col} by churn')
    plt.show()

plt.figure(figsize=(8,6))
sns.boxplot(x='Churn',y='MonthlyCharges',data=data)
plt.title('Monthly Charges by Churn')
plt.show()

plt.figure(figsize=(12,6))
df=data.select_dtypes(include=('float64','int64'))
sns.heatmap(df.corr(),annot=True,cmap='coolwarm',linewidth=5)
plt.title('Correlation Heatmap')
plt.show()

categorical_columns = data.select_dtypes(include=['object']).columns
categorical_columns

y = data['Churn'] #save the target variable before encoding other categorical variables

categorical_columns = data.select_dtypes(include=['object']).columns #categorical variables need to be converted in numerical format for modelling purposes

label_encoder = LabelEncoder()

for col in categorical_columns: #apply label encoding for binary categorical column and one hot encoding for others
    if col != 'Churn': #skip the target variable
        if data[col].nunique() == 2:
            data[col] = label_encoder.fit_transform(data[col]) #apply label encoding for binary columns
        else:
            dummies = pd.get_dummies(data[col],prefix=col,drop_first=False) # apply one hot coding for non binary columns
            data = pd.concat([data, dummies], axis=1)
            if col in data.columns:
                data.drop(col,axis=1, inplace=True)

data['Churn'] = label_encoder.fit_transform(y)

data['AVGMonthlyCharge'] = data['MonthlyCharges'] / (data['tenure'] + 1)

data['TenureGroup'] = pd.cut(data['tenure'],bins=[0,12,24,48,60,72],labels=['0-12','12-24','24-48','48-60','60+'])

numerical_columns = data.select_dtypes(include=['int64','float64']).columns

scaler = MinMaxScaler()
data[numerical_columns] = scaler.fit_transform(data[numerical_columns])

data.drop(columns=['TenureGroup'])

dummies = pd.get_dummies(data['TenureGroup'], prefix= 'TenureGroup',drop_first=True)
data = pd.concat([data,dummies],axis=1)

x = data.drop(columns='Churn')
y = data['Churn']

x = x.drop(columns=['TenureGroup'])

smote = SMOTE(random_state=42)
x_resampled, y_resampled = smote.fit_resample(x,y)
x_train, x_test, y_train, y_test = train_test_split(x_resampled, y_resampled,test_size=0.2, random_state=42)
print(f'\n Training set size : {x_train.shape}\n Testing set size : {x_test.shape}')

models = {
    'RandomForest': {
        'model' : RandomForestClassifier(random_state=42),
        'param_grid' : {
            'n_estimators'      :[50, 100, 150, 200],
            'max_depth'         :[None, 10, 20, 30],
            'max_features'      :['auto', 'sqrt', 'log2'],
            'min_samples_split' :[2, 3, 4, 5, 6] 
        }
    },
    'KNN' : {
        'model' : KNeighborsClassifier(),
        'param_grid' :{
            'n_neighbors' : [3, 5, 7, 9],
            'weights'      : ['uniform', 'distance'],
            'p'            : [1,2]
        }
    },
    'DecisionTree' : {
        'model' : DecisionTreeClassifier(random_state=42),
        'param_grid' : {
            'max_depth'      : [None, 10, 20, 30],
            'min_samples_split' : [2, 3, 4, 5, 6]
        }
    },
    'NaiveBayes' : {
        'model' : GaussianNB(),
        'param_grid' : {}
    },
    'LogisticRegression' : {
        'model' : LogisticRegression(max_iter=1000, random_state=45),
        'param_grid' : {
            'C'       : [0.01, 0.1, 1, 10, 100],
            'penalty' : ['l2']
        }
    }
}
best_model = None
best_score = 0
best_params = {}

for model_name, model_info in models.items():
    grid_search = GridSearchCV(estimator=model_info['model'],param_grid=model_info['param_grid'], cv=5, n_jobs=-1, verbose=2, scoring='accuracy')
    grid_search.fit(x_train, y_train)
    if grid_search.best_score_ > best_score:
        best_score = grid_search.best_score_
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
    print(f'\n{model_name} Best Parameters : {grid_search.best_params_}')
    print(f'\n{model_name} Best Cross Validation accuracy : {grid_search.best_score_}')

print('\nBest Model : ', type(best_model).__name__)
print('Best Parameters : ', best_params)
print('Best Cross Validation Accuracy : ', best_score)

y_pred = best_model.predict(x_test)
test_accuracy = accuracy_score(y_test, y_pred)

print("Accuracy_score:",test_accuracy)
print('classification_report',classification_report(y_test,y_pred))