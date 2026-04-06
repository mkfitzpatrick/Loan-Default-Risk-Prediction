import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
import sklearn.metrics as metrics


INFILE = "/Users/marykatefitzpatrick/Downloads/HMEQ_Loss.csv"
## read in dataset
df=pd.read_csv(INFILE)
#### printing and transposing for readability the first three rows of dataframe
print (df.head(3).T)
print (df.describe().T)
print (df.info())
#### check data types
print ("Data Types")
print ("----------")
print (df.dtypes)

#### put data types into separate lists
objList= []
intList=[]
floatList=[]
numList=[]
#### defining variables for our targets and for the data types within DF 
TARGET_F= "TARGET_BAD_FLAG"
TARGET_A="TARGET_LOSS_AMT"
dt = df.dtypes

for i in dt.index:
    print("here is i ....", i, "..... and here is the type", dt[i])
    if i in [(TARGET_F, TARGET_A)]: continue
    if dt[i] in (["object"]): objList.append(i)
    if dt [i] in (["float64"]): floatList.append(i)
    if dt[i] in (["int64"]): intList.append(i)
    if dt[i] in (["float64","int64"]):numList.append(i)

print ("OBJECTS")
print ("------")
for i in objList:
           print(i)
print ("-----------")


##printing unique values
for i in objList:
    print(i)
    print(df[i].unique())
#finding the most common value per record, how many are missing for cat variables
    g=df.groupby(i)
    print(g[i].count())
    print("MOST COMMON = ", df[i].mode() [0])
    print("MISSING = ", df[i].isna().sum() )

    print("\n\n")

##fix missing values and drop unfixed variable

for i in objList:
    if i not in df.columns: continue
    if df[i].isna().sum() == 0: continue
    print(i)
    print("HAS MISSING")
    NAME = "IMP_" + i
    print(NAME)
    df[NAME] = df[i]
    df[NAME] = df[NAME].fillna(df[NAME].mode()[0])
    print("variable", i, "has this many missing", df[i].isna().sum())
    print("variable", NAME, "has this many missing", df[NAME].isna().sum())
    g = df.groupby(NAME)
    print(g[NAME].count())
    print("\n\n")

# Ensure imputed categorical columns exist even if there were no missing values
for col in ["JOB", "REASON"]:
    imp_col = "IMP_" + col
    if col in df.columns and imp_col not in df.columns:
        df[imp_col] = df[col]

##DELETE ORIGINAL CLASS VARIABLES 
    for i in objList:
        if i not in [TARGET_F, TARGET_A]:
            if i in df.columns:
                df = df.drop(i, axis=1)



for i in ["IMP_JOB"] :
    print(i)
    print(df[i].unique())
    g=df.groupby(i)
    print(g[i].count())
    print("MOST COMMON = ", df[i].mode() [0])
    print("MISSING = ", df[i].isna().sum() )
    print("\n\n")

### ONE HOT ENCODING
for i in ["IMP_REASON", "IMP_JOB"]:
    thePrefix = "z_" + i
    y = pd.get_dummies(df[i], prefix=thePrefix, dummy_na=False, drop_first=True)
    y = y.astype(int)
    df = pd.concat([df, y], axis=1)
    df = df.drop(i, axis=1)

print ("INTEGER")
print ("------")
for i in intList:
           print(i)

print("\n\n")

print ("FLOAT")
print ("------")    
for i in floatList:
    print(i)
    print(df[i].unique())

    g=df.groupby(i)
    print(g[i].count())
    print("MOST COMMON = ", df[i].mode() [0])
    print("MISSING = ", df[i].isna().sum() )

 #   CREATING FLAG FOR MISSING VARIABLES
for i in ["DEBTINC", "CLNO", "NINQ", "CLAGE", "DELINQ", "DEROG", "YOJ", "VALUE", "MORTDUE"]:
    if df[i].isna().sum() == 0: continue

    FLAG = "M_" + i
    IMP = "IMP_" + i

    df[FLAG] = df[i].isna() + 0
    df[IMP] = df[i]
    df.loc[df[IMP].isna(), IMP] = df[i].median()

#  DELETE ORIGINAL NUMERIC VARIABLES AFTER IMPUTATION
    if i not in [TARGET_F, TARGET_A]:
        df = df.drop(i, axis=1)

print(df.head().T)

#### Visualizations
####Debt-to-Income Ratio (DEBTINC)
##import matplotlib.pyplot as plt
##import seaborn as sns
##
##plt.figure(figsize=(10,6))
##sns.histplot(data=df, x='IMP_DEBTINC', hue='TARGET_BAD_FLAG', bins=30, kde=False, palette=['green', 'red'])
##plt.title('Debt-to-Income Ratio by Default Status')
##plt.xlabel('Debt-to-Income Ratio (%)')
##plt.ylabel('Number of Borrowers')
##plt.legend(labels=['Repaid', 'Defaulted'])
##plt.grid(axis='y', linestyle='--', alpha=0.7)
##plt.tight_layout()
##plt.show()
##
#### Looking at the actual default rate at each DEBTINC level:
##df['DEBTINC_BIN'] = pd.cut(df['IMP_DEBTINC'], bins=[0, 20, 30, 35, 40, 45, 50, 60, 100])
##
##default_rates = df.groupby('DEBTINC_BIN')['TARGET_BAD_FLAG'].mean()
##
##default_rates.plot(kind='bar', color='mediumseagreen', edgecolor='black')
##plt.title("Loan Default Rate by Debt-to-Income Ratio")
##plt.ylabel("Default Rate (0 = Repaid, 1 = Defaulted)")
##plt.xlabel("Debt-to-Income Ratio Bins")
##plt.xticks(rotation=45)
##plt.tight_layout()
##plt.show()
##
##print(df['DEBTINC_BIN'].value_counts())
##
### boxplot: yoj vs default
##sns.boxplot(x='TARGET_BAD_FLAG', y='IMP_YOJ', data=df)
##plt.title('Years on Job vs Loan Default')
##plt.xlabel('Loan Default (1=Yes, 0=No)')
##plt.ylabel('Years on Job')
##plt.show()
##
##plt.figure()
##sns.boxplot(x='TARGET_BAD_FLAG', y='IMP_DELINQ', data=df)
##plt.title('Delinquency vs Loan Default')
##plt.xlabel('Loan Default (1=Yes, 0=No)')
##plt.ylabel('Delinquent Credit Lines')
##plt.tight_layout()
##plt.show()
##
##job_dummies = [col for col in df.columns if col.startswith('z_IMP_JOB_')]
##
##job_default_rates = {}
##
##for job in job_dummies:
##    default_rate = df[df[job] == 1]['TARGET_BAD_FLAG'].mean()
##    job_default_rates[job.replace("z_IMP_JOB_", "")] = default_rate
##
##job_df = pd.DataFrame.from_dict(job_default_rates, orient='index', columns=['Default Rate'])
##job_df = job_df.sort_values(by='Default Rate', ascending=False)
##
##job_df.plot(kind='bar', legend=False, color='indianred', edgecolor='black')
##plt.title("Loan Default Rate by Job Type")
##plt.ylabel("Default Rate")
##plt.xlabel("Job Type")
##plt.xticks(rotation=45, ha='right')
##plt.tight_layout()
##plt.show()

#splitting data into test/train
from sklearn.model_selection import train_test_split
X=df.copy()
X=X.drop(TARGET_F,axis=1)
X=X.drop(TARGET_A,axis=1)
Y=df[[TARGET_F,TARGET_A]]

# Drop all _BIN columns from X (Interval/categorical bins)
X = X.drop(columns=[col for col in X.columns if col.endswith('_BIN')])


X_train, X_test,Y_train,Y_test=train_test_split(X,Y, train_size=0.8,test_size=0.2,random_state=1)

print("FLAG DATA")
print("TRAINING = ", X_train.shape)
print("TEST = ", X_test.shape) 
#Decision Trees

from sklearn import tree
from sklearn.tree import _tree
from sklearn import metrics


fm01_Tree= tree.DecisionTreeClassifier(max_depth=5)
fm01_Tree=fm01_Tree.fit(X_train,Y_train[TARGET_F])

Y_Pred_train=fm01_Tree.predict(X_train)
Y_Pred_test=fm01_Tree.predict(X_test)

print("Accuracy Train:", metrics.accuracy_score(Y_train[TARGET_F],Y_Pred_train))
print("Accuracy Test:", metrics.accuracy_score(Y_test[TARGET_F],Y_Pred_test))

#probability
import matplotlib.pyplot as plt

train_probs=fm01_Tree.predict_proba(X_train)
p_train=train_probs[:,1]
print(p_train)

fpr_train,tpr_train,threshold=metrics.roc_curve(Y_train[TARGET_F],p_train)
roc_auc_train=metrics.auc(fpr_train,tpr_train)

test_probs=fm01_Tree.predict_proba(X_test)
p_test=test_probs[:,1]
print(p_test)

#Train/Test ROC
fpr_test,tpr_test,threshold=metrics.roc_curve(Y_test[TARGET_F],p_test)
roc_auc_test=metrics.auc(fpr_test,tpr_test)

fpr_tree=fpr_test
tpr_tree=tpr_test
auc_tree=roc_auc_test

fpr_tree_train = fpr_train
tpr_tree_train = tpr_train
auc_tree_train = roc_auc_train

##plt.title('TREE ROC CURVE')
##plt.plot(fpr_train,tpr_train, 'b', label= 'AUC TRAIN %0.2f'% roc_auc_train)
##plt.plot(fpr_test,tpr_test, 'b', label= 'AUC TEST= %0.2f'% roc_auc_test)
##plt.legend(loc='lower right')
##plt.plot([0,1],[0,1],'r--')
##plt.xlim([0,1])
##plt.ylim([0,1])
##plt.ylabel('True Positive Rate')
##plt.xlabel('False Positive Rate')
##plt.show()

feature_cols=list(X.columns.values)

def getTreeVars(TREE,varNames):
    tree_=TREE.tree_
    varName=[ varNames[i] if i != _tree.TREE_UNDEFINED else "undefined!" for i in tree_.feature]

    nameSet=set()
    for i in tree_.feature:
        if i != _tree.TREE_UNDEFINED:
            nameSet.add(i)
    nameList=list(nameSet)
    parameter_list=list()
    for i in nameList:
        parameter_list.append(varNames[i])
    return parameter_list

vars_tree_flag=getTreeVars(fm01_Tree,feature_cols)
for i in vars_tree_flag:
    print(i)
    

tree.export_graphviz(fm01_Tree,out_file="tree_f.txt",filled=True,rounded=True, feature_names=feature_cols,impurity=False,class_names=["Good","Bad"])


#Decision Tree for Loss Amount
import math

feature_cols = list(X.columns.values)

F = ~Y_train[TARGET_A].isna()
W_train = X_train[F].copy()         
Z_train = Y_train[F][TARGET_A].copy()

F = ~Y_test[TARGET_A].isna()
W_test = X_test[F].copy()
Z_test = Y_test[F][TARGET_A].copy()

print(Z_train.describe())
print(Z_test.describe())
print("\n\n\n")

amt_m01_Tree = tree.DecisionTreeRegressor(max_depth=4)
amt_m01_Tree = amt_m01_Tree.fit(W_train, Z_train)

Z_Pred_train = amt_m01_Tree.predict(W_train)
Z_Pred_test = amt_m01_Tree.predict(W_test)

RMSE_TRAIN = math.sqrt(metrics.mean_squared_error(Z_train, Z_Pred_train))
RMSE_TEST = math.sqrt(metrics.mean_squared_error(Z_test, Z_Pred_test))

print("TREE RMSE Train:", RMSE_TRAIN)
print("TREE RMSE Test:", RMSE_TEST)

vars_tree_amt = getTreeVars(amt_m01_Tree, feature_cols)
for i in vars_tree_amt:
    print(i)

RMSE_TREE = RMSE_TEST

tree.export_graphviz(amt_m01_Tree, out_file="tree_amt.txt", filled=True, rounded=True, feature_names=feature_cols, impurity=False, precision=0)

#Get rid of outliers

F=Z_train>50000
Z_train.loc[F]=50000

F=Z_test>50000
Z_test.loc[F]=50000

print(Z_train.describe())
print(Z_test.describe())
print("\n\n\n")


#Random Forest
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from operator import itemgetter


def getEnsembleTreeVars( ENSTREE, varNames ) :
    importance = ENSTREE.feature_importances_
    index = np.argsort(importance)
    theList = []
    for i in index :
        imp_val = importance[i]
        if imp_val > np.average( ENSTREE.feature_importances_ ) :
            v = int( imp_val / np.max( ENSTREE.feature_importances_ ) * 100 )
            theList.append( ( varNames[i], v ) )
    theList = sorted(theList,key=itemgetter(1),reverse=True)
    return theList


fm01_RF = RandomForestClassifier( n_estimators = 100, random_state=1 )
fm01_RF = fm01_RF.fit( X_train, Y_train[ TARGET_F ] )

Y_Pred_train = fm01_RF.predict(X_train)
Y_Pred_test = fm01_RF.predict(X_test)

print("\n====================\n")
print("RANDOM FOREST")
print("Probability of crash")
print("Accuracy Train:",metrics.accuracy_score(Y_train[TARGET_F], Y_Pred_train))
print("Accuracy Test:",metrics.accuracy_score(Y_test[TARGET_F], Y_Pred_test))
print("\n")

train_probs=fm01_RF.predict_proba(X_train)
p_train=train_probs[:,1]
fpr_train,tpr_train,threshold=metrics.roc_curve(Y_train[TARGET_F],p_train)
roc_auc_train=metrics.auc(fpr_train,tpr_train)

test_probs=fm01_RF.predict_proba(X_test)
p_test=test_probs[:,1]
fpr_test,tpr_test,threshold=metrics.roc_curve(Y_test[TARGET_F],p_test)
roc_auc_test=metrics.auc(fpr_test,tpr_test)

fpr_rf=fpr_test
tpr_rf=tpr_test
auc_rf=roc_auc_test

fpr_rf_train = fpr_train
tpr_rf_train = tpr_train
auc_rf_train = roc_auc_train

feature_cols=list(X.columns.values)
vars_rf_flag = getEnsembleTreeVars(fm01_RF,feature_cols)
for i in vars_rf_flag:
    print(i)

##plt.title('RANDOM FOREST ROC CURVE')
##plt.plot(fpr_rf_train,tpr_rf_train, 'g', label= 'AUC TRAIN %0.2f'% roc_auc_train)
##plt.plot(fpr_rf,tpr_rf, 'g', label= 'AUC TEST= %0.2f'% roc_auc_test)
##plt.legend(loc='lower right')
##plt.plot([0,1],[0,1],'r--')
##plt.xlim([0,1])
##plt.ylim([0,1])
##plt.ylabel('True Positive Rate')
##plt.xlabel('False Positive Rate')
##plt.show()

amt_m01_RF = RandomForestRegressor(n_estimators = 100, random_state=1)
amt_m01_RF = amt_m01_RF.fit( W_train, Z_train )

Z_Pred_train = amt_m01_RF.predict(W_train)
Z_Pred_test  = amt_m01_RF.predict(W_test)

RMSE_TRAIN = math.sqrt( metrics.mean_squared_error(Z_train, Z_Pred_train))
RMSE_TEST  = math.sqrt( metrics.mean_squared_error(Z_test,  Z_Pred_test ))

print("RF RMSE Train:", RMSE_TRAIN)
print("RF RMSE Test:",  RMSE_TEST )

RMSE_RF = RMSE_TEST

feature_cols = list( X.columns.values )
vars_RF_amt = getEnsembleTreeVars( amt_m01_RF, feature_cols )

#Gradient Boosting

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

fm01_GB = GradientBoostingClassifier(random_state=1)
fm01_GB = fm01_GB.fit(X_train, Y_train[TARGET_F])

Y_Pred_train = fm01_GB.predict(X_train)
Y_Pred_test = fm01_GB.predict(X_test)

print("====================")
print("GRADIENT BOOSTING")
print("Probability of crash")
print("Accuracy Train:", metrics.accuracy_score(Y_train[TARGET_F], Y_Pred_train))
print("Accuracy Test:", metrics.accuracy_score(Y_test[TARGET_F], Y_Pred_test))
print("\n")

probs = fm01_GB.predict_proba(X_train)
p1 = probs[:,1]
fpr_train, tpr_train, threshold = metrics.roc_curve(Y_train[TARGET_F], p1)
roc_auc_train = metrics.auc(fpr_train, tpr_train)

probs = fm01_GB.predict_proba(X_test)
p1 = probs[:,1]
fpr_test, tpr_test, threshold = metrics.roc_curve(Y_test[TARGET_F], p1)
roc_auc_test = metrics.auc(fpr_test, tpr_test)

fpr_GB = fpr_test
tpr_GB = tpr_test
auc_GB = roc_auc_test

fpr_GB_train = fpr_train
tpr_GB_train = tpr_train
auc_GB_train = roc_auc_train

feature_cols = list(X.columns.values)
vars_GB_flag = getEnsembleTreeVars(fm01_GB, feature_cols)

for i in vars_GB_flag:
    print(i)

##plt.title('GB ROC CURVE')
##plt.plot(fpr_train,tpr_train, 'b', label= 'AUC TRAIN %0.2f'% roc_auc_train)
##plt.plot(fpr_test,tpr_test, 'b', label= 'AUC TEST= %0.2f'% roc_auc_test)
##plt.legend(loc='lower right')
##plt.plot([0,1],[0,1],'r--')
##plt.xlim([0,1])
##plt.ylim([0,1])
##plt.ylabel('True Positive Rate')
##plt.xlabel('False Positive Rate')
##plt.show()

amt_m01_GB = GradientBoostingRegressor(random_state=1)
amt_m01_GB = amt_m01_GB.fit(W_train, Z_train)

Z_Pred_train = amt_m01_GB.predict(W_train)
Z_Pred_test = amt_m01_GB.predict(W_test)

RMSE_TRAIN = math.sqrt(metrics.mean_squared_error(Z_train, Z_Pred_train))
RMSE_TEST = math.sqrt(metrics.mean_squared_error(Z_test, Z_Pred_test))

print("GB RMSE Train:", RMSE_TRAIN)
print("GB RMSE Test:", RMSE_TEST)

RMSE_GB = RMSE_TEST

feature_cols = list(X.columns.values)
vars_GB_amt = getEnsembleTreeVars(amt_m01_GB, feature_cols)

for i in vars_GB_amt:
    print(i)

#All 3 models ROC

##plt.title('MODELS ROC CURVE')
##plt.plot(fpr_tree,tpr_tree, label= 'AUC TREE %0.2f'% auc_tree, color="red")
##plt.plot(fpr_GB,tpr_GB, label= 'AUC GB %0.2f'% auc_GB, color="blue")
##plt.plot(fpr_rf,tpr_rf, label= 'AUC RF= %0.2f'% auc_rf, color="green")
##plt.legend(loc='lower right')
##plt.plot([0,1],[0,1],'r--')
##plt.xlim([0,1])
##plt.ylim([0,1])
##plt.ylabel('True Positive Rate')
##plt.xlabel('False Positive Rate')
##plt.show()

###ASSIGNMENT 3
print("ASSIGNMENT 3")

import warnings
warnings.filterwarnings("ignore")

#Logistic Regression for all variables



X = df.copy().drop([TARGET_F, TARGET_A], axis=1)
Y = df[TARGET_F]

X_train_all = X_train.copy()
X_test_all = X_test.copy()
Y_train_all = Y_train[TARGET_F]
Y_test_all = Y_test[TARGET_F]


logit_all = LogisticRegression()
logit_all.fit(X_train_all, Y_train_all)

# Coefficients
coef_dict_all = {"INTERCEPT": logit_all.intercept_[0]}
for coef, feat in zip(logit_all.coef_[0], X_train_all.columns):
    coef_dict_all[feat] = coef
print("LOGISTIC REGRESSION (ALL VARIABLES) COEFFICIENTS")
for k, v in coef_dict_all.items():
    print(f"{k} = {v}")

# Predict on train/test
PRED_PROB_train = logit_all.predict_proba(X_train_all)[:, 1]
PRED_PROB_test = logit_all.predict_proba(X_test_all)[:, 1]
PRED_FLAG_train = logit_all.predict(X_train_all)
PRED_FLAG_test = logit_all.predict(X_test_all)

# Metrics
fpr_all_train, tpr_all_train, _ = metrics.roc_curve(Y_train_all, PRED_PROB_train)
fpr_all_test, tpr_all_test, _ = metrics.roc_curve(Y_test_all, PRED_PROB_test)
auc_all_train = metrics.auc(fpr_all_train, tpr_all_train)
auc_all_test = metrics.auc(fpr_all_test, tpr_all_test)
acc_all_train = metrics.accuracy_score(Y_train_all, PRED_FLAG_train)
acc_all_test = metrics.accuracy_score(Y_test_all, PRED_FLAG_test)

print("TRAIN Accuracy (All Vars):", acc_all_train)
print("TEST Accuracy (All Vars):", acc_all_test)
print("TRAIN AUC (All Vars):", auc_all_train)
print("TEST AUC (All Vars):", auc_all_test)

#Plot ROC CURVE FOR ALL VARIABLES 
plt.figure(figsize=(8, 6))
plt.plot(fpr_all_train, tpr_all_train, 'b--', label='Train AUC = %0.2f' % auc_all_train)
plt.plot(fpr_all_test, tpr_all_test, 'g-', label='Test AUC = %0.2f' % auc_all_test)
plt.plot([0, 1], [0, 1], 'r--')
plt.title('Logistic Regression ROC Curve - All Variables')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



##Logistic Regression for Decision Tree Variables
# Use decision tree-selected variable list: vars_tree_flag
x_train_tree = X_train[vars_tree_flag]
x_test_tree = X_test[vars_tree_flag]
y_train_tree = Y_train[TARGET_F]
y_test_tree = Y_test[TARGET_F]

# Fit model
logit_tree = LogisticRegression()
logit_tree.fit(x_train_tree, y_train_tree)

# Coefficients
coef_dict_tree = {"INTERCEPT": logit_tree.intercept_[0]}
for coef, feat in zip(logit_tree.coef_[0], vars_tree_flag):
    coef_dict_tree[feat] = coef
print("LOGISTIC REGRESSION (TREE VARS) COEFFICIENTS")
for k, v in coef_dict_tree.items():
    print(f"{k} = {v}")

# Predict on train/test
PRED_PROB_train_tree = logit_tree.predict_proba(x_train_tree)[:, 1]
PRED_PROB_test_tree = logit_tree.predict_proba(x_test_tree)[:, 1]
PRED_FLAG_train_tree = logit_tree.predict(x_train_tree)
PRED_FLAG_test_tree = logit_tree.predict(x_test_tree)

# Metrics
fpr_tree_train, tpr_tree_train, _ = metrics.roc_curve(y_train_tree, PRED_PROB_train_tree)
fpr_tree_test, tpr_tree_test, _ = metrics.roc_curve(y_test_tree, PRED_PROB_test_tree)
auc_tree_train = metrics.auc(fpr_tree_train, tpr_tree_train)
auc_tree_test = metrics.auc(fpr_tree_test, tpr_tree_test)
acc_tree_train = metrics.accuracy_score(y_train_tree, PRED_FLAG_train_tree)
acc_tree_test = metrics.accuracy_score(y_test_tree, PRED_FLAG_test_tree)

print("TRAIN Accuracy (Tree Vars):", acc_tree_train)
print("TEST Accuracy (Tree Vars):", acc_tree_test)
print("TRAIN AUC (Tree Vars):", auc_tree_train)
print("TEST AUC (Tree Vars):", auc_tree_test)

#Plot
plt.figure(figsize=(8, 6))
plt.plot(fpr_tree_train, tpr_tree_train, 'b--', label='Train AUC = %0.2f' % auc_tree_train)
plt.plot(fpr_tree_test, tpr_tree_test, 'g-', label='Test AUC = %0.2f' % auc_tree_test)
plt.plot([0, 1], [0, 1], 'r--')
plt.title('Logistic Regression ROC Curve - Decision Tree Variables')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


#Logistic Regression of Random Forest

# Use random forest tree-selected variable list: vars_rf_flag

vars_rf_flag_names = [var[0] for var in vars_rf_flag]

x_train_rf = X_train[vars_rf_flag_names]
x_test_rf = X_test[vars_rf_flag_names]
y_train_rf = Y_train[TARGET_F]
y_test_rf = Y_test[TARGET_F]

# Fit model
logit_rf = LogisticRegression()
logit_rf.fit(x_train_rf, y_train_rf)

# Coefficients
coef_dict_rf = {"INTERCEPT": logit_rf.intercept_[0]}
for coef, feat in zip(logit_rf.coef_[0], vars_rf_flag_names):
    coef_dict_rf[feat] = coef
print("LOGISTIC REGRESSION (RF VARS) COEFFICIENTS")
for k, v in coef_dict_rf.items():
    print(f"{k} = {v}")

# Predict on train/test
PRED_PROB_train_rf = logit_rf.predict_proba(x_train_rf)[:, 1]
PRED_PROB_test_rf = logit_rf.predict_proba(x_test_rf)[:, 1]
PRED_FLAG_train_rf = logit_rf.predict(x_train_rf)
PRED_FLAG_test_rf = logit_rf.predict(x_test_rf)

# Metrics



fpr_rf_train, tpr_rf_train, _ = metrics.roc_curve(y_train_rf, PRED_PROB_train_rf)
fpr_rf_test, tpr_rf_test, _ = metrics.roc_curve(y_test_rf, PRED_PROB_test_rf)
auc_rf_train = metrics.auc(fpr_rf_train, tpr_rf_train)
auc_rf_test = metrics.auc(fpr_rf_test, tpr_rf_test)
acc_rf_train = metrics.accuracy_score(y_train_rf, PRED_FLAG_train_rf)
acc_rf_test = metrics.accuracy_score(y_test_rf, PRED_FLAG_test_rf)

print("TRAIN Accuracy (rf Vars):", acc_rf_train)
print("TEST Accuracy (rf Vars):", acc_rf_test)
print("TRAIN AUC (rf Vars):", auc_rf_train)
print("TEST AUC (rf Vars):", auc_rf_test)

# Plot
plt.figure(figsize=(8, 6))
plt.plot(fpr_rf_train, tpr_rf_train, 'b--', label='Train AUC = %0.2f' % auc_rf_train)
plt.plot(fpr_rf_test, tpr_rf_test, 'g-', label='Test AUC = %0.2f' % auc_rf_test)
plt.plot([0, 1], [0, 1], 'r--')
plt.title('Logistic Regression ROC Curve - Decision rf Variables')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#Logistic Regression for Stepwise Selection
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import matplotlib.pyplot as plt
import pandas as pd


U_train = X_train[vars_tree_flag]
stepVarNames = list(U_train.columns.values)
maxCols = U_train.shape[1]


sfs = SFS(
    LogisticRegression(solver='newton-cg', max_iter=100),
    k_features=(1, maxCols),
    forward=True,
    floating=True,
    scoring='roc_auc',
    cv=2
)
sfs.fit(U_train.values, Y_train[TARGET_F].values)


plot_sfs(sfs.get_metric_dict(), kind=None)
plt.title('Default Probability Sequential Forward Selection (w. StdErr)')
plt.grid()
plt.show()


dfm = pd.DataFrame.from_dict(sfs.get_metric_dict()).T
dfm = dfm[['feature_names', 'avg_score']]
dfm.avg_score = dfm.avg_score.astype(float)

print("DFM SHAPE:", dfm.shape)
print(dfm.head())

print(" ................... ")
maxIndex = dfm.avg_score.argmax()
print("argmax:")
print(dfm.iloc[maxIndex])
print(" ................... ")

stepVars = dfm.iloc[maxIndex].feature_names


finalStepVars = [stepVarNames[int(i)] for i in stepVars]

print("Final Selected Variables:")
for var in finalStepVars:
    print(var)

# 6. Fit Logistic Regression on selected vars
U_train_final = X_train[finalStepVars]
U_test_final = X_test[finalStepVars]

CLM = LogisticRegression(solver='newton-cg', max_iter=1000)
CLM.fit(U_train_final, Y_train[TARGET_F])

# 7. Define helper functions
def getProbAccuracyScores(NAME, MODEL, X, Y):
    pred = MODEL.predict(X)
    probs = MODEL.predict_proba(X)
    acc_score = metrics.accuracy_score(Y, pred)
    p1 = probs[:, 1]
    fpr, tpr, _ = metrics.roc_curve(Y, p1)
    auc = metrics.auc(fpr, tpr)
    return [NAME, acc_score, fpr, tpr, auc]

def print_ROC_Curve(TITLE, LIST):
    plt.figure(figsize=(6, 4))
    plt.title(TITLE)
    for res in LIST:
        NAME, _, fpr, tpr, auc = res
        plt.plot(fpr, tpr, label=f"AUC {NAME}: {auc:.2f}")
    plt.legend(loc='lower right')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.grid(True)
    plt.show()

def print_Accuracy(title, results):
    for res in results:
        print(f"{title} - {res[0]}: Accuracy = {res[1]:.4f}")

# 8. Evaluate results
WHO = "REG_STEPWISE"
TRAIN_CLM = getProbAccuracyScores(WHO + "_Train", CLM, U_train_final, Y_train[TARGET_F])
TEST_CLM = getProbAccuracyScores(WHO, CLM, U_test_final, Y_test[TARGET_F])

print_ROC_Curve(WHO, [TRAIN_CLM, TEST_CLM])
print_Accuracy("CLASSIFICATION ACCURACY", [TRAIN_CLM, TEST_CLM])


## Gradient Boosting

WHO = "REG_GB"


print("\n\n")
GB_flag = []
for i in vars_GB_flag :
    print(i)
    theVar = i[0]
    GB_flag.append( theVar )

print("\n\n")
GB_amt = []
for i in vars_GB_amt :
    print(i)
    theVar = i[0]
    GB_amt.append( theVar )


CLM = LogisticRegression( solver='newton-cg', max_iter=1000 )
CLM = CLM.fit( X_train[GB_flag], Y_train[ TARGET_F ] )

TRAIN_CLM = getProbAccuracyScores( WHO + "_Train", CLM, X_train[GB_flag], Y_train[ TARGET_F ] )
TEST_CLM = getProbAccuracyScores( WHO, CLM, X_test[GB_flag], Y_test[ TARGET_F ] )

print_ROC_Curve( WHO, [ TRAIN_CLM, TEST_CLM ] ) 
print_Accuracy( WHO + " CLASSIFICATION ACCURACY", [ TRAIN_CLM, TEST_CLM ] )

# ========== LINEAR REGRESSION MODELS ==========
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import math


vars_RF_amt_names = [v[0] if isinstance(v, tuple) else v for v in vars_RF_amt]
vars_GB_amt_names = [v[0] if isinstance(v, tuple) else v for v in vars_GB_amt]

rmse_results = {}

def run_linear_model(name, features, X_train, X_test, y_train, y_test):
    model = LinearRegression()
    model.fit(X_train[features], y_train)
    pred_train = model.predict(X_train[features])
    pred_test = model.predict(X_test[features])
    rmse_train = math.sqrt(mean_squared_error(y_train, pred_train))
    rmse_test = math.sqrt(mean_squared_error(y_test, pred_test))
    print(f"{name} RMSE Train: {rmse_train:.2f}")
    print(f"{name} RMSE Test:  {rmse_test:.2f}")
    rmse_results[name] = rmse_test
    return model

model_all = run_linear_model("ALL", W_train.columns.tolist(), W_train, W_test, Z_train, Z_test)
model_tree = run_linear_model("TREE", vars_tree_amt, W_train, W_test, Z_train, Z_test)
model_rf = run_linear_model("RF", vars_RF_amt_names, W_train, W_test, Z_train, Z_test)
model_gb = run_linear_model("GB", vars_GB_amt_names, W_train, W_test, Z_train, Z_test)
model_step = run_linear_model("STEPWISE", finalStepVars, W_train, W_test, Z_train, Z_test)

print("\nTest RMSE Comparison:")
for k, v in rmse_results.items():
    print(f"{k}: {v:.2f}")

# Print coefficients from one model (ALL)
print("\n--- Coefficients (All Vars) ---")
print("Intercept:", model_all.intercept_)
for col, coef in zip(W_train.columns, model_all.coef_):
    print(f"{col}: {coef:.2f}")

##LOGISTIC REGRESSION: COMBINED ROC CURVES 

plt.figure(figsize=(8, 6))
plt.plot(fpr_all_test, tpr_all_test, label=f"All Vars (AUC = {auc_all_test:.2f})")
plt.plot(fpr_tree_test, tpr_tree_test, label=f"Tree Vars (AUC = {auc_tree_test:.2f})")
plt.plot(fpr_rf_test, tpr_rf_test, label=f"RF Vars (AUC = {auc_rf_test:.2f})")
plt.plot(TEST_CLM[2], TEST_CLM[3], label=f"Stepwise (AUC = {TEST_CLM[4]:.2f})")
plt.plot(fpr_GB, tpr_GB, label=f"GB Vars (AUC = {auc_GB:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curves - Logistic Models')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

##SUMMARY TABLE FOR LOGISTIC MODELS
log_results = pd.DataFrame({
    "Model": ["All Vars", "Tree", "Random Forest", "Stepwise", "Gradient Boosting"],
    "Accuracy (Test)": [
        acc_all_test, acc_tree_test, acc_rf_test, TEST_CLM[1], acc_rf_test
    ],
    "AUC (Test)": [
        auc_all_test, auc_tree_test, auc_rf_test, TEST_CLM[4], auc_GB
    ]
})

print("\n--- Logistic Regression Summary ---")
print(log_results)


