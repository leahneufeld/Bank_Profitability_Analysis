#Leah Neufeld
#ql23ls@brocku.ca
#8176778

#-------------------------
# STAT3P82: FINAL PROJECT 
#-------------------------

#---------------------------------------
#PART A: LOAD AND PREPARE THE DATA
#---------------------------------------
#load the data
data = read.csv(file.choose())

#look at the dataset
#	Examine the first six rows of the data set to help understand how the information is organized.
head(data)
#To look at all the names
names(data)
#dim()- gives the number of rows and columns (Rows = banks; columns = financial characteristics)
dim(data)

#Our goal is to predict bank profitability (ROA)
#Variables
# ROA     = Return on Assets (Y)
# NCLNLSR = Noncurrent Loans Ratio
# EQTOT   = Total Equity
# ASSET   = Total Assets
#Credit risk, capitalization, and bank size are our predictor variables (X1, X2, and X3).

#We must create our analysis dataset since our original dataset contains financial variables that are not needed for this project.
#Instead of working with all the columns, we will create a smaller dataset called "banks" 
banks = data.frame (
  ROA = data$ROA,
  credit = data$NCLNLSR,
  capital = 100 * data$EQTOT/ data$ASSET,
  size = log(data$ASSET)
)

#We must check for missing values and remove banks that have not reported all the required information. 
#Missing values are represented by NA
#colSums() counts the missing values in each column.
colSums(is.na(banks))
#na.omit removes rows containing missing values
banks= na.omit(banks)
#To find the new number of observations
nrow(banks)
#we now have 4,338 complete observations

#Calculate Summary statistics to understand the general characteristics of our dataset and identify unusually high or low values to help understand the distribution of our variables.
summary(banks)

#Calculate the mean of each variable
colMeans(banks)

#Calculate the standard deviation of each column.
sapply(banks, sd)

#Calculate correlations so we can investigate how our financial variables are related.
#  1 = Perfect positive linear relationship
#  0 = No linear relationship
# -1 = Perfect negative linear relationship
cor(banks)



#--------------------------------------------
# Part B: EXPLORATORY DATA ANALYSIS
#--------------------------------------------
#Now an exploratory data analysis will be carried out
#Histograms show how the values of each variable are distributed
#This is will help identify outliers.

hist(banks$ROA, 
     main = "Distribution of ROA",
     xlab = "ROA (%)")

hist(banks$credit, 
     main = "Distribution of Credit Risk",
     xlab = "Noncurrent Loan Ratio")

hist(banks$capital,
     main = "Distribution of Capitalization",
     xlab = "Equity-to-Assets Ratio (%)")

hist(banks$size,
     main = "Distribution of Bank Size",
     xlab = "Log Total Assets")

#Scatterplots
#scatterplots show the relationship between two variables.
#ROA is on the y-axis because it is our response variable and each predictor is placed on the x-axis

#ROA vs Credit Risk
plot(banks$credit, banks$ROA,
     main = "ROA vs Credit Risk",
     xlab = "Credit Risk",
     ylab = "ROA (%)")

#ROA vs Capitalization
plot(banks$capital, banks$ROA,
     main="ROA vs Capitalization",
     xlab = "Capitalization",
     ylab = "ROA (%)")

#ROA vs Bank Size
plot(banks$size, banks$ROA,
     main = "ROA vs Bank Size",
     xlab = "Bank Size",
     ylab = "ROA (%)")




#--------------------------------------
# Part C: TRAINING AND TESTING SPLIT
#--------------------------------------
#Training and Testing Split--> we divide our dataset into two groups (80% training data and 20% testing data)
#Training data is used to fit our regression models, and testing data is used to compare how accurately the models predict ROA.

#Set a seed- This is used to make sure we get the same random split each time
set.seed(123)

#Find the total number of banks
n = nrow(banks)

#Randomly select 80% of the banks for training
#sample() randomly selects rows
#floor() rounds down to a whole number
index = sample(1:n, size = floor(0.8 *n))

#create the training dataset
train = banks[index, ]

#create the testing dataset
test = banks[-index, ]

#Check the number of observations
nrow(train)
nrow(test)

#-----------------------------------------------
# Part D: FIT A MULTIPLE LINEAR REGRESSION MODEL
#-----------------------------------------------
#Fit a Multiple Linear Regression Model using the training data
fit = lm(ROA ~ credit + capital + size, data = train)
summary(fit)

#Calculate regression coefficients
#display the estimated coefficients 
coefficients(fit)
#calculate 95% CI for the coefficients
confint(fit)

#Calculate model diagnostics
#display four diagnostic plots to check model assumptions
par(mfrow = c(2, 2))
plot(fit)
#return to normal plotting layout
par(mfrow = c(1,1))

#prediction Using testing data 
#predict ROA for banks in the testing dataset
pred_lm = predict(fit, newdata = test)

### Calculate Prediction Errors ###

# Actual ROA - Predicted ROA
res_lm = test$ROA - pred_lm

# Mean Squared Error
MSE_lm = mean(res_lm^2)

# Root Mean Squared Error
RMSE_lm = sqrt(MSE_lm)

# Mean Absolute Error
MAE_lm = mean(abs(res_lm))

# Display results
RMSE_lm
MAE_lm


#--------------------------
# Part E: PREDICT ROA
#--------------------------
#We want to predict ROA for a new bank using the average financial characteristics of banks in our training dataset.
#calculate the average value of each predictor
newbank = data.frame(
  credit = mean(train$credit),
  capital = mean(train$capital),
  size = mean(train$size)
)

# Display the characteristics of our new bank
newbank

# Predict ROA using our multiple linear regression model
predict(fit, newdata = newbank)

#calculate a 95% prediction interval
predict(fit,
        newdata = newbank,
        interval = "prediction",
        level = 0.95)
#--------------------------
# Part F: XGBoost Regression
#--------------------------
#install and load XGBoost if needed (only one) (un-comment next line if needed)
#install.packages("xgboost")
library(xgboost)

###Prepare the data for XGBoost

#XGBoost requires the predictor variables to be organized into a numeric matrix
# Training predictors
x_train = as.matrix(train[, c("credit", "capital", "size")])

# Training response variable (ROA)
y_train = train$ROA

# Testing predictors
x_test = as.matrix(test[, c("credit", "capital", "size")])

# Testing response variable
y_test = test$ROA

###Convert the training data to XGBoost format
dtrain = xgb.DMatrix(data = x_train, label = y_train)

dtest = xgb.DMatrix(data = x_test, label = y_test)

###Specify the model settings
#objective tells XGBoost that we are predicting a continuous numerical variable (ROA).
#eval_metric = "rmse" means we measure prediction error using Root Mean Squared Error.
# max_depth controls how complex each tree can be.
# eta controls how quickly the model learns.
#We use relatively simple settings to reduce the risk of overfitting.
params = list(
  objective = "reg:squarederror",
  eval_metric = "rmse",
  max_depth = 3,
  eta = 0.05
)

### Use cross-validation
# We use 5-fold cross-validation on the training data.
# The training data is divided into 5 groups. The model trains on 4 groups and is evaluated on the remaining group.
# Cross-validation will help choose the number of boosting rounds without using our testing dataset.
set.seed(123)

cv = xgb.cv(
  params = params,
  data = dtrain,
  nrounds = 500,
  nfold = 5,
  early_stopping_rounds = 20,
  verbose = 0
)

### Find the number of boosting rounds
head(cv$evaluation_log)

best_rounds = which.min(cv$evaluation_log$test_rmse_mean)

# Display the best number of rounds
best_rounds

###Fit the final XGBoost model 
fit_xgb = xgb.train(
  params = params,
  data = dtrain,
  nrounds = best_rounds,
  verbose = 0
)

###Predict ROA using the testing data 
# Use the fitted XGBoost model to predict ROA
pred_xgb = predict(fit_xgb, newdata = dtest)

###Calculate prediction errors

# Prediction error = Actual ROA - Predicted ROA

res_xgb = y_test - pred_xgb

# Mean Squared Error
MSE_xgb = mean(res_xgb^2)

# Root Mean Squared Error
RMSE_xgb = sqrt(MSE_xgb)

# Mean Absolute Error
MAE_xgb = mean(abs(res_xgb))

###Display the results

best_rounds
RMSE_xgb
MAE_xgb


#--------------------------
# Part G: Model Comparison
#--------------------------

### Compare model performance
#Create a table comparing the RMSE and MAE for multiple linear regression and XGBoost
comparison = data.frame(
  Model = c("Linear Regression", "XGBoost"),
  RMSE = c(RMSE_lm, RMSE_xgb),
  MAE = c(MAE_lm, MAE_xgb)
)
# Display the comparison table
comparison

# Calculate the percentage reduction in prediction errors
RMSE_reduction = 100 * (RMSE_lm - RMSE_xgb)/RMSE_lm
MAE_reduction = 100 * (MAE_lm - MAE_xgb)/MAE_lm

# Display the percentage reductions
RMSE_reduction
MAE_reduction

###Determine which model performs better
# Find the model with the lowest RMSE
comparison$Model[which.min(comparison$RMSE)]
# Find the model with the lowest MAE
comparison$Model[which.min(comparison$MAE)]

###Compare RMSE Using a Bar Plot 
# The model with the lower bar has better predictive accuracy.
barplot(comparison$RMSE,
        names.arg = comparison$Model,
        main = "Testing RMSE Comparison",
        ylab = "RMSE",
        col = c("blue", "green"))

###Compare MAE Using a Bar Plot
# Compare the average absolute prediction errors.
barplot(comparison$MAE,
        names.arg = comparison$Model,
        main = "Testing MAE Comparison",
        ylab = "MAE",
        col = c("blue", "green"))

#--------------------------
# Part H: Additional Graphs
#--------------------------
###Actual vs Predicted ROA
# Compare the actual ROA values with the predictions from each model using the testing dataset.
# Multiple Linear Regression
plot(test$ROA, pred_lm,
     main = "Linear Regression Predictions",
     xlab = "Actual ROA (%)",
     ylab = "Predicted ROA (%)",
     pch = 16)

abline(0, 1, col = "red", lwd = 2)

# XGBoost Regression
plot(test$ROA, pred_xgb,
     main = "XGBoost Predictions",
     xlab = "Actual ROA (%)",
     ylab = "Predicted ROA (%)",
     pch = 16)

abline(0, 1, col = "red", lwd = 2)

### XGBoost Variable Importance
# Variable importance measures each predictor's relative contributions to improving the XGBoost objective through tree splits.
# Calculate variable importance
importance = xgb.importance(model = fit_xgb)

# Display the importance values
importance

# Create a variable importance plot
xgb.plot.importance(importance)

#-------------------------------------------------------
# Part I: Multicollinearity and Influential Observations
#-------------------------------------------------------
#Check for Multicollinearity 
# Calculate correlations between the predictors
cor(train[, 2:4])

### Calculate Variance Inflation Factors (VIF)
# Install car package if needed (only once)
# install.packages("car")
library(car)

###Calculate VIF for our linear regression model
# VIF values close to 1 indicate little multicollinearity.
# VIF values above 5 may indicate a concern.
vif(fit)


###Check for Influential Observations
# Calculate Cook's distance for each bank
cooks = cooks.distance(fit)

# Calculate the cutoff value
cutoff = 4/nrow(train)
cutoff

# Plot Cook's distance
plot(cooks,
     main = "Cook's Distance",
     xlab = "Observation",
     ylab = "Cook's Distance",
     pch = 16)

# Add a reference line to identify influential observations
abline(h = cutoff, col = "red", lwd = 2)

#Identify Potentially Influential Banks
influential = which(cooks > cutoff)

# Count the potentially influential observations
length(influential)

# Display their row numbers in the training dataset
influential

