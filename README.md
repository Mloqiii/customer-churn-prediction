# Customer Churn Prediction

**[Open the live dashboard](https://mloqiii.github.io/customer-churn-prediction/)**

Which telecom customers are likely to leave, why, and whom should a retention team contact first? The dashboard lets you describe a customer, and work out how many calls are worth making.

## Findings
- Churn is **26.5%** across 7,043 customers
- Month-to-month contracts churn at **42.7%**, against 2.8% for two-year contracts
- Month-to-month customers in their first three months churn at **58%**
- Contract type and tenure are the strongest predictors
- At a 50% probability threshold, about two in three contacted customers do churn, reaching about half of all churners

## Method
Logistic regression, random forest and gradient boosting are compared with 5-fold cross-validation, then scored on a 25% hold-out set (ROC AUC about 0.84). The three are effectively tied, so logistic regression would be a sound, simpler choice for production.

## Run it
```bash
pip install -r requirements.txt
python analysis.py   # writes site/index.html
python -m pytest
```

Data: IBM Telco Customer Churn sample (Apache 2.0).

**Muhammad Luqman** · [LinkedIn](https://linkedin.com/in/luqman-rose)
