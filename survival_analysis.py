# %% [markdown]
# # Homework 3 | Survival Analysis
# Telco churn data: AFT models, CLV and a retention budget.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter

pd.set_option("display.width", 120)

# %% [markdown]
# ## 1. Data

# %%
df = pd.read_csv("telco.csv")
df["churn"] = (df["churn"] == "Yes").astype(int)
print(df.shape)
print("Churn rate:", round(df["churn"].mean(), 3))
df.head()

# %%
# one-hot encode categorical columns (first level is the baseline)
X = pd.get_dummies(df.drop(columns=["ID"]), drop_first=True, dtype=int)
X.columns = [c.replace(" ", "_") for c in X.columns]
X.columns.tolist()

# %% [markdown]
# Baselines: region = Zone 1, marital = Married, ed = College degree,
# custcat = Basic service, and "No" for the yes/no columns.
#
# ## 2. AFT models with all available distributions
# lifelines has three parametric AFT models: Weibull, Log-Normal and Log-Logistic.

# %%
models = {
    "Weibull": WeibullAFTFitter(),
    "LogNormal": LogNormalAFTFitter(),
    "LogLogistic": LogLogisticAFTFitter(),
}
for name, m in models.items():
    m.fit(X, duration_col="tenure", event_col="churn")

# %% [markdown]
# ## 3. Compare the models

# %%
comparison = pd.DataFrame({
    name: {
        "log_likelihood": m.log_likelihood_,
        "AIC": m.AIC_,
        "BIC": m.BIC_,
        "concordance": m.concordance_index_,
    }
    for name, m in models.items()
}).T.round(3).sort_values("AIC")
comparison

# %% [markdown]
# Log-Normal has the lowest AIC and BIC and the highest log-likelihood.
# Log-Logistic is very close, Weibull is the weakest. Concordance is almost
# the same for all three (~0.78), so they rank customers in a similar way.

# %% [markdown]
# ## 4. Visualize all the curves (one plot)
# Survival curve of an "average" customer under each model.

# %%
times = np.arange(1, 73)
avg_customer = X.drop(columns=["tenure", "churn"]).mean().to_frame().T

plt.figure(figsize=(9, 5))
for name, m in models.items():
    sf = m.predict_survival_function(avg_customer, times=times)
    plt.plot(times, sf.iloc[:, 0], label=name, linewidth=2)
plt.title("Survival curves of the average customer by AFT distribution")
plt.xlabel("Tenure (months)")
plt.ylabel("Survival probability")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("survival_curves.png", dpi=120)
plt.show()

# %% [markdown]
# **Which model would I use as a decision maker?**
# Log-Normal. It has the best AIC/BIC, and its hazard first goes up and then goes
# down. This fits telecom: new customers are most likely to leave in the first
# months, and people who stay long become loyal. Weibull forces the hazard to
# only go up or only go down, which does not fit this pattern well. Log-Normal is
# also easy to explain (coefficients change the log of lifetime). The three curves
# are very close, so the business decisions would not change much between them,
# and in that case I pick the model with the best fit.

# %% [markdown]
# ## 5. Keep significant features

# %%
full = models["LogNormal"]
full.summary[["coef", "exp(coef)", "p"]].round(3)

# %%
mu = full.summary.loc["mu_"]
significant = mu[(mu["p"] < 0.05) & (mu.index != "Intercept")].index.tolist()
significant

# %% [markdown]
# Some groups (custcat levels) are significant together, so we keep the whole
# variable. Education is only close to 0.05 (0.05-0.10), so we drop it.

# %%
keep = ["age", "address", "marital_Unmarried", "voice_Yes", "internet_Yes",
        "custcat_E-service", "custcat_Plus_service", "custcat_Total_service"]
X_final = X[keep + ["tenure", "churn"]]

final = LogNormalAFTFitter()
final.fit(X_final, duration_col="tenure", event_col="churn")
final.print_summary(decimals=3)

# %%
print("Full model AIC :", round(full.AIC_, 1))
print("Final model AIC:", round(final.AIC_, 1))

# %% [markdown]
# The smaller model has a lower AIC, so removing the weak features did not hurt
# the fit. This is the final model.

# %% [markdown]
# ## 6. CLV per customer
# Same logic as in the slides: monthly margin x discounted survival probability,
# summed over the time horizon.
# Assumptions: monthly margin MM = 1300, annual discount rate r = 10%, horizon = 24 months.

# %%
MM = 1300
r = 0.10
horizon = 24
t = np.arange(1, horizon + 1)

surv = final.predict_survival_function(X_final, times=t)   # rows = months, cols = customers
discount = 1 / (1 + r / 12) ** (t - 1)
df["CLV"] = MM * surv.mul(discount, axis=0).sum(axis=0).values
df["CLV"].describe().round(1)

# %% [markdown]
# ## 7. CLV in different segments

# %%
segments = ["custcat", "marital", "internet", "voice", "region", "gender", "ed", "retire"]
for col in segments:
    print(df.groupby(col)["CLV"].agg(["count", "mean"]).round(0).sort_values("mean", ascending=False), "\n")

# %%
df["age_group"] = pd.cut(df["age"], [17, 30, 40, 50, 60, 80],
                         labels=["18-30", "31-40", "41-50", "51-60", "60+"])
df.groupby("age_group", observed=True)["CLV"].mean().round(0)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["custcat", "marital", "internet"]):
    df.groupby(col)["CLV"].mean().sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title(f"Mean CLV by {col}")
    ax.set_xlabel("CLV")
plt.tight_layout()
plt.savefig("clv_segments.png", dpi=120)
plt.show()

# %%
# combined segment: customer category x marital status
pd.pivot_table(df, values="CLV", index="custcat", columns="marital", aggfunc="mean").round(0)

# %% [markdown]
# ## 8. Annual retention budget
# Assume the data is the population. For customers who are still active, we find
# the probability of churning in the next 12 months, given the tenure they already
# have (conditional survival).

# %%
active = df["churn"] == 0
X_active = X_final[active]

s12 = final.predict_survival_function(
    X_active, times=[12], conditional_after=X_active["tenure"].values
).values[0]

risk = df.loc[active, ["ID", "custcat", "marital", "internet", "age", "CLV"]].copy()
risk["p_churn_12m"] = 1 - s12
print("Active customers:", len(risk))
print("Expected churners in the next year:", round(risk["p_churn_12m"].sum()))
risk["p_churn_12m"].describe().round(3)

# %% [markdown]
# On average about 71 active customers are expected to leave next year. We call a
# customer **at risk** if the 12-month churn probability is above 20%. This gives a
# group of similar size to the expected number of churners.

# %%
threshold = 0.20
at_risk = risk[risk["p_churn_12m"] > threshold].copy()
at_risk["expected_loss"] = at_risk["CLV"] * at_risk["p_churn_12m"]

print("At-risk customers:", len(at_risk))
print("Total CLV of at-risk customers:", round(at_risk["CLV"].sum()))
print("Expected CLV lost from at-risk customers (= annual budget):", round(at_risk["expected_loss"].sum()))
print("Budget per at-risk customer:", round(at_risk["expected_loss"].sum() / len(at_risk)))

# %%
at_risk.groupby(["custcat", "internet"]).size().sort_values(ascending=False)

# %%
at_risk.groupby("marital").size()

# %%
print("Mean age of at-risk:", round(at_risk["age"].mean(), 1), "| all active:", round(risk["age"].mean(), 1))

# %% [markdown]
# ## 9. Report
#
# **Model and coefficients.** I compared Weibull, Log-Normal and Log-Logistic AFT models. Log-Normal had the
# lowest AIC (2954 vs 2956 and 2964), so I used it and kept only significant features: age, address,
# marital status, voice, internet and customer category. The final model has AIC 2944, lower than the full
# model. In an AFT model, exp(coef) is a time ratio: above 1 means the customer stays longer, below 1 means
# they leave sooner. Each extra year of age makes expected lifetime about 3.8% longer, and each extra year at
# the same address about 4.4% longer, so older and more settled people are more loyal. Compared to Basic
# service, E-service (x2.79), Total service (x2.76) and Plus service (x2.28) customers stay more than twice as
# long. Internet users stay only 0.43x as long (57% shorter), voice users 0.63x and unmarried customers 0.64x.
# Region, gender, income, education, retirement and call forwarding were not significant.
#
# **Valuable segments and budget.** For me, a valuable customer is one with high CLV, meaning they are
# expected to stay longer and bring more margin. The most valuable groups are Plus service and E-service
# customers (mean CLV about 27.0K and 26.4K), married customers, customers without internet, and older customers
# (51+ have CLV around 27.7K-28K vs 22K for 18-30). The weakest segment is Basic service customers with internet
# (about 19K). If the data is the population, about 71 of the 726 active customers are expected to churn next
# year. I flagged 77 customers as at risk (more than 20% chance to churn in 12 months). Their total CLV is about
# 1.56M and the expected loss is about 431K, so my annual retention budget would be about **431K (about 5.6K
# per at-risk customer)**. Spending more than the value we expect to lose does not make sense. Most at-risk
# customers are young (average age 30), unmarried (54 of 77), on Basic service (50) or on Total service
# with internet (19). For retention I would suggest: moving Basic customers to Plus or E-service bundles with
# a discount, improving the internet service and asking internet users for feedback since they churn much
# faster, giving young and new customers onboarding offers in the first months when risk is highest, and
# using loyalty rewards or long-term contracts for high-CLV customers so we keep them.
