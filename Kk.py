import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

# Создаем папки, если их нет
os.makedirs("data", exist_ok=True)
os.makedirs("graphs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 1. Загрузка
train = pd.read_csv("data/train (1).csv")
test = pd.read_csv("data/test (1).csv")
sub_example = pd.read_csv("data/submission_example (1).csv")

FEATURES = ["crim","zn","indus","chas","nox","rm","age","dis",
            "rad","tax","ptratio","black","lstat"]
TARGET = "medv"

# Обработка пропусков 
if train.isna().sum().sum() > 0:
    print(f"Найдены пропуски: {train.isna().sum().sum()} шт. Заполняем медианой...")
    for col in FEATURES:
        median_val = train[col].median()
        train[col] = train[col].fillna(median_val)
        test[col] = test[col].fillna(median_val) 
else:
    print("Пропусков в данных не обнаружено (0 шт.).")

train = train.dropna(subset=[TARGET])

print("Train:", train.shape, "| Test:", test.shape)

X = train[FEATURES].copy()
y = train[TARGET].copy()
X_test = test[FEATURES].copy()

# 2. EDA 
# Корреляционная матрица
plt.figure(figsize=(12, 9))
sns.heatmap(train[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Корреляционная матрица")
plt.tight_layout()
plt.savefig("graphs/corr_matrix.png", dpi=150)
plt.close()

# Распределение целевой
plt.figure(figsize=(8,4))
sns.histplot(y, kde=True, bins=30)
plt.title("Распределение medv")
plt.tight_layout()
plt.savefig("graphs/medv_dist.png", dpi=150)
plt.close()

# Scatter: rm и lstat vs medv
fig, ax = plt.subplots(1, 2, figsize=(12,4))
sns.scatterplot(x=train["rm"], y=y, ax=ax[0]); ax[0].set_title("rm vs medv")
sns.scatterplot(x=train["lstat"], y=y, ax=ax[1]); ax[1].set_title("lstat vs medv")
plt.tight_layout()
plt.savefig("graphs/scatter_key.png", dpi=150)
plt.close()

# 3. Train/Val split 
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

# 4. Модели + метрики 
def evaluate(name, model, X_tr, y_tr, X_v, y_v):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_v)
    mae = mean_absolute_error(y_v, pred)
    rmse = np.sqrt(mean_squared_error(y_v, pred))
    r2 = r2_score(y_v, pred)
    print(f"{name:25s} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "fitted": model}

models = {
    "LinearRegression": Pipeline([("scaler", StandardScaler()), ("m", Ridge())]),
    "MLP": Pipeline([("scaler", StandardScaler()),
                     ("m", MLPRegressor(hidden_layer_sizes=(64, 32), # Оставим 2 слоя
                                        alpha=0.0013,               
                                        max_iter=2000, 
                                        random_state=RANDOM_STATE))]),  
      "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
}

print("\n=== Сравнение моделей (валидация) ===")
results = [evaluate(name, m, X_train, y_train, X_val, y_val) for name, m in models.items()]
res_df = pd.DataFrame([{k:v for k,v in r.items() if k!="fitted"} for r in results])
print("\n", res_df.sort_values("RMSE"))

# 5. Подбор гиперпараметров
best_name = res_df.sort_values("RMSE").iloc[0]["model"]
print(f"\nЛучшая базовая модель: {best_name}")

if best_name == "LinearRegression":
    param_grid = {"m__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
    gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("m", Ridge())]), param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y); best_model = gs.best_estimator_
    print("Best params (Ridge alpha):", gs.best_params_)
elif best_name == "RandomForest":
    param_grid = {"n_estimators":[200,400], "max_depth":[None,10,20], "min_samples_leaf":[1,2,4]}
    gs = GridSearchCV(RandomForestRegressor(random_state=RANDOM_STATE), param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y); best_model = gs.best_estimator_
    print("Best params:", gs.best_params_)
elif best_name == "MLP":
    param_grid = {"m__hidden_layer_sizes": [(32,), (64, 32), (128, 64)], 
                  "m__alpha": [0.0001, 0.0013, 0.01]}
    gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("m", MLPRegressor(max_iter=2000, random_state=RANDOM_STATE))]),
                      param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y)
    best_model = gs.best_estimator_
    print("Best params (MLP):", gs.best_params_)
elif best_name == "DecisionTree":
    param_grid = {"max_depth":[5, 10, None], "min_samples_leaf":[1, 2, 4]}
    gs = GridSearchCV(DecisionTreeRegressor(random_state=RANDOM_STATE), param_grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X, y); best_model = gs.best_estimator_
    print("Best params:", gs.best_params_)
else:
    best_model = models[best_name]
    best_model.fit(X, y)

# 6. Финальная оценка
cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="neg_root_mean_squared_error")
print(f"CV RMSE лучшей модели: {(-cv_scores).mean():.3f} ± {cv_scores.std():.3f}")

# 7. Важность признаков 
try:
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    elif hasattr(best_model, "named_steps") and hasattr(best_model.named_steps["m"], "feature_importances_"):
        imp = pd.Series(best_model.named_steps["m"].feature_importances_, index=FEATURES).sort_values(ascending=False)
    else:
        imp = None
    if imp is not None:
        print("\nВажность признаков:\n", imp)
        plt.figure(figsize=(8,5))
        imp.plot(kind="barh")
        plt.title("Feature importance")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig("graphs/feature_importance.png", dpi=150)
        plt.close()
except Exception as e:
    print("Feature importance недоступна:", e)

# 8. Сохранение моделей
date_str = datetime.now().strftime("%Y-%m-%d_%H-%M")

models_to_save = {
    "LinearRegression": models["LinearRegression"],
    "RandomForest": models["RandomForest"],
    "MLP": models["MLP"],
    "DecisionTree": models["DecisionTree"]
}

for name, model in models_to_save.items():
    # 1. Сохраняем с датой (для истории)
    filename_date = f"models/{name}_{date_str}.joblib"
    joblib.dump(model, filename_date)
    
    # 2. Сохраняем без даты (для работы приложения) 
    filename_latest = f"models/{name}_latest.joblib"
    joblib.dump(model, filename_latest)

# --- Сохраняем метрики для справки ---
res_df.sort_values("RMSE").to_csv("data/model_metrics.csv", index=False)
print("Метрики сохранены в data/model_metrics.csv")

# --- Важность признаков каждой модели ---
print("\nСтроим графики важности признаков для каждой модели...")
for name, model in models.items():
    try:
        # Проверяем, есть ли у модели важность (для деревьев) или коэффициенты (для линейных)
        if hasattr(model, "named_steps") and hasattr(model.named_steps["m"], "coef_"):
            coefs = np.abs(model.named_steps["m"].coef_)
            imp = pd.Series(coefs, index=FEATURES).sort_values(ascending=False)
        elif hasattr(model, "named_steps") and hasattr(model.named_steps["m"], "feature_importances_"):
            imp = pd.Series(model.named_steps["m"].feature_importances_, index=FEATURES).sort_values(ascending=False)
        elif hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
        else:
            continue # Пропускаем, если модель не поддерживает
            
        plt.figure(figsize=(8,5))
        imp.plot(kind="barh", color="#7c5cff")
        plt.title(f"Важность признаков: {name}")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f"graphs/importance_{name}.png", dpi=150)
        plt.close()
        print(f"Сохранен график: graphs/importance_{name}.png")
    except Exception as e:
        print(f"Не удалось сохранить важность для {name}: {e}")
# 9. Предсказание на тесте + submission 
test_pred = best_model.predict(X_test)
submission = pd.DataFrame({"ID": test["ID"], "medv": test_pred})
submission.to_csv("logs/submission.csv", index=False)
print("\nsubmission.csv сохранён в папку logs/")

# 10. Сохранение данных для OLAP
train.to_csv("data/train_clean.csv", index=False)
print("Данные для OLAP сохранены в data/train_clean.csv")
print("\nВсе процессы завершены ✅")