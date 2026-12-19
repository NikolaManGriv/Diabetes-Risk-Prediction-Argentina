# Diabetes Risk Prediction in Argentina

Mentoring project (*Mentoría*) completed for the **Diploma in Data Science, Machine Learning and its Applications** (2026 edition).

We study which demographic, socioeconomic, lifestyle and clinical factors are associated with a **diabetes diagnosis** in the Argentine adult population, and whether that diagnosis can be predicted from those factors. The data comes from the **National Risk Factor Survey (ENFR 2018)** carried out by INDEC and the Ministry of Health of Argentina.

The project has three stages, one notebook each: an exploratory analysis of the survey, the cleaning and curation of the dataset, and the training and comparison of classification models.

## Authors

Group 1:
- Federico Mina
- Nicolás Uriel Mansutti
- Lautaro Carracedo
- Sofía Castaño

## Index

1. [Part 1: Exploratory analysis](#part-1-exploratory-analysis)
2. [Part 2: Data cleaning and curation](#part-2-data-cleaning-and-curation)
3. [Part 3: Model training](#part-3-model-training)
4. [Conclusions](#conclusions)
5. [Data source](#data-source)
6. [Repository structure](#repository-structure)
7. [How to reproduce](#how-to-reproduce)
8. [Tools](#tools)

---

## Part 1: Exploratory analysis

📓 [`part1_exploratory_analysis/notebook.ipynb`](part1_exploratory_analysis/notebook.ipynb)

**Goal:** understand the dataset, assess its quality, characterize the target variable and explore how each factor relates to diabetes, without training any model yet.

**What we did:**
1. **Variable selection:** out of the survey's **287 columns**, we kept 26, chosen by three filters applied in order:
   - **Theoretical relevance:** variables the epidemiological literature associates with diabetes (demographic, socioeconomic, lifestyle and clinical), giving priority to those diagnosed by a health professional.
   - **Legitimacy as predictors:** we excluded anything that would cause *data leakage*, such as diabetes treatment variables, the `findrisc` score, the measured blood glucose and the survey metadata.
   - **No redundancy:** we avoided keeping several variables with the same information.
2. **Target variable:** we checked that `bidi01` ("Did a health professional tell you that you had diabetes?") and the constructed variable `prevalencia_diabetes` are identical in all 29,224 rows, and kept `bidi01`.
3. **Data quality:** the codes `99`, `999` and `9999` ("doesn't know / no answer") were converted to missing values, so they don't distort means or models.
4. **Univariate analysis** of the numerical and categorical variables, and **bivariate analysis** of each variable against the target, using the **diabetes prevalence within each category** instead of raw counts.

**Main findings:**

**The target is imbalanced:** 13.5% of the 29,089 people with a known answer report a diabetes diagnosis (a 6.4 : 1 ratio). A trivial classifier that always predicts "no diabetes" would be right ~86.5% of the time, so accuracy isn't a useful metric for the next stages.

![Distribution of the target variable](part1_exploratory_analysis/images/target_distribution.png)

**Clinical factors show the strongest associations**, all in line with the medical literature: among people diagnosed with high cholesterol (26.1%) or told more than once that they have high blood pressure (24.9%), prevalence is almost twice the overall 13.5%. It also rises with BMI (21.5% for a BMI of 30 or more) and with worse self-perceived health (35.7% among those who rate it as poor).

![Diabetes prevalence by clinical factors](part1_exploratory_analysis/images/prevalence_clinical_factors.png)

**Age and BMI reinforce each other.** Prevalence grows with both and peaks among people over 65 with the highest BMI (28.3%), almost **nine times** the prevalence of the opposite corner (3.3% for people aged 18–24 with the lowest BMI). This anticipates an interaction worth exploiting in the modeling stage.

![Diabetes prevalence by BMI and age](part1_exploratory_analysis/images/prevalence_bmi_age.png)

Other findings:
- The variables most associated with diabetes are, roughly in order: **age, BMI/obesity, high blood pressure, high cholesterol, self-perceived health and family history**. Family history stands out as a non-metabolic factor: prevalence doubles among those who report it.
- **Education** gives a consistent socioeconomic signal: diabetes is more frequent among people who only completed primary school.
- Income quintile, fruit/vegetable intake and smoking show weak associations, or associations confounded by age.
- **Possible biases:** the target measures *diagnosed* diabetes, not actual diabetes. When compared with the measured blood glucose, there are people with high glucose who report not having diabetes (undiagnosed cases). Self-reported weight, height and habits also tend toward social desirability.

**Conclusion:** the survey contains a clear signal for predicting diabetes, concentrated in age and in clinical factors, which agrees with the known risk factors for type 2 diabetes. Two findings shape the next stages. The class imbalance means the models must be judged with metrics other than accuracy, and the self-reported target sets a limit on how good any model can be, since part of the people with diabetes don't know they have it.

---

## Part 2: Data cleaning and curation

📓 [`part2_data_cleaning/notebook.ipynb`](part2_data_cleaning/notebook.ipynb)

**Goal:** starting from the 26 variables kept in Part 1, check whether other variables of the original survey should be added, deal with missing values, and encode the variables so the dataset is ready for modeling.

**What we did:**
1. **Searching for new variables:** we computed the **Spearman correlation** of every column of the original dataset with the target, adjusted the p-values with the **Benjamini-Hochberg** procedure (α = 0.05; 153 significant variables), and kept the 51 with a correlation of at least 0.08 in absolute value.
2. **Filtering candidates:** 38 of those weren't in the Part 1 dataset. We discarded the ones with 10% or more missing values and reviewed the rest one by one, ruling out those that would cause data leakage (such as `control_diabetes`) or were redundant with variables we already had. We added two: **`bisg02`** (mobility on the day of the survey) and **`bisg05`** (pain or discomfort on the day of the survey).
3. **Missing values:** we converted the "doesn't know / no answer" codes to missing values, dropped the columns with more than half of their values missing (`bidi02`, `glucemia_elevada` and `rango_ingreso`) and then dropped the rows with any remaining missing value.

![Missing values before cleaning](part2_data_cleaning/images/missing_values_before.png)

4. **Encoding:** binary variables were recoded to 0/1, the ordinal variables `biha03` and `bisg01` were reordered so that higher values always mean "more", and the nominal variables (`condicion_actividad`, `region`, `consumo_tabaco_100`) were one-hot encoded. Finally, the columns were renamed with descriptive names.

**Result:** a dataset of **24,896 rows × 31 columns** (including the target), with no missing values. The proportion of people with diabetes stays practically the same as in the original dataset (13.4% vs. 13.5%), so the cleaning didn't bias the target:

![Target proportions before and after cleaning](part2_data_cleaning/images/target_proportions.png)

**Conclusion:** the Part 1 selection held up: of the 38 statistically relevant variables we didn't have, only two added useful information without leakage or redundancy. Dropping the rows with missing values cost about 15% of the data (from 29,224 to 24,896 rows), but kept the class balance intact, so the resulting dataset is a faithful, model-ready version of the survey.

---

## Part 3: Model training

📓 [`part3_model_training/notebook.ipynb`](part3_model_training/notebook.ipynb)

**Goal:** train classification models that predict the diabetes diagnosis, and choose the best one.

**Choice of metric:** a false negative (missing a person with diabetes) is worse than a false positive, since the person doesn't get the treatment they need. That's why we chose **F2**, a metric of the F1 family that gives more weight to recall than to precision, without being trivially maximized by predicting everyone as diabetic. Accuracy is reported only for completeness.

**What we did:**
1. **Split:** 60% train, 20% validation and 20% test, stratified by the target.
2. **Baseline:** a `DummyClassifier` with `strategy='stratified'` gets an **F2 of 0.16**. Any useful model has to beat it.
3. **Six model families:** logistic regression, SVM, decision tree, random forest, a neural network (MLP) and XGBoost, each in up to four versions:
   - **Default**, with class weights to compensate for the imbalance where needed.
   - **Default + threshold:** the decision threshold is chosen on the validation set to maximize F2.
   - **Grid search** optimizing `average_precision` (the area under the precision-recall curve), so the hyperparameters don't depend on the default threshold of 0.5.
   - **Grid search + threshold.**

   SVM doesn't return probabilities, so it has no threshold versions.
4. **Overfitting check:** for the best models, we compared F2 on train and test.

**Results:** the top models by F2 on the test set:

| Model | F2 | Recall (diabetic) | Recall (non-diabetic) | Precision | Accuracy |
|---|---|---|---|---|---|
| 🥇 **Logistic regression + threshold** | **0.516** | 0.783 | 0.566 | 0.218 | 0.595 |
| MLP grid + threshold | 0.515 | 0.752 | 0.606 | 0.227 | 0.626 |
| XGBoost grid + threshold | 0.513 | 0.732 | 0.628 | 0.233 | 0.642 |
| Logistic regression grid + threshold | 0.508 | 0.762 | 0.576 | 0.217 | 0.601 |
| Random forest grid + threshold | 0.501 | 0.768 | 0.554 | 0.210 | 0.583 |
| Decision tree grid + threshold | 0.496 | 0.768 | 0.540 | 0.205 | 0.571 |
| SVM grid | 0.493 | 0.644 | 0.710 | 0.255 | 0.701 |
| *Dummy classifier (baseline)* | *0.160* | | | | |

![F2 score by model](part3_model_training/images/f2_by_model.png)

**Tuning the threshold made the biggest difference.** With the default threshold of 0.5, the grid search models for logistic regression, random forest and MLP barely detect anyone with diabetes (F2 between 0.08 and 0.10). Choosing the threshold on the validation set raises all three above 0.50.

**Overfitting:** comparing F2 on train and test for the best models:

| Model | F2 train | F2 test | Gap |
|---|---|---|---|
| Logistic regression + threshold | 0.530 | 0.516 | 0.014 |
| MLP grid + threshold | 0.531 | 0.515 | 0.016 |
| XGBoost grid + threshold | 0.562 | 0.513 | 0.049 |
| Random forest grid + threshold | 0.891 | 0.501 | 0.390 |

Random forest is the least reliable model, with by far the largest gap. Logistic regression and MLP perform almost the same, with similar, very small gaps. XGBoost comes third: its gap is a bit larger, but it has good precision and recall for both classes and a short training time.

The three best models with a tuned threshold, side by side:

![Metrics of the best models](part3_model_training/images/best_models_metrics.png)

**Final model: logistic regression with a tuned threshold.** It has the highest F2, the smallest gap between train and test, and it's the simplest of all the models. SVM grid also gives solid results, with good precision and recall for diabetics, although it misses more people with diabetes (more false negatives) than logistic regression.

![Confusion matrix of the final model](part3_model_training/images/logreg_threshold_confusion_matrix.png)

On the test set, it detects 521 of the 665 people with diabetes and misses 144, at the cost of 1,872 false positives among the 4,314 people without diabetes.

**About the best model.** It's far from perfect:
- **Recall for diabetics of 0.78:** out of every 100 people with diabetes, the model correctly identifies 78.
- **Recall for non-diabetics of 0.57:** out of every 100 people without diabetes, it correctly identifies 57.
- **Precision of 0.22:** out of every 100 people it labels as diabetic, only 22 actually are.
- **Accuracy of 0.60:** it labels 60 out of every 100 people correctly. Accuracy isn't a metric to optimize in a problem this imbalanced, but it's worth keeping in mind.

**Conclusion:** logistic regression with a tuned threshold is the best model, thanks to its simplicity and good results, but all the models reach similar metrics. This most likely comes from the data itself rather than from the quality or complexity of the models: the dataset is a self-reported survey, so it depends on respondents remembering, or having had the means to get, a diagnosis from a health professional. Some respondents may have the disease without ever having been diagnosed.

---

## Conclusions

- **The exploratory analysis points to the factors that matter:** a diabetes diagnosis is mostly associated with age and with clinical factors (BMI, blood pressure, cholesterol, self-perceived health), plus family history and education level.
- **Careful data preparation paid off.** The cleaned dataset kept 85% of the rows and the original class balance, and it only needed two extra variables from the survey.
- **The best model is also the simplest one.** Logistic regression with a tuned threshold detects about 8 out of 10 people with diabetes, without overfitting. Tuning the decision threshold mattered more than the choice of model: all the models reach similar results once their threshold is tuned.
- **The main limitation is the data itself.** The target is self-reported *diagnosed* diabetes, so the dataset may include people with the disease who were never diagnosed.
- **The model doesn't replace a medical consultation.** Its predictions should be taken as a starting point, together with further medical studies, not as a diagnosis.
- **Next steps:** this work is a good way to start developing machine learning models for the analysis of diseases in general, not only diabetes. A new survey focused on one specific question (for example, type 2 diabetes), without losing sight of the socioeconomic factors, would allow better models. The ENFR wasn't designed with diabetes in mind; it could also be used to study hypertension, smoking or lifestyle.

---

## Data source

National Risk Factor Survey (ENFR 2018), INDEC / Ministry of Health of Argentina: 29,224 rows (one per person aged 18 or over) × 287 columns.

The survey's official user manual, [`manual_base_usuario_enfr2018.pdf`](manual_base_usuario_enfr2018.pdf) (INDEC, in Spanish), is included in the repository. It describes every variable of the dataset and its codes, including the "doesn't know / no answer" codes (`99`, `999`, `9999`), and contains the full survey questionnaire. We used it to select the variables and to interpret their values.

Each notebook downloads its data automatically, so you don't need to download anything:

| Notebook | Data it loads |
|---|---|
| Part 1 | The ENFR 2018 dataset, from the [course mentoring repository](https://github.com/nachotu/Mentoria_diplodatos_2026), and the map of Argentine provinces, from the [Georef API](https://apis.datos.gob.ar/georef/api/v2.0/provincias.geojson). |
| Part 2 | The ENFR 2018 dataset, plus `postTP1.csv` (the 26 variables selected in Part 1) from the [group's repository](https://github.com/NikolaManGriv/Mentoria). |
| Part 3 | `df_tp2.csv` (the clean dataset produced by Part 2), from the [group's repository](https://github.com/NikolaManGriv/Mentoria). |

## Repository structure

```
.
├── README.md
├── manual_base_usuario_enfr2018.pdf
├── part1_exploratory_analysis/
│   ├── notebook.ipynb
│   └── images/
│       ├── target_distribution.png
│       ├── prevalence_clinical_factors.png
│       └── prevalence_bmi_age.png
├── part2_data_cleaning/
│   ├── notebook.ipynb
│   └── images/
│       ├── missing_values_before.png
│       └── target_proportions.png
└── part3_model_training/
    ├── notebook.ipynb
    └── images/
        ├── f2_by_model.png
        ├── best_models_metrics.png
        └── logreg_threshold_confusion_matrix.png
```

## How to reproduce

The notebooks were written for [Google Colab](https://colab.research.google.com), and Part 2 only runs there because it imports `google.colab`. To run any of them:

1. Open [Google Colab](https://colab.research.google.com) and choose **File → Upload notebook**.
2. Upload the notebook you want to run (for example, `part1_exploratory_analysis/notebook.ipynb`).
3. Choose **Runtime → Run all**.

Every library the notebooks use comes preinstalled in Colab, and each notebook downloads its own data (see [Data source](#data-source)), so no setup is needed and the notebooks can be run in any order. The grid search cells in Part 3 take a while; the SVM one can take around half an hour.

## Tools

- **Data analysis:** `pandas`, `numpy`.
- **Statistics:** `scipy` (Spearman correlation), `statsmodels` (Benjamini-Hochberg correction).
- **Machine learning:** `scikit-learn` (`LogisticRegression`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `DummyClassifier`, `GridSearchCV`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`).
- **Gradient boosting:** `xgboost` (`XGBClassifier`).
- **Visualization:** `matplotlib`, `seaborn`, `geopandas`, `missingno`.
