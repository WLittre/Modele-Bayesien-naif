import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# --- Analyse des données ---

train_data = pd.read_csv('aibo_train.csv')
test_data = pd.read_csv('aibo_test.csv')

feat_names = train_data.columns.values
print(train_data)

# Q1 - Distribution des descripteurs
data_clear = train_data.copy()
feat_names_clean = []

for feat_name in data_clear.columns.values:
    if not np.all(data_clear[feat_name]==data_clear[feat_name][0]):
        feat_names_clean.append(feat_name)

if 'Name' in feat_names_clean:
    feat_names_clean.remove('Name')
if 'Emo' in feat_names_clean:
    feat_names_clean.remove('Emo')

data_clear = data_clear.filter(items=feat_names_clean)

feat_type = []
for feat_name in data_clear.columns.values:
  feat_type.append((feat_name,"continu"))

if len(feat_names_clean) > 5:
    feat = feat_names_clean[4]
    plt.figure()
    plt.hist(data_clear[feat], bins=30, density=True)
    plt.title(f"Distribution du descripteur {feat}")
    plt.xlabel("Valeur")
    plt.ylabel("Densité de probabilité")
    plt.show()
else:
    print("Moins de 6 colonnes dans les données")

if len(feat_names_clean) > 0:
    feat = feat_names_clean[-1]
    plt.figure()
    plt.hist(data_clear[feat], bins=30, density=True)
    plt.title(f"Distribution du descripteur {feat}")
    plt.xlabel("Valeur")
    plt.ylabel("Densité de probabilité")
    plt.show()
else:
    print("Pas de colonnes dans les données filtrés")

# Q2 - Matrice de corrélation
non_numeric_col = data_clear.select_dtypes(include=['object']).columns
numeric_col = data_clear.drop(columns=non_numeric_col)

matrice_Correlation = numeric_col.corr()

plt.figure(figsize=(12,10))
plt.imshow(matrice_Correlation, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label='Coefficient de corrélation')
plt.xticks(range(len(matrice_Correlation.columns)), matrice_Correlation.columns, rotation=90)
plt.yticks(range(len(matrice_Correlation.index)), matrice_Correlation.index)
plt.title('Matrice de corrélation des descripteurs')
plt.show()

# --- Construction d'un modèle Bayésien Naïf ---

# Q3 - Probabilité a priori
print(train_data.groupby('Emo').size())

x_train = data_clear
y_train = train_data["Emo"]
train_data_size = len(y_train)

class_counts = y_train.value_counts()

priors = class_counts / train_data_size

print("Probabilité a priori : \n", priors)

# Q4 - Paramètres de loi par classe
data_label = x_train.copy()
data_label['Emo'] = y_train

moy = data_label.groupby("Emo").mean()
ec_ty = data_label.groupby("Emo").std()

result = []

for emo in moy.index:
  for desc in moy.columns:
    result.append({
        "Emotion": emo,
        "Descripteur": desc,
        "Moyenne": moy.loc[emo, desc],
        "Ecart type": ec_ty.loc[emo, desc]
    })
frame_result = pd.DataFrame(result)
print(frame_result)

# Q6 - Log-vraisemblance
def log_vraissemblance(segment, moy, ec_ty):
  log_vraissemblance = {}
  for emo in moy.index:
    log_prob = 0.0
    for desc in moy.columns:
      mu = moy.loc[emo,desc]
      sigma = ec_ty.loc[emo,desc]

      if sigma == 0:
        continue
      x = segment[desc]
      log_prob += -0.5 * np.log(2 * np.pi * sigma**2)
      log_prob += -((x - mu)**2) / (2 * sigma**2)

    log_vraissemblance[emo] = log_prob
  return log_vraissemblance
print(log_vraissemblance(test_data.iloc[0], moy, ec_ty))

# Q7 - Maximum de vraisemblance
scores = log_vraissemblance(test_data.iloc[0],moy,ec_ty)
classe_ml = max(scores, key=scores.get)
score_ml = scores[classe_ml]

print("Classe prédite (ML) :", classe_ml)
print("Score (log-vraisemblance) :", score_ml)

# Q8 - Probabilité a posteriori
def proba_posteriori(seg,moy,ec_ty,priors):

  log_like = log_vraissemblance(seg,moy,ec_ty)

  log_priori = {}
  for emo in priors.index:
    log_priori[emo] = np.log(priors[emo])

  log_post = {}
  for emo in log_like:
    log_post[emo] = log_like[emo]+log_priori[emo]

  m = max(log_post.values())
  denom = 0.0
  for emo in log_post:
    denom += np.exp(log_post[emo]-m)
  post_norm = {}
  for emo in log_post:
    post_norm[emo] = np.exp(log_post[emo]-m)/denom
  return post_norm

post = proba_posteriori(test_data.iloc[0],moy,ec_ty,priors)
print(post)

# Q9 - Évaluation (accuracy)
def evaluer(moy,ec_ty,data_eval,priors):

  nb_test = len(data_eval)
  nb_succ = 0
  for _,seq in data_eval.iterrows():

    post = proba_posteriori(seq,moy,ec_ty,priors)

    cls_pred = max(post,key=post.get)

    if cls_pred == seq["Emo"]:
      nb_succ += 1

  return nb_succ/nb_test * 100

accuracy = evaluer(moy, ec_ty, test_data, priors)
print("Accuracy sur le jeu de test :", accuracy, "%")

# Q10 - GaussianNB sklearn
x_train = data_clear
y_train = train_data["Emo"]

x_test = test_data[x_train.columns]
y_test = test_data["Emo"]

model = GaussianNB()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

sklearn_acc = accuracy_score(y_test, y_pred)
print("Accuracy sur le jeu de test avec sklearn :", sklearn_acc * 100, "%")

cm = confusion_matrix(y_test, y_pred, labels=["IDL", "NEG"])

disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["IDL", "NEG"])
disp.plot(cmap="Blues")
plt.title("Matrice de confusion - GaussianNB (sklearn)")
plt.show()
