from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# 1. Carregar o dataset
dados = pd.read_csv("data/dataset.csv")

# 2. Separar as características e o resultado esperado
X = dados.drop("atraso", axis=1)
y = dados["atraso"]

# 3. Dividir os dados em treinamento e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. Criar a Árvore de Decisão
modelo = DecisionTreeClassifier(random_state=42)

# 5. Treinar o modelo
modelo.fit(X_treino, y_treino)

# 6. Fazer previsões
previsoes = modelo.predict(X_teste)

# 7. Avaliar a precisão
precisao = accuracy_score(y_teste, previsoes)

print("Modelo treinado com sucesso!")

print(f"\nAcurácia: {precisao * 100:.2f}%")

print("\nRelatório de classificação:")
print(classification_report(
    y_teste,
    previsoes,
    labels=[0, 1],
    target_names=["Sem atraso", "Com atraso"],
    zero_division=0
))

print("\nMatriz de confusão:")
print(confusion_matrix(y_teste, previsoes, labels=[0, 1]))
plt.figure(figsize=(15, 8))

plot_tree(
    modelo,
    feature_names=X.columns,
    class_names=["Sem atraso", "Com atraso"],
    filled=True,
    rounded=True
)

plt.title("Árvore de Decisão - TreeTask")

plt.savefig("models/arvore_decisao.png")

print("Árvore salva com sucesso!")
joblib.dump(modelo, "models/modelo_treetask.pkl")

print("Modelo salvo com sucesso!")