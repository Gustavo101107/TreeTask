from sklearn.model_selection import cross_val_score
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Carregar o dataset
dados = pd.read_csv("data/dataset.csv")

# 2. Analisar o dataset
print("\n--- ANÁLISE DO DATASET ---")

total = len(dados)

sem_atraso = (dados["atraso"] == 0).sum()
com_atraso = (dados["atraso"] == 1).sum()

print(f"Total de registros: {total}")
print(f"Sem atraso: {sem_atraso}")
print(f"Com atraso: {com_atraso}")

print(f"Percentual sem atraso: {(sem_atraso / total) * 100:.2f}%")
print(f"Percentual com atraso: {(com_atraso / total) * 100:.2f}%")

# 3. Separar características e resultado esperado
X = dados.drop("atraso", axis=1)
y = dados["atraso"]

# Validação cruzada
print("\n--- VALIDAÇÃO CRUZADA ---")

for profundidade in [1, 3, 5]:

    modelo_cv = DecisionTreeClassifier(
        max_depth=profundidade,
        random_state=42
    )

    resultados = cross_val_score(
        modelo_cv,
        X,
        y,
        cv=5,
        scoring="accuracy"
    )

    print(f"\nProfundidade: {profundidade}")
    print(f"Resultados: {resultados}")
    print(f"Média: {resultados.mean() * 100:.2f}%")
# 4. Dividir os dados em treinamento e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Comparar diferentes profundidades
print("\n--- COMPARAÇÃO DE PROFUNDIDADES ---")

for profundidade in [1, 3, 5]:

    modelo_teste = DecisionTreeClassifier(
        max_depth=profundidade,
        random_state=42
    )

    modelo_teste.fit(X_treino, y_treino)

    previsoes_teste = modelo_teste.predict(X_teste)

    acuracia_teste = accuracy_score(
        y_teste,
        previsoes_teste
    )

    print(
        f"Profundidade {profundidade}: "
        f"{acuracia_teste * 100:.2f}%"
    )

# 6. Criar a árvore de decisão principal
modelo = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

# 7. Treinar o modelo
modelo.fit(X_treino, y_treino)

# 8. Fazer previsões
previsoes = modelo.predict(X_teste)

# 9. Comparar desempenho de treinamento e teste

previsoes_treino = modelo.predict(X_treino)

acuracia_treino = accuracy_score(
    y_treino,
    previsoes_treino
)

acuracia_teste = accuracy_score(
    y_teste,
    previsoes
)

print("\n--- ANÁLISE DE GENERALIZAÇÃO ---")

print(f"Acurácia no treinamento: {acuracia_treino * 100:.2f}%")
print(f"Acurácia no teste: {acuracia_teste * 100:.2f}%")
# Gráfico de comparação de desempenho
# 12. Criar gráfico de desempenho

categorias = ["Treinamento", "Teste"]

resultados = [
    acuracia_treino * 100,
    acuracia_teste * 100
]

plt.figure(figsize=(8, 5))

plt.bar(categorias, resultados)

plt.ylim(0, 100)

plt.ylabel("Acurácia (%)")

plt.title("Desempenho do modelo TreeTask")

plt.savefig("models/comparacao_desempenho.png")

print("\nGráfico de desempenho salvo com sucesso!")

categorias = ["Treinamento", "Teste"]

resultados = [
    acuracia_treino * 100,
    acuracia_teste * 100
]

plt.figure(figsize=(8, 5))

plt.bar(categorias, resultados)

plt.ylim(0, 100)
plt.ylabel("Acurácia (%)")
plt.title("Desempenho do modelo TreeTask")

plt.savefig("models/comparacao_desempenho.png")

print("Gráfico de desempenho salvo com sucesso!")
# 9. Avaliar o modelo
precisao = accuracy_score(y_teste, previsoes)

print("\n--- RESULTADO DO TREINAMENTO ---")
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
print(confusion_matrix(
    y_teste,
    previsoes,
    labels=[0, 1]
))

# 10. Gerar visualização da árvore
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

print("\nÁrvore salva com sucesso!")

# 11. Salvar o modelo treinado
joblib.dump(modelo, "models/modelo_treetask.pkl")

print("Modelo salvo com sucesso!")
print("\nGráfico de desempenho salvo com sucesso!")