import pandas as pd

from sklearn.tree import DecisionTreeClassifier


# 1. Carregar o dataset
dados = pd.read_csv("data/dataset.csv")

# 2. Separar características e resultado
X = dados.drop("atraso", axis=1)
y = dados["atraso"]

# 3. Criar e treinar o modelo
modelo = DecisionTreeClassifier(random_state=42)
modelo.fit(X, y)


# 4. Receber informações da tarefa
print("===== TreeTask =====")
print("Sistema de previsão de atraso\n")

dias = int(input("Quantos dias faltam para o prazo? "))
progresso = float(input("Qual o percentual concluído? "))
dificuldade = int(input("Qual a dificuldade (1 a 5)? "))
horas = float(input("Quantas horas disponíveis por dia? "))


# 5. Organizar os dados para previsão
nova_tarefa = pd.DataFrame([{
    "dias_restantes": dias,
    "progresso": progresso,
    "dificuldade": dificuldade,
    "horas_disponiveis": horas
}])


# 6. Fazer a previsão
previsao = modelo.predict(nova_tarefa)


# 7. Apresentar o resultado
print("\n===== Resultado =====")

if previsao[0] == 1:
    print("ATENÇÃO: Existe risco de atraso!")
else:
    print("Tarefa com baixo risco de atraso.")