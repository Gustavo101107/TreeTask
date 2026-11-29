import pandas as pd
import joblib


def executar_previsao():

    # 1. Carregar o modelo treinado
    modelo = joblib.load("models/modelo_treetask.pkl")

    # 2. Receber informações da tarefa
    print("===== TreeTask =====")
    print("Sistema de previsão de atraso\n")

    dias = int(input("Quantos dias faltam para o prazo? "))
    progresso = float(input("Qual o percentual concluído? "))
    dificuldade = int(input("Qual a dificuldade (1 a 5)? "))
    horas = float(input("Quantas horas disponíveis por dia? "))

    # 3. Organizar os dados para previsão
    nova_tarefa = pd.DataFrame([{
        "dias_restantes": dias,
        "progresso": progresso,
        "dificuldade": dificuldade,
        "horas_disponiveis": horas
    }])

    # 4. Fazer a previsão
    previsao = modelo.predict(nova_tarefa)

    # 5. Apresentar o resultado
    print("\n===== Resultado =====")

    if previsao[0] == 1:
        print("ATENÇÃO: Existe risco de atraso!")
    else:
        print("Tarefa com baixo risco de atraso.")