TreeTask 

Sobre o projeto

O TreeTask é uma aplicação desenvolvida em Python que utiliza conceitos de Machine Learning e estruturas de dados para auxiliar na organização de tarefas e na previsão de riscos de atraso.

O projeto utiliza uma Árvore de Decisão para analisar informações das tarefas e classificar o risco de atraso.

Além disso, utiliza uma Árvore Binária de Busca (BST) para organizar as tarefas de acordo com os dias restantes até o prazo.

Tecnologias utilizadas

* Python
* Pandas
* Scikit-learn
* Matplotlib
* Joblib
* Estrutura de Dados: Árvore Binária de Busca

Funcionalidades

* Treinamento de modelo de Machine Learning.
* Previsão de risco de atraso de tarefas.
* Organização de tarefas por prazo.
* Visualização da estrutura da árvore de decisão.
* Comparação do desempenho dos modelos.

Estrutura do projeto

TreeTask/
├── data/
│   └── dataset.csv
├── models/
│   ├── arvore_decisao.png
│   ├── comparacao_desempenho.png
│   └── modelo_treetask.pkl
├── src/
│   ├── main.py
│   ├── train.py
│   ├── predict.py
│   ├── binary_tree.py
│   └── test_binary_tree.py
├── .gitignore
├── README.md
└── requirements.txt

## Como executar

1. Clone o repositório:

git clone https://github.com/Gustavo101107/TreeTask.git

2. Entre na pasta:

cd TreeTask

3. Instale as dependências:

pip install -r requirements.txt

4. Execute a interface gráfica:

python src/interface.py

## Funcionalidades da interface

- Inserção dos dados da tarefa.
- Seleção do percentual de progresso.
- Seleção do nível de dificuldade.
- Definição das horas disponíveis por dia.
- Previsão do risco de atraso utilizando Machine Learning.
- Exibição visual do resultado da análise.