from binary_tree import BinaryTree

tree = BinaryTree()

tarefas = [
    {"nome": "Trabalho Python", "dias_restantes": 10},
    {"nome": "Prova Estatistica", "dias_restantes": 2},
    {"nome": "Projeto Engenharia", "dias_restantes": 5},
    {"nome": "Atividade Banco de Dados", "dias_restantes": 1}
]

for tarefa in tarefas:
    tree.insert(tarefa)

print("===== TAREFAS ORGANIZADAS =====")
tree.printInOrder()
