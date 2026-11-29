class Node:
    def __init__(self, tarefa):
        self.tarefa = tarefa
        self.left = None
        self.right = None


class BinaryTree:

    # Inicializa uma árvore vazia
    def __init__(self):
        self.root = None

    # Verifica se a árvore está vazia
    def isEmpty(self):
        return self.root is None

    # Insere uma tarefa na árvore
    def insert(self, tarefa):
        newNode = Node(tarefa)

        if self.isEmpty():
            self.root = newNode
            return

        self.insertRecursive(self.root, newNode)

    # Insere recursivamente de acordo com os dias restantes
    def insertRecursive(self, currentNode, newNode):

        dias_novos = newNode.tarefa["dias_restantes"]
        dias_atual = currentNode.tarefa["dias_restantes"]

        if dias_novos < dias_atual:

            if currentNode.left is None:
                currentNode.left = newNode
            else:
                self.insertRecursive(currentNode.left, newNode)

        else:

            if currentNode.right is None:
                currentNode.right = newNode
            else:
                self.insertRecursive(currentNode.right, newNode)

    # Exibe as tarefas em ordem crescente de dias restantes
    def printInOrder(self):
        self.printInOrderRecursive(self.root)

    # Percorre a árvore recursivamente
    def printInOrderRecursive(self, currentNode):

        if currentNode is not None:

            # Primeiro visita a esquerda
            self.printInOrderRecursive(currentNode.left)

            # Depois exibe a tarefa
            tarefa = currentNode.tarefa

            print(
                f"Tarefa: {tarefa['nome']} | "
                f"Dias restantes: {tarefa['dias_restantes']}"
            )

            # Por último visita a direita
            self.printInOrderRecursive(currentNode.right)