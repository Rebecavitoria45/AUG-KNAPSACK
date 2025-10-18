import random
import numpy as np


class Individuo:
    def __init__(self, genes):
        self.genes = genes
        self.fitness = None

    def __repr__(self):
        return f"{self.genes} | fit={self.fitness}"


class AG:
    def __init__(self, pop_size, dim):
        self.pop_size = pop_size
        self.dim = dim
        self.pop = []
        self.tamanho_torneio = 3

        for pos in range(self.pop_size):
            genes = [random.randint(0, 1) for _ in range(self.dim)]
            ind = Individuo(genes)
            self.pop.append(ind)

    def __repr__(self):
        output = "Imprimindo AG\n"
        for ind in self.pop:
            output += str(ind) + "\n"
        return output
    
    def avaliar_pop(self):
        for ind in self.pop:
            valor_total, peso_total, eh_valido = knapsack(ind.genes, self.dim)
            ind.fitness = valor_total
    


    def selecao_torneio(self):
        competidores = random.sample(self.pop, self.tamanho_torneio)
        melhor = max(competidores, key=lambda ind: ind.fitness)
        return melhor

    def crossover(self, pai1, pai2, tipo="um_ponto", taxa_crossover=0.8):
        """
       Aplica crossover com probabilidade definida pela taxa
       """
        if random.random() >= taxa_crossover:
            return Individuo(pai1.genes.copy()), Individuo(pai2.genes.copy())

        genes1, genes2 = pai1.genes, pai2.genes
        tamanho = len(genes1)

        # --- Crossover de um ponto ---
        if tipo == "um_ponto":
            ponto = random.randint(1, tamanho - 1)
            filho1_genes = genes1[:ponto] + genes2[ponto:]
            filho2_genes = genes2[:ponto] + genes1[ponto:]

        # --- Crossover de dois pontos ---
        elif tipo == "dois_pontos":
            ponto1 = random.randint(1, tamanho - 2)
            ponto2 = random.randint(ponto1 + 1, tamanho - 1)
            filho1_genes = genes1[:ponto1] + genes2[ponto1:ponto2] + genes1[ponto2:]
            filho2_genes = genes2[:ponto1] + genes1[ponto1:ponto2] + genes2[ponto2:]

        # --- Crossover uniforme ---
        elif tipo == "uniforme":
            filho1_genes, filho2_genes = [], []
            for g1, g2 in zip(genes1, genes2):
                if random.random() < 0.5:
                    filho1_genes.append(g1)
                    filho2_genes.append(g2)
                else:
                    filho1_genes.append(g2)
                    filho2_genes.append(g1)
        else:
            raise ValueError("Tipo de crossover inválido. Use 'um_ponto', 'dois_pontos' ou 'uniforme'.")

        
        return Individuo(filho1_genes), Individuo(filho2_genes)
    
    def mutacao(self, ind, taxa_mutacao=0.02):
        for i in range(self.dim):
            if random.random() < taxa_mutacao:
                ind.genes[i] = 1 - ind.genes[i]
    
    def obter_elite(self):
      elite = sorted(self.pop, key=lambda ind: ind.fitness, reverse=True)[:2]  
      return [Individuo(e.genes[:]) for e in elite]



def _knapsack_constants(dim):
    GANHOS = []
    PESOS = []
    CAPACIDADE_MAXIMA = 0

    if dim == 20:
        GANHOS = [92, 4, 43, 83, 84, 68, 92, 82, 6, 44, 32, 18, 56, 83, 25, 96, 70, 48, 14, 58]
        PESOS = [44, 46, 90, 72, 91, 40, 75, 35, 8, 54, 78, 40, 77, 15, 61, 17, 75, 29, 75, 63]
        CAPACIDADE_MAXIMA = 878

    return GANHOS, PESOS, CAPACIDADE_MAXIMA


def knapsack(solution, dim=20):
    assert len(solution) == dim, "A solução deve ter exatamente 20 dimensões."

    GANHOS, PESOS, CAPACIDADE_MAXIMA = _knapsack_constants(dim)

    ganho_total = 0
    peso_total = 0

    for i in range(len(solution)):
        if solution[i] == 1:
            ganho_total += GANHOS[i]
            peso_total += PESOS[i]

    eh_valido = peso_total <= CAPACIDADE_MAXIMA

    if not eh_valido:
        ganho_total = 0

    return ganho_total, peso_total, eh_valido


def executar_aug(tipo_crossover):
    dim = 20
    pop_size = 50
    geracoes = 500
    
    ag = AG(pop_size, dim)
    ag.avaliar_pop()

    print("Iniciando execução do AG...\n")

    for geracao in range(geracoes):
        nova_pop = []

        elite = ag.obter_elite()
        nova_pop.extend(elite)

        while len(nova_pop) < ag.pop_size:
          
            pai1 = ag.selecao_torneio()
            pai2 = ag.selecao_torneio()

            filho1, filho2 = ag.crossover(pai1, pai2, tipo_crossover)

            ag.mutacao(filho1)
            ag.mutacao(filho2)

            nova_pop.extend([filho1, filho2])

        # --- avaliando a nova pop ---
        ag.pop = nova_pop[:ag.pop_size]
        ag.avaliar_pop()

        melhor = max(ag.pop, key=lambda ind: ind.fitness)
        print(f"Geração {geracao+1:03d} | Melhor fitness: {melhor.fitness}")

    # --- Resultado final ---
    melhor_global = max(ag.pop, key=lambda ind: ind.fitness)
    print("\nMelhor solução encontrada:")
    print(melhor_global)
    return melhor_global



if __name__ == "__main__":
   melhores_fitness_um_ponto = []
   print("--Executando o crossover de um ponto")
   for i in range(30):
       resultado = executar_aug("um_ponto")
       melhores_fitness_um_ponto.append(resultado.fitness)
       print("30 execuções:",melhores_fitness_um_ponto)

   np.savetxt("crossover_um_ponto",melhores_fitness_um_ponto, fmt='%d')
   
   melhores_fitness_dois_pontos = []
   print("--Executando o crossover de dois pontos")
   for i in range(30):
       resultado2 = executar_aug("dois_pontos")
       melhores_fitness_dois_pontos.append(resultado2.fitness)
       print("30 execuções:",melhores_fitness_dois_pontos)

   np.savetxt("crossover_dois_pontos",melhores_fitness_dois_pontos, fmt='%d')
   
   melhores_fitness_uniforme = []
   print("--Executando o crossover uniforme")
   for i in range(30):
       resultado3 = executar_aug("uniforme")
       melhores_fitness_uniforme.append(resultado3.fitness)
       print("30 execuções:",melhores_fitness_uniforme)

   np.savetxt("crossover_uniforme",melhores_fitness_uniforme, fmt='%d')
   
#Desvio padrão
print(f"Desvio padrão Crossover um ponto:{np.std(melhores_fitness_um_ponto)}")
print(f"Desvio padrão Crossover dois pontos:{np.std(melhores_fitness_dois_pontos)}")
print(f"Desvio padrão Crossover uniforme:{np.std(melhores_fitness_uniforme)}")
#média
print(f"Média Crossover um ponto:{np.mean(melhores_fitness_um_ponto)}")
print(f"Média Crossover dois pontos:{np.mean(melhores_fitness_dois_pontos)}")
print(f"Média Crossover uniforme:{np.mean(melhores_fitness_uniforme)}")