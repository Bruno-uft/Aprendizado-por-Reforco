# Q-Learning CliffWalking

Projeto em Python que utiliza **Q-Learning** para treinar um agente a atravessar o ambiente `CliffWalking-v1` do Gymnasium, chegando ao objetivo `G` sem cair no penhasco.

O agente aprende uma política ótima por meio de atualizações iterativas da Q-table, equilibrando exploração e exploração com estratégia ε-greedy e decaimento de ε.

## 🎬 Explicação em Vídeo

> **Assista à explicação do projeto:**

<p align="center">
  <a href="https://youtu.be/RFhkiV_kguw?si=uKg3ghNgpaFAmDW6">
    <img src="https://img.youtube.com/vi/RFhkiV_kguw/maxresdefault.jpg" alt="Demonstração em Vídeo" width="560" />
  </a>
</p>

<p align="center">
  <a href="https://youtu.be/RFhkiV_kguw?si=uKg3ghNgpaFAmDW6">
    <img src="https://img.shields.io/badge/YouTube-Assistir%20ao%20v%C3%ADdeo-red?style=for-the-badge&logo=youtube" alt="Assistir no YouTube" />
  </a>
</p>

---

## 📁 Estrutura do Projeto

```
CliffWalkingQLearning/
├── cliffwalking.py   # Ponto de entrada: treina Q-table, avalia, plota curva e demonstra
├── qtable.npy        # Q-table aprendida (gerada após o treino)
├── curva_aprendizado.png  # Gráfico da recompensa média móvel por episódio
├── README.md         # Este arquivo
```

## ⚙️ Requisitos

* Python 3
* `gymnasium`
* `numpy`
* `matplotlib`

Instale as dependências com:

```bash
pip install gymnasium numpy matplotlib
```

## 🚀 Como Executar

```bash
cd CliffWalkingQLearning
python3 cliffwalking.py
```

O programa:

1. Cria o ambiente `CliffWalking-v1` (grade 4×12)
2. Inicializa a Q-table com zeros
3. Avalia o agente antes do treino (política aleatória)
4. Treina por episódios com Q-learning e ε-greedy, imprimindo o progresso a cada 100 episódios
5. Avalia o agente após o treino
6. Imprime a política aprendida no terminal
7. Salva a curva de aprendizado em `curva_aprendizado.png`
8. Salva a Q-table em `qtable.npy`
9. Demonstra o agente atravessando o ambiente

Opções de linha de comando:

```bash
python3 cliffwalking.py --demo human   # abre janela gráfica do agente
python3 cliffwalking.py --demo nenhum  # não mostra demonstração visual
python3 cliffwalking.py --episodios 1000
```

Exemplo de saída no terminal:

```
Antes do treino: recompensa -200 | passos 200 | chegou ao objetivo: False

Treinando...
Episódio  100 | epsilon 0.366 | média (últimos 50):  -295.9
Episódio  200 | epsilon 0.134 | média (últimos 50):   -96.4
Episódio  300 | epsilon 0.050 | média (últimos 50):   -28.8
Episódio  400 | epsilon 0.050 | média (últimos 50):   -32.9
Episódio  500 | epsilon 0.050 | média (últimos 50):   -26.7

Depois do treino: recompensa -13 | passos 13 | chegou ao objetivo: True

Política aprendida:
 ← ← ↓ → ↓ ↓ → → → → → ↓
 ↓ ↓ → → ↓ → → ↓ ↓ → ↓ ↓
 → → → → → → → → → → → ↓
 ↑ C C C C C C C C C C G

Demonstração concluída. Recompensa total: -13
```

## 🗺️ Ambiente (CliffWalking-v1)

Grade de 4 linhas × 12 colunas:

| Símbolo | Significado |
|---------|-------------|
| `S` | Posição inicial (canto inferior esquerdo) |
| `G` | Objetivo (canto inferior direito) |
| `C` | Penhasco (cair resulta em recompensa -100 e reinício do episódio) |
| `o` | Caminho livre (recompensa -1 por passo) |

O agente recebe recompensa -1 a cada passo e -100 ao cair no penhasco. O episódio termina ao atingir `G` ou ao cair no penhasco, ou ao atingir o limite de passos (200).

## 🔧 Hiperparâmetros (`cliffwalking.py`)

Definidos como constantes no topo do arquivo:

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `ALPHA` | 0.5 | Taxa de aprendizado (passo da atualização Q) |
| `GAMMA` | 0.99 | Fator de desconto de recompensas futuras |
| `EPSILON_INICIAL` | 1.0 | Exploração inicial (100% aleatório) |
| `EPSILON_MIN` | 0.05 | Valor mínimo de ε após decaimento |
| `EPSILON_DECAY` | 0.99 | Fator de decaimento de ε por episódio |
| `EPISODIOS` | 500 | Número de episódios de treino |
| `LIMITE_PASSOS` | 200 | Passos máximos por episódio |
| `LINHAS, COLUNAS` | 4, 12 | Dimensões do ambiente |

Para ajustar, edite as constantes no início de `cliffwalking.py`.

## 🧠 Como Funciona o Q-Learning

### 1. Representação — Q-table

A Q-table é uma matriz `n_states × n_actions` (48 × 12 para o CliffWalking), inicializada com zeros. Cada célula `Q[s, a]` estima o retorno esperado de executar a ação `a` no estado `s`.

### 2. Seleção de Ação — ε-greedy

`escolher_acao()`:

* Com probabilidade `ε`, escolhe uma ação aleatória (exploração).
* Caso contrário, escolhe a ação de maior Q para o estado atual (exploração), quebrando empates aleatoriamente.

### 3. Atualização Q

`atualizar_q()` aplica a equação de Bellman:

```
Q(s, a) += ALPHA * (recompensa + GAMMA * max(Q(s')) - Q(s, a))
```

Se o episódio terminou, o valor futuro é zero.

### 4. Treinamento

`treinar()` executa episódios completos:

1. Reinicia o ambiente e obtém o estado inicial.
2. Enquanto não terminar:
   * Escolhe ação ε-greedy.
   * Executa a ação, observa recompensa e próximo estado.
   * Atualiza a Q-table.
   * Acumula a recompensa total.
3. Decai ε: `ε = max(ε_min, ε * EPSILON_DECAY)`.
4. Registra a recompensa do episódio.

A cada 100 episódios, imprime o episódio atual, ε e a média das últimas 50 recompensas.

### 5. Avaliação e Política

`avaliar()` roda o agente com `ε = 0` (sempre a ação gulosa) e retorna recompensa total, passos e se chegou ao objetivo.

`mostrar_politica()` imprime a melhor ação de cada estado como seta (`↑ → ↓ ←`), marcando `C` no penhasco e `G` no objetivo.

### 6. Curva de Aprendizado

`salvar_grafico()` plota a recompensa média móvel (janela de 20 episódios) e salva em `curva_aprendizado.png`, servindo para visualizar a convergência do aprendizado.

## 📊 Log de Treinamento

Saída típica durante o treino:

```
Episódio  100 | epsilon 0.366 | média (últimos 50):  -295.9
Episódio  200 | epsilon 0.134 | média (últimos 50):   -96.4
Episódio  300 | epsilon 0.050 | média (últimos 50):   -28.8
Episódio  400 | epsilon 0.050 | média (últimos 50):   -32.9
Episódio  500 | epsilon 0.050 | média (últimos 50):   -26.7
```

A curva gerada em `curva_aprendizado.png` mostra a evolução da recompensa média móvel ao longo dos episódios, evidenciando a melhoria do agente à medida que ε decai.
