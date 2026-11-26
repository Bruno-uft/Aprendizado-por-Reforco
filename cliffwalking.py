import argparse
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

ALPHA = 0.5
GAMMA = 0.99
EPSILON_INICIAL = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99
EPISODIOS = 500
LIMITE_PASSOS = 200
LINHAS, COLUNAS = 4, 12
SETAS = ["↑", "→", "↓", "←"]

def criar_ambiente(modo=None):
    return gym.make("CliffWalking-v1", render_mode=modo, max_episode_steps=LIMITE_PASSOS)

def criar_qtable(env):
    return np.zeros((env.observation_space.n, env.action_space.n))

def escolher_acao(env, qtable, estado, epsilon):
    if np.random.rand() < epsilon:
        return env.action_space.sample()
    melhores = np.flatnonzero(qtable[estado] == qtable[estado].max())
    return np.random.choice(melhores)

def atualizar_q(qtable, estado, acao, recompensa, proximo, terminou):
    futuro = 0.0 if terminou else GAMMA * qtable[proximo].max()
    qtable[estado, acao] += ALPHA * (recompensa + futuro - qtable[estado, acao])

def treinar(env, qtable, episodios=EPISODIOS):
    epsilon = EPSILON_INICIAL
    recompensas = []
    for episodio in range(1, episodios + 1):
        estado, _ = env.reset()
        fim, total = False, 0
        while not fim:
            acao = escolher_acao(env, qtable, estado, epsilon)
            proximo, recompensa, terminou, truncou, _ = env.step(acao)
            atualizar_q(qtable, estado, acao, recompensa, proximo, terminou)
            estado = proximo
            total += recompensa
            fim = terminou or truncou
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        recompensas.append(total)
        if episodio % 100 == 0:
            media = np.mean(recompensas[-50:])
            print(f"Episódio {episodio:4d} | epsilon {epsilon:.3f} | média (últimos 50): {media:7.1f}")
    return recompensas

def avaliar(env, qtable):
    estado, _ = env.reset()
    fim, total, passos = False, 0, 0
    while not fim:
        estado, recompensa, terminou, truncou, _ = env.step(np.argmax(qtable[estado]))
        total += recompensa
        passos += 1
        fim = terminou or truncou

    return total, passos, terminou

def mostrar_politica(qtable):
    print("\nPolítica aprendida:")
    for linha in range(LINHAS):
        texto = ""
        for coluna in range(COLUNAS):
            estado = linha * COLUNAS + coluna
            if linha == LINHAS - 1 and 0 < coluna < COLUNAS - 1:
                texto += " C"
            elif estado == LINHAS * COLUNAS - 1:
                texto += " G"
            else:
                texto += " " + SETAS[np.argmax(qtable[estado])]
        print(texto)

def demonstrar(qtable, modo):
    env = criar_ambiente(modo)
    estado, _ = env.reset()
    fim, total = False, 0
    while not fim:
        if modo == "ansi":
            print(env.render())
        estado, recompensa, terminou, truncou, _ = env.step(np.argmax(qtable[estado]))
        total += recompensa
        fim = terminou or truncou
        time.sleep(0.4 if modo == "human" else 0)
    print(f"Demonstração concluída. Recompensa total: {total}")
    env.close()

def salvar_grafico(recompensas, caminho="curva_aprendizado.png", janela=20):
    suave = np.convolve(recompensas, np.ones(janela) / janela, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(suave)
    plt.ylim(bottom=-300)
    plt.xlabel("Episódio")
    plt.ylabel(f"Recompensa (média móvel de {janela})")
    plt.title("Q-Learning no CliffWalking")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=["human", "ansi", "nenhum"], default="ansi",
                        help="forma de exibir o agente treinado")
    parser.add_argument("--episodios", type=int, default=EPISODIOS)
    args = parser.parse_args()

    env = criar_ambiente()
    qtable = criar_qtable(env)

    total, passos, chegou = avaliar(env, qtable)
    print(f"Antes do treino: recompensa {total} | passos {passos} | chegou ao objetivo: {chegou}")

    print("\nTreinando...")
    recompensas = treinar(env, qtable, args.episodios)

    total, passos, chegou = avaliar(env, qtable)
    print(f"\nDepois do treino: recompensa {total} | passos {passos} | chegou ao objetivo: {chegou}")

    mostrar_politica(qtable)
    salvar_grafico(recompensas)
    np.save("qtable.npy", qtable)

    if args.demo != "nenhum":
        demonstrar(qtable, args.demo)

if __name__ == "__main__":
    main()