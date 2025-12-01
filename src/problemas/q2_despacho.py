import numpy as np
import matplotlib.pyplot as plt
import otimo

CUSTOS = np.array([
    [0.15, 38.0, 756.0],
    [0.10, 46.0, 451.0],
    [0.25, 40.0, 1049.0], 
])

MATRIZ_PERDAS_B = np.array([
    [0.000049, 0.000014, 0.000015],
    [0.000014, 0.000045, 0.000016],
    [0.000015, 0.000016, 0.000039],
])

DEMANDA = 850.0 # em mw

def funcao_objetivo(vetor_potencias):
    p = np.asarray(vetor_potencias, dtype=float).reshape(-1)
    custo_total = 0.0
    for i in range(3):
        a, b, c = CUSTOS[i]
        pi = p[i]
        custo_total += a * (pi ** 2) + b * pi + c
    return float(custo_total)


def calcular_perdas(vetor_potencias):
    p = np.asarray(vetor_potencias, dtype=float).reshape(-1)
    return float(p @ MATRIZ_PERDAS_B @ p)


def restricao_igualdade(vetor_potencias):
    p = np.asarray(vetor_potencias, dtype=float).reshape(-1)
    perdas = calcular_perdas(p)
    return float(np.sum(p) - DEMANDA - perdas)


def restricoes_desigualdade(vetor_potencias):
    p1, p2, p3 = np.asarray(vetor_potencias, dtype=float).reshape(-1)

    lista_g = []

    lista_g.append(150.0 - p1) # p1 >= 150  -> 150 - p1 <= 0
    lista_g.append(p1 - 600.0) # p1 <= 600  -> p1 - 600 <= 0

    lista_g.append(100.0 - p2) # por ai vai
    lista_g.append(p2 - 400.0)

    lista_g.append(50.0 - p3)
    lista_g.append(p3 - 200.0)

    return np.array(lista_g, dtype=float)
class MetodoPenalidadeExterior:
    def __init__(self, metodo_irrestrito):
        self.metodo_irrestrito = metodo_irrestrito
        self.historico = []

    def resolva(self, ponto_inicial, r_inicial=1.0,
                fator_aumento=10.0, max_iter_externa=20,
                tolerancia=1e-4):
        p = np.array(ponto_inicial, dtype=float)

        self.historico = []

        print("\n[Penalidade Exterior – Q2] Iniciando...")
        print(f"{'Iter':<5} {'r':<12} {'f(x)':<14} {'|h(x)|':<14} {'Max violação':<14}")

        r = r_inicial
        solucao_final = None

        for k in range(max_iter_externa):

            def funcao_penalizada(p_val):
                h = restricao_igualdade(p_val)
                g = restricoes_desigualdade(p_val)

                termo_igualdade = h ** 2
                violacoes = np.maximum(g, 0.0)
                termo_desigualdades = np.sum(violacoes ** 2)

                return float(
                    funcao_objetivo(p_val) + r * (termo_igualdade + termo_desigualdades)
                )

            solucao = self.metodo_irrestrito.resolva(funcao_penalizada, p)
            p_novo = solucao.x

            h_novo = restricao_igualdade(p_novo)
            g_novo = restricoes_desigualdade(p_novo)

            erro_igualdade = abs(h_novo)
            max_violacao = float(np.max(np.maximum(g_novo, 0.0)))
            valor_f = float(funcao_objetivo(p_novo))
            deslocamento = float(np.linalg.norm(p_novo - p))

            print(f"{k:<5d} {r:<12.3e} {valor_f:<14.6f} {erro_igualdade:<14.6e} {max_violacao:<14.6f}")

            self.historico.append({
                "iteracao": k,
                "r": r,
                "valor_f": valor_f,
                "erro_igualdade": erro_igualdade,
                "max_violacao": max_violacao,
            })

            if (erro_igualdade < tolerancia and
                max_violacao < tolerancia and
                deslocamento < tolerancia):
                solucao_final = solucao
                break

            p = p_novo
            r *= fator_aumento
            solucao_final = solucao

        return solucao_final


class MetodoLagrangeanoAumentado:
    def __init__(self, metodo_irrestrito):
        self.metodo_irrestrito = metodo_irrestrito
        self.historico = []

    def resolva(self, ponto_inicial, r_inicial=1.0,
                fator_aumento=2.0, max_iter_externa=20,
                tolerancia=1e-4):
        p = np.array(ponto_inicial, dtype=float)

        self.historico = []

        multiplicador_igualdade = 0.0

        lambdas = np.zeros_like(restricoes_desigualdade(p))

        print("\n[Lagrangeano Aumentado – Q2] Iniciando...")
        print(f"{'Iter':<5} {'r':<12} {'f(x)':<14} {'|h(x)|':<14} {'Max violação':<14}")

        r = r_inicial
        solucao_final = None

        for k in range(max_iter_externa):

            def funcao_phr(p_val):
                valor_f = funcao_objetivo(p_val)

                h = restricao_igualdade(p_val)
                termo_h = multiplicador_igualdade * h + (r / 2.0) * (h ** 2)

                g = restricoes_desigualdade(p_val)
                termo_g = 0.0
                for i in range(len(g)):
                    psi_i = max(0.0, g[i] + lambdas[i] / r)
                    termo_g += (psi_i ** 2 - (lambdas[i] / r) ** 2)

                return float(valor_f + termo_h + (r / 2.0) * termo_g)

            solucao = self.metodo_irrestrito.resolva(funcao_phr, p)
            p_novo = solucao.x

            h_novo = restricao_igualdade(p_novo)
            g_novo = restricoes_desigualdade(p_novo)

            erro_igualdade = abs(h_novo)
            max_violacao = float(np.max(np.maximum(g_novo, 0.0)))
            valor_f = float(funcao_objetivo(p_novo))
            deslocamento = float(np.linalg.norm(p_novo - p))

            print(f"{k:<5d} {r:<12.3e} {valor_f:<14.6f} {erro_igualdade:<14.6e} {max_violacao:<14.6f}")

            self.historico.append({
                "iteracao": k,
                "r": r,
                "valor_f": valor_f,
                "erro_igualdade": erro_igualdade,
                "max_violacao": max_violacao,
            })

            if (erro_igualdade < tolerancia and
                max_violacao < tolerancia and
                deslocamento < tolerancia):
                solucao_final = solucao
                break

            multiplicador_igualdade = multiplicador_igualdade + r * h_novo
            lambdas = np.maximum(0.0, lambdas + r * g_novo)

            p = p_novo
            r *= fator_aumento
            solucao_final = solucao

        return solucao_final


def plotar_convergencia_q2(metodo_ext, metodo_alm,
                           caminho_arquivo="q2_convergencia_metodos.png"):
    plt.figure()

    if metodo_ext.historico:
        iter_ext = [h["iteracao"] for h in metodo_ext.historico]
        f_ext = [h["valor_f"] for h in metodo_ext.historico]
        plt.plot(iter_ext, f_ext, marker="o", label="Penalidade Exterior")

    if metodo_alm.historico:
        iter_alm = [h["iteracao"] for h in metodo_alm.historico]
        f_alm = [h["valor_f"] for h in metodo_alm.historico]
        plt.plot(iter_alm, f_alm, marker="^", label="Lagrangeano Aumentado")

    plt.xlabel("Iteração externa")
    plt.ylabel("Valor da função objetivo f(x)")
    plt.title("Convergência dos métodos – Questão 2 (Despacho Econômico)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(caminho_arquivo, dpi=300)
    plt.close()
    print(f"Gráfico de convergência salvo em: {caminho_arquivo}")

if __name__ == "__main__":
    ponto_inicial = np.array([300.0, 300.0, 100.0])

    metodo_irrestrito = otimo.NelderMeadSimplex(
        maxit=1000,
        maxaval=10000,
        precisao=1e-5
    )

    print("=== QUESTÃO 2 – DESPACHO ECONÔMICO ===")

    metodo_ext = MetodoPenalidadeExterior(metodo_irrestrito)
    sol_ext = metodo_ext.resolva(ponto_inicial)

    p_ext = sol_ext.x
    perdas_ext = calcular_perdas(p_ext)
    balanco_ext = restricao_igualdade(p_ext)

    print("\n[Resultado – Penalidade Exterior]")
    print(sol_ext)
    print("P* =", p_ext)
    print("Custo total =", funcao_objetivo(p_ext))
    print("Perdas PL =", perdas_ext)
    print("h(P*) =", balanco_ext)
    print("g(P*) =", restricoes_desigualdade(p_ext))

    metodo_alm = MetodoLagrangeanoAumentado(metodo_irrestrito)
    sol_alm = metodo_alm.resolva(ponto_inicial)

    p_alm = sol_alm.x
    perdas_alm = calcular_perdas(p_alm)
    balanco_alm = restricao_igualdade(p_alm)

    print("\n[Resultado – Lagrangeano Aumentado]")
    print(sol_alm)
    print("P* =", p_alm)
    print("Custo total =", funcao_objetivo(p_alm))
    print("Perdas PL =", perdas_alm)
    print("h(P*) =", balanco_alm)
    print("g(P*) =", restricoes_desigualdade(p_alm))

    plotar_convergencia_q2(
        metodo_ext,
        metodo_alm,
        caminho_arquivo="../../resultados/q2/q2_convergencia_metodos.png"
    )
