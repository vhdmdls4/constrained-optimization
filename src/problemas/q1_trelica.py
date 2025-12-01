import numpy as np
import matplotlib.pyplot as plt
import otimo

PESO_CARGA = 20.0
RAIZ2 = np.sqrt(2.0)

LIMITE_INFERIOR = 0.1
LIMITE_SUPERIOR = 5.0

def _descompactar_vetor(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    return x[0], x[1]


def funcao_objetivo(x):
    x1, x2 = _descompactar_vetor(x)
    return float(2.0 * RAIZ2 * x1 + x2)


def restricoes(x):
    x1, x2 = _descompactar_vetor(x)

    if x1 <= 1e-6 or x2 <= 1e-6:
        return np.full(7, 1e5, dtype=float)

    denominador_comum = (RAIZ2 * x1 ** 2) + (2.0 * x1 * x2)

    #  P * (x2 + sqrt(2)*x1) / (sqrt(2)*x1^2 + 2*x1*x2) <= 20
    tensao_12 = PESO_CARGA * (x2 + RAIZ2 * x1) / denominador_comum
    g1 = tensao_12 - 20.0  # <= 0

    #  P / (x1 + sqrt(2)*x2) <= 20
    tensao_central = PESO_CARGA / (x1 + RAIZ2 * x2)
    g2 = tensao_central - 20.0  # <= 0

    #  -P * x2 / (sqrt(2)*x1^2 + 2*x1*x2) <= -5
    #  => -P*x2/denom + 5 <= 0
    termo_negativo = -PESO_CARGA * x2 / denominador_comum
    g3 = termo_negativo + 5.0  # <= 0

    # --- Eq. (1e): limites de caixa 0.1 <= x1, x2 <= 5 ---
    g4 = LIMITE_INFERIOR - x1      # 0.1 - x1 <= 0  => x1 >= 0.1
    g5 = x1 - LIMITE_SUPERIOR      # x1 - 5   <= 0  => x1 <= 5
    g6 = LIMITE_INFERIOR - x2      # 0.1 - x2 <= 0
    g7 = x2 - LIMITE_SUPERIOR      # x2 - 5   <= 0

    return np.array([g1, g2, g3, g4, g5, g6, g7], dtype=float)

class MetodoPenalidadeExterior:
    def __init__(self, metodo_irrestrito):
        self.metodo_irrestrito = metodo_irrestrito
        self.historico = []

    def resolva(self, ponto_inicial, r_inicial=1.0,
                fator_aumento=10.0, max_iter_externa=20,
                tolerancia=1e-4):
        x = np.array(ponto_inicial, dtype=float)

        self.historico = []

        print("\n[Penalidade Exterior] Iniciando...")
        print(f"{'Iter':<5} {'r':<12} {'f(x)':<14} {'Max violação':<14}")

        r = r_inicial
        solucao_final = None

        for k in range(max_iter_externa):

            def funcao_penalizada(x_val):
                g = restricoes(x_val)
                violacoes = np.maximum(g, 0.0)
                termo_penalidade = np.sum(violacoes ** 2)
                return float(funcao_objetivo(x_val) + r * termo_penalidade)

            solucao = self.metodo_irrestrito.resolva(funcao_penalizada, x)
            x_novo = solucao.x
            g_novo = restricoes(x_novo)

            max_violacao = float(np.max(np.maximum(g_novo, 0.0)))
            valor_f = float(funcao_objetivo(x_novo))

            print(f"{k:<5d} {r:<12.3e} {valor_f:<14.6f} {max_violacao:<14.6f}")

            self.historico.append({
                "iteracao": k,
                "r": r,
                "valor_f": valor_f,
                "max_violacao": max_violacao,
            })

            if max_violacao < tolerancia and \
               np.linalg.norm(x_novo - x) < tolerancia:
                solucao_final = solucao
                break

            x = x_novo
            r *= fator_aumento
            solucao_final = solucao

        return solucao_final


class MetodoPenalidadeInterior:
    def __init__(self, metodo_irrestrito):
        self.metodo_irrestrito = metodo_irrestrito
        self.historico = []

    def resolva(self, ponto_inicial, r_inicial=10.0,
                fator_reducao=0.1, max_iter_externa=20,
                tolerancia=1e-4):
        x = np.array(ponto_inicial, dtype=float)

        self.historico = []

        print("\n[Penalidade Interior] Iniciando...")

        g_inicio = restricoes(x)
        if np.any(g_inicio >= 0.0):
            print("AVISO: ponto inicial não é estritamente viável, "
                  "o método de barreira pode falhar.")

        print(f"{'Iter':<5} {'r':<12} {'f(x)':<14} {'Max violação':<14}")

        r = r_inicial
        solucao_final = None

        for k in range(max_iter_externa):

            def funcao_barreira(x_val):
                g = restricoes(x_val)
                # se algum g_i(x) >= 0 penaliza forte
                if np.any(g >= -1e-9):
                    return float(1e20)
                termo_barreira = -np.sum(np.log(-g))
                return float(funcao_objetivo(x_val) + r * termo_barreira)

            solucao = self.metodo_irrestrito.resolva(funcao_barreira, x)
            x_novo = solucao.x
            g_novo = restricoes(x_novo)

            max_violacao = float(np.max(g_novo))
            valor_f = float(funcao_objetivo(x_novo))
            deslocamento = float(np.linalg.norm(x_novo - x))

            print(f"{k:<5d} {r:<12.3e} {valor_f:<14.6f} {max_violacao:<14.6f}")

            self.historico.append({
                "iteracao": k,
                "r": r,
                "valor_f": valor_f,
                "max_violacao": max_violacao,
            })

            if deslocamento < tolerancia:
                solucao_final = solucao
                break

            x = x_novo
            r *= fator_reducao
            solucao_final = solucao

        return solucao_final


class MetodoLagrangeanoAumentado:
    def __init__(self, metodo_irrestrito):
        self.metodo_irrestrito = metodo_irrestrito
        self.historico = []

    def resolva(self, ponto_inicial, r_inicial=1.0,
                fator_aumento=2.0, max_iter_externa=20,
                tolerancia=1e-4):
        x = np.array(ponto_inicial, dtype=float)

        self.historico = []

        lambdas = np.zeros_like(restricoes(x))

        print("\n[Lagrangeano Aumentado] Iniciando...")
        print(f"{'Iter':<5} {'r':<12} {'f(x)':<14} {'Max violação':<14}")

        r = r_inicial
        solucao_final = None

        for k in range(max_iter_externa):

            def funcao_phr(x_val):
                g = restricoes(x_val)
                valor_f = funcao_objetivo(x_val)

                termo_aumentado = 0.0
                for i in range(len(g)):
                    #phr para g_i(x) <= 0:
                    # psi_i = max(0, g_i + lambda_i/r)
                    psi_i = max(0.0, g[i] + lambdas[i] / r)
                    termo_aumentado += (psi_i ** 2 - (lambdas[i] / r) ** 2)

                return float(valor_f + (r / 2.0) * termo_aumentado)

            solucao = self.metodo_irrestrito.resolva(funcao_phr, x)
            x_novo = solucao.x
            g_novo = restricoes(x_novo)

            max_violacao = float(np.max(np.maximum(g_novo, 0.0)))
            valor_f = float(funcao_objetivo(x_novo))
            deslocamento = float(np.linalg.norm(x_novo - x))

            print(f"{k:<5d} {r:<12.3e} {valor_f:<14.6f} {max_violacao:<14.6f}")

            self.historico.append({
                "iteracao": k,
                "r": r,
                "valor_f": valor_f,
                "max_violacao": max_violacao,
            })

            if max_violacao < tolerancia and deslocamento < tolerancia:
                solucao_final = solucao
                break

            lambdas = np.maximum(0.0, lambdas + r * g_novo)

            x = x_novo
            r *= fator_aumento
            solucao_final = solucao

        return solucao_final


# PLOTAGEMMM

def plotar_convergencia_q1(metodo_ext, metodo_int, metodo_alm,
                           caminho_arquivo="q1_convergencia_metodos.png"):
    """
    Gera um gráfico comparando a convergência dos três métodos:
    valor da função objetivo f(x) ao longo das iterações externas.
    """
    plt.figure()

    if metodo_ext.historico:
        iter_ext = [h["iteracao"] for h in metodo_ext.historico]
        f_ext = [h["valor_f"] for h in metodo_ext.historico]
        plt.plot(iter_ext, f_ext, marker="o", label="Penalidade Exterior")

    if metodo_int.historico:
        iter_int = [h["iteracao"] for h in metodo_int.historico]
        f_int = [h["valor_f"] for h in metodo_int.historico]
        plt.plot(iter_int, f_int, marker="s", label="Penalidade Interior")

    if metodo_alm.historico:
        iter_alm = [h["iteracao"] for h in metodo_alm.historico]
        f_alm = [h["valor_f"] for h in metodo_alm.historico]
        plt.plot(iter_alm, f_alm, marker="^", label="Lagrangeano Aumentado")

    plt.xlabel("Iteração externa")
    plt.ylabel("Valor da função objetivo f(x)")
    plt.title("Convergência dos métodos – Questão 1 (Treliça)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(caminho_arquivo, dpi=300)
    plt.close()
    print(f"Gráfico de convergência salvo em: {caminho_arquivo}")

if __name__ == "__main__":
    # cfrme o enunciado
    ponto_inicial = np.array([1.0, 3.0])

    metodo_irrestrito = otimo.NelderMeadSimplex(
        maxit=500,
        maxaval=5000,
        precisao=1e-5
    )

    print("=== QUESTÃO 1 – TRELIÇA DE TRÊS BARRAS ===")

    metodo_ext = MetodoPenalidadeExterior(metodo_irrestrito)
    sol_ext = metodo_ext.resolva(ponto_inicial)

    print("\n[Resultado – Penalidade Exterior]")
    print(sol_ext)
    print("x* =", sol_ext.x)
    print("f(x*) =", float(funcao_objetivo(sol_ext.x)))
    print("g(x*) =", restricoes(sol_ext.x))

    metodo_int = MetodoPenalidadeInterior(metodo_irrestrito)
    sol_int = metodo_int.resolva(ponto_inicial)

    print("\n[Resultado – Penalidade Interior]")
    print(sol_int)
    print("x* =", sol_int.x)
    print("f(x*) =", float(funcao_objetivo(sol_int.x)))
    print("g(x*) =", restricoes(sol_int.x))

    metodo_alm = MetodoLagrangeanoAumentado(metodo_irrestrito)
    sol_alm = metodo_alm.resolva(ponto_inicial)

    print("\n[Resultado – Lagrangeano Aumentado]")
    print(sol_alm)
    print("x* =", sol_alm.x)
    print("f(x*) =", float(funcao_objetivo(sol_alm.x)))
    print("g(x*) =", restricoes(sol_alm.x))

    plotar_convergencia_q1(
        metodo_ext,
        metodo_int,
        metodo_alm,
        caminho_arquivo="../../resultados/q1/q1_convergencia_metodos.png"
    )
