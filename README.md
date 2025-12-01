# Trabalho Computacional II — Otimização Restrita  
### ELE077 — Otimização Não Linear  
**Universidade Federal de Minas Gerais — Escola de Engenharia**  
**Autor:** Victor Hugo Martins Duarte Lima (2022055726)

---

## 📘 Sobre o Projeto

Este repositório contém o código-fonte, relatório e figuras utilizados na resolução do **Trabalho Computacional II (TC2)** da disciplina **ELE077 — Otimização Não Linear**, ministrada pelo **Prof. André Costa Batista** na UFMG.

O objetivo do trabalho é aplicar três métodos clássicos de **otimização não linear com restrições**:

- **Penalidade Exterior**
- **Penalidade Interior**
- **Lagrangeano Aumentado (PHR)**

Esses métodos foram aplicados a dois problemas:

1. **Questão 1 — Treliça de Três Barras**  
   Minimização do peso estrutural sujeito a limites de tensão.

2. **Questão 2 — Despacho Econômico com Perdas**  
   Alocação ótima de potência entre unidades geradoras considerando perdas quadráticas.

Todos os experimentos foram implementados em **Python**, utilizando como base o módulo `otimo.py`, fornecido pelo professor.

---

## 📁 Estrutura do Repositório

```text
constrained-optimization/
│
├── relatorio/
│   ├── tc2_relatorio.pdf        # Relatório final em PDF
│   ├── tc2_relatorio.tex        # Arquivo LaTeX
│   └── figuras/                 # Imagens usadas no relatório
│       ├── q1_convergencia_metodos.png
│       └── q2_convergencia_metodos.png
│
├── resultados/
│   ├── q1/                      # Resultados numéricos adicionais da Q1
│   └── q2/                      # Resultados numéricos adicionais da Q2
│
├── src/
│   ├── otimo.py                 # Biblioteca fornecida pelo professor
│   ├── documentacao.md          # Documentação do otimo.py (fornecida pelo professor)
│   ├── exemplo.py               # Exemplo de uso (fornecido pelo professor)
│   └── problemas/
│       ├── q1_trelica.py        # Implementação da Questão 1
│       └── q2_despacho.py       # Implementação da Questão 2
│
├── entregas/                    # Arquivos finais prontos para submissão
│
└── README.md                    # Este arquivo
```
---

## 🧮 Métodos de Otimização Utilizados

### 🔹 Penalidade Exterior
Converte restrições em penalidades quadráticas da forma  
\[
\Phi(x) = f(x) + r \sum \max\{0, g_i(x)\}^2.
\]

### 🔹 Penalidade Interior (Barreira Logarítmica)
Adequado para regiões estritamente viáveis:  
\[
\Phi(x) = f(x) - r \sum \ln(-g_i(x)).
\]

### 🔹 Lagrangeano Aumentado (PHR)
Combina multiplicadores de Lagrange com penalidade quadrática, proporcionando maior estabilidade numérica:
\[
\Phi(x)=f(x)+\frac{r}{2}\sum\left(\max \left\{0, g_i+\frac{\lambda_i}{r}\right\}^2 - \left(\frac{\lambda_i}{r}\right)^2\right).
\]

Todos os métodos utilizam como solucionador irrestrito o algoritmo **Nelder–Mead simplex**, disponibilizado dentro do `otimo.py`.

---

## 📊 Problemas Resolvidos

### **Questão 1 — Treliça de Três Barras**
- Minimização do peso estrutural.
- Restrições de tensão máxima e mínima.
- Limites de variável: \(0.1 \le x_1, x_2 \le 5\).
- Os três métodos convergiram para soluções muito próximas, com erro < \(10^{-3}\).

### **Questão 2 — Despacho Econômico com Perdas**
- Minimização do custo total de geração.
- Igualdade de balanço de potência com perdas:
  \[
  PL = x^T B x.
  \]
- Restrições de capacidade para cada unidade.
- Penalidade Exterior e ALM convergiram para soluções praticamente idênticas.

---

## 📚 Arquivos Fornecidos pelo Professor

Os seguintes arquivos foram disponibilizados pelo professor André Costa Batista e estão incluídos conforme instruções da disciplina:

- **`otimo.py`** — Biblioteca de métodos irrestritos  
- **`documentacao.md`** — Documentação da biblioteca  
- **`exemplo.py`** — Exemplo de uso

Esses arquivos **não foram alterados**, exceto pela importação nos scripts desenvolvidos para as questões.

---

## ▶️ Como Executar

### 1. Pré-requisitos

- **Python +3.x** (recomendado Python 3.x recente)
- `pip` instalado e funcionando

### 2. Clonar o repositório

```bash
git clone https://github.com/vhdmdls4/constrained-optimization.git
cd constrained-optimization
```

### 3. Criar um ambiente virtual (opcional, mas recomendado)

```bash
python -m venv venv
source venv/bin/activate  # No Windows use `venv\Scripts\activate`
```

### 4. Instalar dependências
```bash
pip install matplotlib numpy
```

### 5. Executar os scripts
Para a **Questão 1** (Treliça de Três Barras):
```bash
python src/problemas/q1_trelica.py
```
Para a **Questão 2** (Despacho Econômico com Perdas):
```bash
python src/problemas/q2_despacho.py
```

---

As figuras geradas serão automaticamente salvas em:
- `resultados/q1/` para a Questão 1
- `resultados/q2/` para a Questão 2

## 📝 Licença

Este repositório é de uso acadêmico e segue as diretrizes da disciplina ELE077 — Otimização Não Linear (UFMG).
Códigos fornecidos pelo professor permanecem sob sua licença original.

## ✨ Contato

Autor: Victor Hugo Martins Duarte Lima
GitHub: https://github.com/vhdmdls4
Projeto: https://github.com/vhdmdls4/constrained-optimization