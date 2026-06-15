# Perceptron Simples (Interativo) — IA 2026 (Aula 13)

Aplicativo em **um único arquivo** (`perceptron.py`) com uma **interface gráfica simples**
(Tkinter + matplotlib) que demonstra, passo a passo, como um **Perceptron de camada única**
faz classificação binária.

**Diferencial:** os **dados são editáveis na própria interface**. Quando você altera, adiciona
ou remove pontos, os **gráficos são recalculados e redesenhados ao vivo** — eles **não são
imagens estáticas**, e sim desenhados na hora a partir dos números que você define.

## O modelo

O Perceptron calcula uma soma ponderada e aplica a função degrau:

```
z = w1*x1 + w2*x2 + b
ŷ = 1  se z >= 0
ŷ = 0  se z <  0
```

Quando erra, corrige os parâmetros (η = taxa de aprendizado):

```
w_i <- w_i + η * (y - ŷ) * x_i
b   <- b   + η * (y - ŷ)
```

A **fronteira de decisão** é a reta onde `z = 0`, ou seja `w1*x1 + w2*x2 + b = 0`.

## Requisitos

- **Python 3.8+**
- **numpy**
- **matplotlib**
- **tkinter** (já vem com o Python no Windows; no Linux: `sudo apt install python3-tk`)

> Não usa `pandas` de propósito, para rodar sem instalar nada além do essencial.

Se faltar alguma biblioteca:

```bash
pip install numpy matplotlib
```

## Como executar

```bash
python perceptron.py
```

Uma janela vai abrir. À **esquerda** ficam os dados (editáveis); à **direita**, as abas
**Gráfico** e **Resultados (tabela)**.

## Como usar (o ponto principal: dados que mudam o gráfico)

### Editar os dados
Na tabela **"Dados de treinamento"** (esquerda):

- **Clique duplo** em qualquer célula (`x1`, `x2`, `y`, `amostra`) para editar o valor.
- **+ Adicionar** cria uma nova amostra; **- Remover** apaga a selecionada.
- `y` aceita apenas **0** ou **1** (as duas classes); `x1`/`x2` são números (aceita vírgula ou ponto).

Com a opção **"Re-treinar e redesenhar automaticamente ao editar os dados"** marcada (padrão),
**cada alteração re-treina o Perceptron e redesenha a fronteira na hora**. Mova um ponto de uma
classe para o lado oposto e veja a reta de decisão se reposicionar.

### Botões de ação

| Botão | O que faz |
|-------|-----------|
| **Treinar (passo a passo)** | Treina com os dados atuais e mostra na aba *Resultados* o histórico de cada amostra/época: `z`, `ŷ`, `erro` e os pesos antes/depois. Desenha a fronteira aprendida. |
| **Fronteira de decisão** | Mostra a reta `w1*x1 + w2*x2 + b = 0` separando as classes. |
| **Erros por época** | Gráfico do número de erros a cada época (cai a zero quando os dados são separáveis). |
| **Testar novas amostras** | Classifica os pontos da tabela *"Novas amostras"* (também editável) com os pesos aprendidos; aparecem marcados com **X** no gráfico, com a classe prevista. |
| **Carregar separável** | Carrega um conjunto de exemplo linearmente separável. |
| **Carregar XOR (limitação)** | Carrega o problema **XOR** (não separável por uma única reta): os erros **não** chegam a zero — demonstra a limitação do Perceptron de camada única. |

> Se você clicar em "Fronteira" / "Testar" antes de treinar, o app treina automaticamente
> com os parâmetros atuais.

### Parâmetros (topo)
- **Taxa de aprendizado (eta):** passo da correção dos pesos.
- **Máx. épocas:** limite de passagens pelo conjunto (importante no XOR, que nunca converge).

## Experimentos sugeridos (exercícios da aula)

1. **Mova um ponto** de uma classe para perto da outra e veja a fronteira mudar ao vivo.
2. **Adicione um ponto** que torne os dados **não separáveis** e observe os erros não zerarem.
3. Altere a **taxa de aprendizado** e veja se o número de épocas até convergir muda.
4. Carregue o **XOR** e confirme, no gráfico de *Erros por época*, que ele não converge.
5. Edite as **novas amostras** e veja de que lado da fronteira cada uma cai.

## Estrutura

```
perceptron-aula13/
├── perceptron.py   # todo o código (modelo + interface interativa) em um único arquivo
└── README.md       # este arquivo
```
