# -*- coding: utf-8 -*-
"""
IA - 2026 - Aula 13 - Perceptron simples (INTERATIVO)
=====================================================

Aplicativo em um único arquivo, com interface gráfica simples (Tkinter +
matplotlib), que demonstra um Perceptron de camada única.

O diferencial: os DADOS são EDITÁVEIS na própria interface. Ao alterar,
adicionar ou remover pontos, os gráficos (fronteira de decisão e erros por
época) são RECALCULADOS e REDESENHADOS ao vivo — não são imagens estáticas.

Dependências: apenas numpy, matplotlib e tkinter (tkinter já vem com o Python).
NÃO usa pandas, para rodar sem instalar nada extra.

Como executar:
    python perceptron.py
"""

import math
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ---------------------------------------------------------------------------
# Conjuntos de exemplo (servem apenas como ponto de partida; tudo é editável)
# ---------------------------------------------------------------------------
EXEMPLO_SEPARAVEL = [
    {"amostra": "A", "x1": 0.2, "x2": 0.3, "y": 0},
    {"amostra": "B", "x1": 0.4, "x2": 0.2, "y": 0},
    {"amostra": "C", "x1": 0.8, "x2": 0.7, "y": 1},
    {"amostra": "D", "x1": 0.9, "x2": 0.9, "y": 1},
]

EXEMPLO_XOR = [
    {"amostra": "A", "x1": 0.0, "x2": 0.0, "y": 0},
    {"amostra": "B", "x1": 0.0, "x2": 1.0, "y": 1},
    {"amostra": "C", "x1": 1.0, "x2": 0.0, "y": 1},
    {"amostra": "D", "x1": 1.0, "x2": 1.0, "y": 0},
]

NOVAS_AMOSTRAS = [
    {"amostra": "E", "x1": 0.30, "x2": 0.25},
    {"amostra": "F", "x1": 0.75, "x2": 0.65},
    {"amostra": "G", "x1": 0.95, "x2": 0.40},
]


# ---------------------------------------------------------------------------
# Modelo do Perceptron (numpy puro)
# ---------------------------------------------------------------------------
def funcao_degrau(z):
    """Retorna 1 se z >= 0; caso contrário, retorna 0."""
    return 1 if z >= 0 else 0


def prever(x, w, b):
    """Calcula z = w·x + b e a previsão (função degrau) para uma amostra x."""
    z = float(np.dot(w, x) + b)
    return z, funcao_degrau(z)


def treinar_perceptron(dados, eta=0.1, max_epocas=20):
    """Treina o Perceptron sobre `dados` até convergir ou atingir max_epocas.

    Regra de atualização quando o modelo erra:
        w_i <- w_i + eta * (y - y_prev) * x_i
        b   <- b   + eta * (y - y_prev)

    Retorna: w, b, historico(list), erros_por_epoca(list), convergiu(bool).
    """
    w = np.array([0.0, 0.0])
    b = 0.0
    historico = []
    erros_por_epoca = []
    convergiu = False

    for epoca in range(1, max_epocas + 1):
        erros = 0
        for row in dados:
            x = np.array([row["x1"], row["x2"]])
            y = int(row["y"])

            w_antes = w.copy()
            b_antes = b
            z, y_pred = prever(x, w, b)
            erro = y - y_pred
            if erro != 0:
                erros += 1

            w = w + eta * erro * x
            b = b + eta * erro

            historico.append({
                "epoca": epoca,
                "amostra": row["amostra"],
                "y": y,
                "z": round(z, 3),
                "y_prev": y_pred,
                "erro": erro,
                "w1 antes": round(float(w_antes[0]), 3),
                "w2 antes": round(float(w_antes[1]), 3),
                "b antes": round(float(b_antes), 3),
                "w1 depois": round(float(w[0]), 3),
                "w2 depois": round(float(w[1]), 3),
                "b depois": round(float(b), 3),
                "atualizou?": "sim" if erro != 0 else "nao",
            })

        erros_por_epoca.append({"epoca": epoca, "erros": erros})
        if erros == 0:
            convergiu = True
            break

    return w, b, historico, erros_por_epoca, convergiu


# ---------------------------------------------------------------------------
# Componente reutilizável: tabela editável (Treeview com edição por clique duplo)
# ---------------------------------------------------------------------------
class EditableGrid(ttk.Frame):
    """Tabela onde o usuário edita células (clique duplo), adiciona e remove
    linhas. Dispara `on_change()` sempre que os dados mudam."""

    def __init__(self, master, titulo, colunas, tipos, linhas, on_change=None):
        super().__init__(master)
        self.colunas = colunas          # lista de nomes de coluna
        self.tipos = tipos              # dict coluna -> 'str' | 'float' | 'class'
        self.on_change = on_change
        self._editor = None

        ttk.Label(self, text=titulo, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(self, text="(clique duplo numa célula para editar)",
                  foreground="#666").pack(anchor="w")

        quadro = ttk.Frame(self)
        quadro.pack(fill=tk.BOTH, expand=True)
        self.tree = ttk.Treeview(quadro, columns=colunas, show="headings", height=6)
        for c in colunas:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=72, anchor="center")
        vsb = ttk.Scrollbar(quadro, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        quadro.rowconfigure(0, weight=1)
        quadro.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self._begin_edit)

        botoes = ttk.Frame(self)
        botoes.pack(fill=tk.X, pady=(3, 8))
        ttk.Button(botoes, text="+ Adicionar", command=self._add_row).pack(side=tk.LEFT)
        ttk.Button(botoes, text="- Remover", command=self._remove_selected).pack(side=tk.LEFT, padx=3)

        self.set_rows(linhas)

    # ---- API pública ----
    def set_rows(self, linhas):
        self._fechar_editor()
        self.tree.delete(*self.tree.get_children())
        for r in linhas:
            self.tree.insert("", tk.END, values=[r[c] for c in self.colunas])

    def get_rows(self):
        out = []
        for iid in self.tree.get_children():
            vals = self.tree.item(iid, "values")
            out.append({c: self._converter(c, v) for c, v in zip(self.colunas, vals)})
        return out

    # ---- conversão / validação ----
    def _converter(self, col, valor):
        tipo = self.tipos.get(col, "str")
        if tipo == "float":
            return float(str(valor).replace(",", "."))
        if tipo == "class":
            return int(float(str(valor).replace(",", ".")))
        return str(valor)

    def _valido(self, col, valor):
        tipo = self.tipos.get(col, "str")
        if tipo == "float":
            # rejeita texto inválido e também inf/-inf/nan
            try:
                return math.isfinite(float(str(valor).replace(",", ".")))
            except ValueError:
                return False
        if tipo == "class":
            # aceita apenas 0 ou 1 (não trunca 0.9 -> 0; rejeita inf/nan sem estourar)
            try:
                return float(str(valor).replace(",", ".")) in (0.0, 1.0)
            except ValueError:
                return False
        return str(valor).strip() != ""

    # ---- edição in-place ----
    def _fechar_editor(self):
        if self._editor is not None:
            try:
                self._editor.destroy()
            except tk.TclError:
                pass
            self._editor = None

    def _begin_edit(self, event):
        self._fechar_editor()
        if self.tree.identify("region", event.x, event.y) != "cell":
            return
        iid = self.tree.identify_row(event.y)
        col_id = self.tree.identify_column(event.x)  # ex.: '#2'
        if not iid or not col_id:
            return
        idx = int(col_id[1:]) - 1
        nome_col = self.colunas[idx]
        bbox = self.tree.bbox(iid, col_id)
        if not bbox:
            return
        x, y, w, h = bbox

        editor = ttk.Entry(self.tree)
        editor.place(x=x, y=y, width=w, height=h)
        editor.insert(0, self.tree.set(iid, nome_col))
        editor.select_range(0, tk.END)
        editor.focus_set()
        self._editor = editor

        feito = {"ok": False}

        def commit(_=None):
            if feito["ok"]:
                return
            feito["ok"] = True
            novo = editor.get()
            self._fechar_editor()
            if self._valido(nome_col, novo):
                self.tree.set(iid, nome_col, novo)
                if self.on_change:
                    self.on_change()
            else:
                messagebox.showwarning(
                    "Valor inválido",
                    f"'{novo}' é inválido para a coluna '{nome_col}'.\n"
                    "Alteração descartada.")

        def cancel(_=None):
            if feito["ok"]:
                return
            feito["ok"] = True
            self._fechar_editor()

        editor.bind("<Return>", commit)
        editor.bind("<KP_Enter>", commit)
        editor.bind("<FocusOut>", commit)
        editor.bind("<Escape>", cancel)

    # ---- adicionar / remover ----
    def _proximo_nome(self):
        existentes = {self.tree.set(iid, "amostra") for iid in self.tree.get_children()}
        for code in range(ord("A"), ord("Z") + 1):
            if chr(code) not in existentes:
                return chr(code)
        return "?"

    def _add_row(self):
        valores = []
        for c in self.colunas:
            tipo = self.tipos.get(c, "str")
            if c == "amostra":
                valores.append(self._proximo_nome())
            elif tipo == "class":
                valores.append(0)
            elif tipo == "float":
                valores.append(0.5)
            else:
                valores.append("")
        self.tree.insert("", tk.END, values=valores)
        if self.on_change:
            self.on_change()

    def _remove_selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Remover", "Selecione uma linha para remover.")
            return
        for iid in sel:
            self.tree.delete(iid)
        if self.on_change:
            self.on_change()


# ---------------------------------------------------------------------------
# Aplicativo principal
# ---------------------------------------------------------------------------
class PerceptronApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Perceptron interativo - IA 2026 - Aula 13")
        self.root.geometry("1180x760")

        self.w_final = None
        self.b_final = None

        self._build_ui()
        self.atualizar_grafico()  # desenha o estado inicial

    # ---- interface --------------------------------------------------------
    def _build_ui(self):
        # Linha 1 de controles
        c1 = ttk.Frame(self.root, padding=(8, 8, 8, 2))
        c1.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(c1, text="Taxa de aprendizado (eta):").pack(side=tk.LEFT)
        self.entry_eta = ttk.Entry(c1, width=6)
        self.entry_eta.insert(0, "0.1")
        self.entry_eta.pack(side=tk.LEFT, padx=(2, 12))
        ttk.Label(c1, text="Máx. épocas:").pack(side=tk.LEFT)
        self.entry_epocas = ttk.Entry(c1, width=6)
        self.entry_epocas.insert(0, "20")
        self.entry_epocas.pack(side=tk.LEFT, padx=(2, 12))

        ttk.Button(c1, text="Treinar (passo a passo)", command=self.treinar).pack(side=tk.LEFT, padx=2)
        ttk.Button(c1, text="Fronteira de decisão", command=self.mostrar_fronteira).pack(side=tk.LEFT, padx=2)
        ttk.Button(c1, text="Erros por época", command=self.mostrar_erros).pack(side=tk.LEFT, padx=2)
        ttk.Button(c1, text="Testar novas amostras", command=self.testar_novas).pack(side=tk.LEFT, padx=2)

        # Linha 2 de controles
        c2 = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        c2.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(c2, text="Exemplos:").pack(side=tk.LEFT)
        ttk.Button(c2, text="Carregar separável",
                   command=lambda: self.carregar_exemplo(EXEMPLO_SEPARAVEL)).pack(side=tk.LEFT, padx=2)
        ttk.Button(c2, text="Carregar XOR (limitação)",
                   command=lambda: self.carregar_exemplo(EXEMPLO_XOR)).pack(side=tk.LEFT, padx=2)

        self.auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(c2, text="Re-treinar e redesenhar automaticamente ao editar os dados",
                        variable=self.auto_var).pack(side=tk.LEFT, padx=16)

        # Área principal: esquerda (dados editáveis) | direita (gráfico + resultados)
        principal = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        principal.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        esquerda = ttk.Frame(principal, width=330)
        principal.add(esquerda, weight=0)

        self.dados_grid = EditableGrid(
            esquerda, "Dados de treinamento",
            colunas=["amostra", "x1", "x2", "y"],
            tipos={"amostra": "str", "x1": "float", "x2": "float", "y": "class"},
            linhas=EXEMPLO_SEPARAVEL,
            on_change=self.dados_mudaram)
        self.dados_grid.pack(fill=tk.BOTH, expand=True)

        self.teste_grid = EditableGrid(
            esquerda, "Novas amostras (para testar)",
            colunas=["amostra", "x1", "x2"],
            tipos={"amostra": "str", "x1": "float", "x2": "float"},
            linhas=NOVAS_AMOSTRAS,
            on_change=self.teste_mudou)
        self.teste_grid.pack(fill=tk.BOTH, expand=True)

        direita = ttk.Notebook(principal)
        principal.add(direita, weight=1)

        aba_grafico = ttk.Frame(direita)
        direita.add(aba_grafico, text="Gráfico")
        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=aba_grafico)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        aba_tabela = ttk.Frame(direita)
        direita.add(aba_tabela, text="Resultados (tabela)")
        self.tree_out = ttk.Treeview(aba_tabela, show="headings", height=10)
        ov = ttk.Scrollbar(aba_tabela, orient="vertical", command=self.tree_out.yview)
        oh = ttk.Scrollbar(aba_tabela, orient="horizontal", command=self.tree_out.xview)
        self.tree_out.configure(yscrollcommand=ov.set, xscrollcommand=oh.set)
        self.tree_out.grid(row=0, column=0, sticky="nsew")
        ov.grid(row=0, column=1, sticky="ns")
        oh.grid(row=1, column=0, sticky="ew")
        aba_tabela.rowconfigure(0, weight=1)
        aba_tabela.columnconfigure(0, weight=1)
        self.notebook = direita

        self.status = tk.StringVar(value="Pronto. Edite os dados à esquerda e veja o gráfico mudar.")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN,
                  anchor="w", padding=4).pack(side=tk.BOTTOM, fill=tk.X)

    # ---- utilidades -------------------------------------------------------
    def _ler_parametros(self):
        try:
            eta = float(self.entry_eta.get().replace(",", "."))
            if not math.isfinite(eta) or eta <= 0:
                raise ValueError
        except (ValueError, OverflowError):
            messagebox.showerror("Valor inválido",
                                 "Taxa de aprendizado deve ser número positivo e finito.")
            return None
        try:
            ep = float(self.entry_epocas.get().replace(",", "."))
            if not math.isfinite(ep):
                raise ValueError
            max_epocas = int(ep)
            if max_epocas <= 0:
                raise ValueError
        except (ValueError, OverflowError):
            messagebox.showerror("Valor inválido", "Máximo de épocas deve ser inteiro positivo.")
            return None
        return eta, max_epocas

    def _preencher_tabela(self, colunas, linhas):
        self.tree_out.delete(*self.tree_out.get_children())
        self.tree_out["columns"] = colunas
        for c in colunas:
            self.tree_out.heading(c, text=c)
            self.tree_out.column(c, width=max(60, len(str(c)) * 11), anchor="center")
        for linha in linhas:
            self.tree_out.insert("", tk.END, values=[linha[c] for c in colunas])

    def _limites(self, pontos):
        xs = [p["x1"] for p in pontos]
        ys = [p["x2"] for p in pontos]
        if not xs:
            return (0, 1, 0, 1)
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        padx = max(0.1, (xmax - xmin) * 0.15)
        pady = max(0.1, (ymax - ymin) * 0.15)
        return (xmin - padx, xmax + padx, ymin - pady, ymax + pady)

    def _scatter(self, dados, titulo, limites=None):
        self.ax.clear()
        for classe in sorted({r["y"] for r in dados}):
            xs = [r["x1"] for r in dados if r["y"] == classe]
            ys = [r["x2"] for r in dados if r["y"] == classe]
            self.ax.scatter(xs, ys, s=120, label=f"Classe {classe}")
        for row in dados:
            self.ax.text(row["x1"], row["x2"], "  " + str(row["amostra"]), fontsize=11)
        x0, x1, y0, y1 = limites if limites else self._limites(dados)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        self.ax.set_xlabel("x1")
        self.ax.set_ylabel("x2")
        self.ax.set_title(titulo)
        self.ax.grid(True)

    def _desenhar_fronteira(self, w, b):
        """Desenha a reta z = 0. Retorna True se havia fronteira a desenhar.

        Auto-enquadramento: se a reta cairia fora da área visível, o gráfico se
        ajusta sozinho para que ela sempre apareça (em vez de parecer que sumiu).
        """
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        if abs(w[1]) > 1e-9:
            xv = np.linspace(x0, x1, 200)
            yv = -(w[0] * xv + b) / w[1]
            self.ax.plot(xv, yv, "k--", label="Fronteira z = 0")
            # a reta cruza a janela visível? (sinais de z diferentes entre os cantos)
            cantos_z = [w[0] * cx + w[1] * cy + b for cx in (x0, x1) for cy in (y0, y1)]
            if min(cantos_z) <= 0 <= max(cantos_z):
                self.ax.set_ylim(y0, y1)  # já aparece: mantém o enquadramento justo
            else:
                # fora da tela: expande o eixo y (com limite) para mostrar a reta
                span = (y1 - y0) or 1.0
                ymin = max(min(y0, float(yv.min())), y0 - 4 * span)
                ymax = min(max(y1, float(yv.max())), y1 + 4 * span)
                self.ax.set_ylim(ymin, ymax)
            return True
        if abs(w[0]) > 1e-9:
            xb = -b / w[0]
            self.ax.axvline(xb, color="k", linestyle="--", label="Fronteira z = 0")
            if not (x0 <= xb <= x1):  # reta vertical fora da tela: amplia o eixo x
                self.ax.set_xlim(min(x0, xb) - 0.05, max(x1, xb) + 0.05)
            return True
        # pesos nulos: não existe reta de decisão (ex.: todas as amostras na mesma classe)
        self.ax.text(0.5, 0.5,
                     "Sem fronteira definida\n(pesos nulos — use as DUAS classes)",
                     transform=self.ax.transAxes, ha="center", va="center",
                     fontsize=10, color="#aa0000",
                     bbox=dict(boxstyle="round", fc="#ffecec", ec="#aa0000"))
        return False

    # ---- callbacks de edição ---------------------------------------------
    def dados_mudaram(self):
        """Chamado sempre que a tabela de treinamento muda."""
        self.w_final = None
        self.atualizar_grafico()

    def teste_mudou(self):
        """Chamado quando as novas amostras mudam; re-testa se já houve treino."""
        if self.w_final is not None:
            self.testar_novas()

    def atualizar_grafico(self):
        """Redesenha o gráfico conforme os dados atuais (com ou sem fronteira)."""
        dados = self.dados_grid.get_rows()
        if not dados:
            self.ax.clear()
            self.ax.set_title("Sem dados — adicione pontos à esquerda")
            self.canvas.draw()
            self.status.set("Nenhum ponto de treinamento. Adicione amostras.")
            return

        if self.auto_var.get():
            params = self._ler_parametros()
            if params is None:
                return
            eta, max_epocas = params
            w, b, _, erros_epoca, convergiu = treinar_perceptron(dados, eta, max_epocas)
            self.w_final, self.b_final = w, b
            self._scatter(dados, "Fronteira de decisão (atualiza com os dados)")
            tem_fronteira = self._desenhar_fronteira(w, b)
            self.ax.legend()
            ep = erros_epoca[-1]["epoca"]
            msg = (f"w = [{w[0]:.3f}, {w[1]:.3f}], b = {b:.3f} | épocas: {ep} | "
                   + ("convergiu (0 erros)" if convergiu else "NÃO convergiu (não separável?)"))
            if not tem_fronteira:
                msg += " | sem fronteira: use as duas classes"
            self.status.set(msg)
        else:
            self._scatter(dados, "Dados de treinamento")
            self.ax.legend()
            self.status.set("Modo manual: clique em 'Treinar' para calcular a fronteira.")
        self.canvas.draw()
        self.notebook.select(0)

    # ---- ações dos botões -------------------------------------------------
    def carregar_exemplo(self, exemplo):
        self.dados_grid.set_rows([dict(r) for r in exemplo])
        self.w_final = None
        self.atualizar_grafico()

    def _garantir_treino(self, dados):
        if self.w_final is None:
            params = self._ler_parametros()
            if params is None:
                return False
            eta, max_epocas = params
            self.w_final, self.b_final, *_ = treinar_perceptron(dados, eta, max_epocas)
        return True

    def treinar(self):
        dados = self.dados_grid.get_rows()
        if not dados:
            messagebox.showinfo("Treinar", "Adicione pelo menos uma amostra de treinamento.")
            return
        params = self._ler_parametros()
        if params is None:
            return
        eta, max_epocas = params
        w, b, historico, erros_epoca, convergiu = treinar_perceptron(dados, eta, max_epocas)
        self.w_final, self.b_final = w, b

        colunas = ["epoca", "amostra", "y", "z", "y_prev", "erro",
                   "w1 antes", "w2 antes", "b antes",
                   "w1 depois", "w2 depois", "b depois", "atualizou?"]
        self._preencher_tabela(colunas, historico)

        self._scatter(dados, "Fronteira de decisão aprendida")
        tem_fronteira = self._desenhar_fronteira(w, b)
        self.ax.legend()
        self.canvas.draw()

        ep = erros_epoca[-1]["epoca"]
        msg = (f"Treino: w = [{w[0]:.3f}, {w[1]:.3f}], b = {b:.3f} | épocas: {ep} | "
               + ("convergiu (0 erros)" if convergiu else "NÃO convergiu dentro do máximo"))
        if not tem_fronteira:
            msg += " | sem fronteira: use as duas classes"
        self.status.set(msg)
        self.notebook.select(1)  # mostra a tabela passo a passo

    def mostrar_fronteira(self):
        dados = self.dados_grid.get_rows()
        if not dados or not self._garantir_treino(dados):
            return
        self._scatter(dados, "Fronteira de decisão")
        self._desenhar_fronteira(self.w_final, self.b_final)
        self.ax.legend()
        self.canvas.draw()
        self.notebook.select(0)
        self.status.set(f"Fronteira: w·x + b = 0  (w = [{self.w_final[0]:.3f}, "
                        f"{self.w_final[1]:.3f}], b = {self.b_final:.3f})")

    def mostrar_erros(self):
        dados = self.dados_grid.get_rows()
        if not dados:
            messagebox.showinfo("Erros por época", "Adicione amostras de treinamento.")
            return
        params = self._ler_parametros()
        if params is None:
            return
        eta, max_epocas = params
        w, b, _, erros_epoca, convergiu = treinar_perceptron(dados, eta, max_epocas)
        self.w_final, self.b_final = w, b

        self._preencher_tabela(["epoca", "erros"], erros_epoca)

        self.ax.clear()
        epocas = [e["epoca"] for e in erros_epoca]
        erros = [e["erros"] for e in erros_epoca]
        self.ax.plot(epocas, erros, marker="o")
        self.ax.set_xlabel("Época")
        self.ax.set_ylabel("Número de erros")
        self.ax.set_title("Erros por época")
        self.ax.set_xticks(epocas)
        self.ax.grid(True)
        self.canvas.draw()
        self.notebook.select(0)
        self.status.set("Separável → erros caem a zero. XOR → erros não convergem.")

    def testar_novas(self):
        dados = self.dados_grid.get_rows()
        if not dados or not self._garantir_treino(dados):
            return
        novas = self.teste_grid.get_rows()
        w, b = self.w_final, self.b_final

        linhas = []
        for row in novas:
            x = np.array([row["x1"], row["x2"]])
            z, y_pred = prever(x, w, b)
            linhas.append({"amostra": row["amostra"], "x1": row["x1"], "x2": row["x2"],
                           "z": round(z, 3), "classe prevista": y_pred})
        self._preencher_tabela(["amostra", "x1", "x2", "z", "classe prevista"], linhas)

        limites = self._limites(dados + novas)
        self._scatter(dados, "Classificação de novas amostras (marcador X)", limites)
        self._desenhar_fronteira(w, b)
        for row, info in zip(novas, linhas):
            self.ax.scatter(row["x1"], row["x2"], marker="X", s=170,
                            edgecolors="black", linewidths=1.2, zorder=5)
            self.ax.text(row["x1"], row["x2"],
                         f'  {row["amostra"]}→{info["classe prevista"]}', fontsize=11)
        self.ax.legend()
        self.canvas.draw()
        self.notebook.select(0)
        self.status.set("Novas amostras classificadas com os pesos aprendidos.")


def main():
    root = tk.Tk()
    PerceptronApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
