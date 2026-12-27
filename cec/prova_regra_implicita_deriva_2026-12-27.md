# Três proposições (passo B da décima revisão, 2026-12-27)

Processo, notação e Lema 1 ("déficits não crescem") de `prova_taxa_log_2026-12-25.md`; Fatos 0 e 1 de `prova_limites_inferiores_2026-12-26.md`. p_1 = 1/n é a taxa do RLS_1, p_q(i) = 2q(n−i−1)/(n(n−1)) a do RLS_2, r_q(i) = max(p_1, p_q(i)). O salto médio é no máximo 2. "Nível" = i, x = i/n, τ = t/n².

## Fato 2 (perda = soma de decisões erradas)

Para q dado (ou um caminho dado de q), seja V_t(i) o valor do oráculo. Pela decomposição da diferença de desempenho, a perda de uma política π é

E Σ_t [r(X_t) − p_{a_t}(X_t)] · E[V_{t+1}(X_t + J) − V_{t+1}(X_t)],

com J o salto. Pelo Lema 1, V_{t+1}(i + d) − V_{t+1}(i) ≤ d, então cada passo com o operador errado custa no máximo 2·(diferença das taxas). O Lema 1 vale também quando q muda na execução, com o mesmo caminho de q nas duas cópias: em cada passo a cadeia é estocasticamente monótona e a deriva é não crescente em i.

---

## Proposição 5 (a identificação implícita vale uma fração constante)

Sob (H1) (prior com massa em q0 < 1/2 < q1, suporte finito, sem depender de n) e (H2) (T = cn², c < 1/2): O − V(t) = Ω(n) e O − V(i) = Ω(n) níveis. Com a Proposição 2, V(t,i) − max{V(t), V(i)} = Θ(n).

*Prova.* **(a) Cronograma.** Um cronograma não observa nada, logo o número esperado de tentativas do RLS_2, E[N], é o mesmo sob todo q enquanto a execução não acaba. (Sob q0 não acaba, fora de probabilidade e^{−Ω(n)}. Sob q1 contam-se as decisões previstas até T.) Se E[N] ≥ εn², a perda sob q0 é ≥ 2(1 − 2q0)E[N]/n − o(1) = Ω(n), pela conta (a) da Proposição 3. Se E[N] < εn², sob q1 o progresso esperado é no máximo 2cn + 4q1εn, e o do oráculo é ≥ (2c + 3γ)n − o(n) (Fato 1). Para ε < γ/(4q1), a perda é ≥ 2γn − o(n).

**(b) Política do nível.** Seja u(i) a probabilidade do RLS_2 no nível i.

*Sob q0.* A taxa no nível i é ρ_0(i) = [1 − u(i)(1 − 2q0(n−i−1)/(n−1))]/n ≤ [1 − (1 − 2q0)u(i)]/n. Como 1/(1 − z) ≥ 1 + z, a espera média no nível i é ≥ n[1 + (1 − 2q0)u(i)].

Um nível é visitado com probabilidade 1/2, independente das esperas (saltos geométricos). Logo o tempo médio até passar do nível yn é ≥ (n/2) Σ_{i<yn} [1 + (1 − 2q0)u(i)] − O(n). As esperas são geométricas com taxa ≥ 2q0(1 − y)/n, de modo que o tempo e o nível se concentram, com desvios o(n²) e o(n).

Portanto, se o nível médio em T sob q0 é ≥ (2c − δ)n, então, com y = 2c − 2δ, (1/2)[y + (1 − 2q0) Σ_{i<yn} u(i)/n] ≤ c + o(1), isto é, Σ_{i<yn} u(i)/n ≤ 2δ/(1 − 2q0) + o(1). Os níveis entre yn e 2cn acrescentam no máximo 2δ. Assim, Σ_{i<2cn} u(i)/n ≤ C_1 δ + o(1).

*Sob q1.* A taxa é ≤ [1 + 2q1 u(i)]/n, e 1/(1 + z) ≥ 1 − z. O tempo até passar do nível 2cn é ≥ (n²/2)[2c − 2q1 C_1 δ] − o(n²) = [c − q1 C_1 δ]n² − o(n²). Restam no máximo q1 C_1 δ n² passos, que rendem no máximo 4q1·q1 C_1 δ n níveis. O nível em T é ≤ 2cn + 4q1² C_1 δ n + o(n).

Para δ pequeno, isso fica γn abaixo do oráculo. Logo, ou a perda sob q0 é ≥ δn − o(n), ou a perda sob q1 é ≥ γn − o(n). ∎

---

## Proposição 6 (uma regra simples com memória perde só O(log n))

Hipóteses da Proposição 2 (q fixo, prior de suporte finito independente de n, qualquer c > 0). *Regra de limiar:* no nível i, jogar o RLS_2 se a probabilidade a posteriori de {q' : p_{q'}(i) > p_1} for pelo menos 1/n, e o RLS_1 no caso contrário. A regra perde O(log n) níveis para o oráculo. Em particular O − B* = O(log n), sem passar pela Proposição 2.

*Prova.* Seja q o valor verdadeiro, π_q sua probabilidade a priori, K o tamanho do suporte, w_t a posteriori.

**(a) RLS_1 jogado quando o RLS_2 é melhor.** Isso exige w_t(q) < 1/n, pois q está no conjunto. Sob P_q, 1/w_t(q) = Σ_{q'} (π_{q'}/π_q) L_t(q'), com L_t(q') a razão de verossimilhança de q' contra q: uma supermartingale não negativa de valor inicial 1/π_q. Pela desigualdade de Ville, P_q(existe t com 1/w_t(q) > n) ≤ 1/(π_q n). Nesse evento a perda é no máximo n níveis; a contribuição é ≤ 1/π_q = O(1).

**(b) RLS_2 jogado quando é pior.** No nível i, algum q' > q com p_{q'}(i) > p_1 tem w_t(q') ≥ 1/(Kn). Como w_t(q')/w_t(q) ≥ w_t(q'), a razão L_t(q') é ≥ π_q/(π_{q'} K n) ≥ c_0/n.

Contam-se as tentativas do RLS_2 em níveis i com p_{q'}(i) > p_1. Nesses níveis (n−i−1)/(n−1) > 1/(2q'), e as médias p_q(i) e p_{q'}(i) diferem de um fator fixo e são ambas da ordem de 1/n. O coeficiente de Bhattacharyya de uma tentativa é, portanto, ≤ 1 − κ/n, com κ > 0 que só depende de q e q'. Nos demais níveis ele é ≤ 1. Assim, com M_t o número dessas tentativas até t, L_t(q')^{1/2} (1 − κ/n)^{−M_t} é uma supermartingale sob P_q.

No instante da m-ésima tentativa, E_q[L^{1/2}] ≤ (1 − κ/n)^{m−1}, e por Markov P_q(L ≥ c_0/n) ≤ (n/c_0)^{1/2} e^{−κ(m−1)/n}. Somando em m, o número esperado de tentativas erradas por causa de q' é ≤ (n/2κ) ln(n/c_0) + O(n) = O(n log n). Há no máximo K valores q'.

Cada tentativa errada custa no máximo 2p_1 = 2/n níveis (Fato 2). O total é O(log n). ∎

*Observação.* Não se usa c < 1/2 nem a forma da curva de níveis, só que q é fixo e que o RLS_2 informa enquanto pode ser o melhor.

---

## Proposição 7 (deriva: uma tabela de tempo e nível com K células perde Ω(n/K))

*Processo com deriva.* q_0 vem da prior. Em cada passo, com probabilidade λ/T, q é sorteado de novo da prior; λ > 0 fixo. O_d é o oráculo que conhece o q do momento. Vale (H1).

**(i)** Se o suporte da prior é conhecido, existe um aprendiz que perde O(√(n log n)) níveis para O_d.

**(ii)** Seja c < 1/2. Toda política (t, i) que é constante (possivelmente sorteando) em cada célula de uma partição de {tempo} × {nível} em K retângulos perde Ω(n/K) níveis para O_d, com constante que não depende de n, de K nem da política (para K = o(n^{1/2}/log n)).

Logo, para K fixo, a memória vale Θ(n) níveis contra essas tabelas.

*Prova de (i).* Blocos de ℓ = ⌈n^{3/2}(ln n)^{1/2}⌉ passos. Em cada bloco, as primeiras s = ⌈C n ln n⌉ decisões são RLS_2 e estimam a taxa de sucesso normalizada pelo nível; no resto do bloco joga-se o oráculo do valor de q mais próximo. Depois do nível em que o RLS_1 é o melhor para todo q, joga-se só RLS_1.

Abaixo desse nível, n − i ≥ const·n, e um teste com s tentativas separa os valores do suporte com erro ≤ n^{−2} (Bernstein, C grande). Há O(n²/ℓ) blocos, então os erros custam O(n · n^{1/2} · n^{−2}) = o(1). As sondas custam O(n²/ℓ)·s·O(1/n) = O(√(n log n)). Um bloco com troca de q custa no máximo ℓ·O(1/n) = O(√(n log n)), e o número esperado de trocas é λ. ∎

*Prova de (ii).* Fixe c' > 0 pequeno, tal que: 4q1c' < 1 − 1/(2q1), para que sob q1 o RLS_2 seja estritamente melhor em todo nível alcançável até c'; e 8q1c' + 2(c − 2c') < 1, para que o fim não seja alcançado se q = q0 a partir de 2c'. Seja γ_0 > 0 a menor vantagem, vezes n, do operador certo até c', sob q0 ou q1.

**(a) Histórias.** Seja H o conjunto dos caminhos de q em [0, c'] que só usam q0 e q1 e trocam no máximo uma vez. Em H, a história de uma troca tem o instante σ com densidade ≥ c_1 > 0 em cada ordem (q0→q1 e q1→q0). Seja W o número de decisões erradas até c' em H.

**(b) A perda é ≥ κ_0 E[W]/n.** Seja d a distância esperada entre o oráculo e π, acoplados pela Proposição 1 (o oráculo nunca fica atrás). Um passo muda d em pelo menos −4q1·d/n² + 2γ_0 1{errado}/n − e^{−Ω(n)}, porque r_q é Lipschitz com constante 2q1/n² (até termos menores) e o salto médio é 2 longe do fim. Logo d(c') ≥ e^{−4q1c'}·2γ_0 E[W]/n − o(1).

Com probabilidade constante, dada a história até c', q passa a q0 em [c', 2c'] e fica nele até c. Até a troca d perde no máximo um fator constante. Depois, o oráculo joga RLS_1, a taxa de π não é maior e o fim não é alcançado, então d não diminui. A perda total é ≥ κ_0 E[W]/n − o(1).

**(c) Com poucos erros, π segue o oráculo.** Como r_q é não crescente, a deriva de d (nas histórias de H, com o mesmo caminho de q e na ordem mantida pelo Lema 1) é no máximo O(1/n) numa decisão errada e não positiva nas certas. Logo, para cada t ≤ c'n², E[d(t); H] ≤ C_2 E[W]/n. O nível do oráculo, dividido por n, fica a o(1) da curva z(τ; história), fora de probabilidade o(1), uniformemente em σ. Se E[W] = δn², então P(H, |X_t/n − z| > ε) ≤ C_2 δ/ε + o(1) para cada t.

**(d) As duas histórias cobrem a mesma região.** Seja Z(τ) a curva de q1 desde 0; Z(τ) > 2τ. Na história q0→q1 com troca em σ, a posição em τ > σ vai continuamente de Z(τ) (σ = 0) a 2τ (σ = τ). Na história q1→q0, vai de 2τ a Z(τ). As duas são Lipschitz em σ. Logo, para todo intervalo J ⊂ [2τ, Z(τ)], P(z ∈ J, q_τ = q1) ≥ c_2|J| e P(z ∈ J, q_τ = q0) ≥ c_2|J|. A região D = {(τ, y): τ < c', 2τ < y < Z(τ)} tem área A > 0.

**(e) A célula não distingue.** Fixe τ. A reta {τ} × [0,1] cruza no máximo K células, em intervalos J_1, ..., J_K de [2τ, Z(τ)]; a política joga RLS_2 com probabilidade φ_j em J_j. Encolhendo J_j de ε em cada ponta,

P(X ∈ J_j, q = q0) ≥ c_2(|J_j| − 2ε) − P(H, z ∈ J_j, |X/n − z| > ε),

e o mesmo para q1. A probabilidade de erro em τ é ≥ Σ_j [φ_j P(X ∈ J_j, q0) + (1 − φ_j) P(X ∈ J_j, q1)]. Como φ_j + (1 − φ_j) = 1, ela é ≥ c_2(Z(τ) − 2τ) − 2c_2Kε − 2C_2δ/ε − o(1).

Integrando em τ: δ ≥ c_2 A − 2c_2 c' K ε − 2C_2 c' δ/ε − o(1). Com ε = A/(4c'K), δ(1 + 8C_2c'²K/A) ≥ c_2A/2 − o(1), isto é, δ = Ω(1/K). Por (b), a perda é Ω(n/K). ∎

(O termo o(1) de (c) precisa ser pequeno diante da constante c_2A/2, o que vale para K fixo; para K crescente é preciso ε = Ω(1/K) ≫ n^{−1/2} log n, a escala da flutuação do oráculo. Daí K = o(n^{1/2}/log n).)

## O que (ii) NÃO diz

A cota não vale para políticas (t, i) arbitrárias, e a conjectura "toda política (t, i) perde Ω(n) sob deriva", sugerida por três revisores, é provavelmente falsa no limite. Uma política que varia nível a nível pode usar os dígitos baixos do nível como memória: com poucas decisões "erradas" ela junta as execuções em faixas estreitas (largura da ordem de n^{1/2} ou menos, espaçadas de muito mais), sonda, e lê o deslocamento dentro da faixa. Uma conta heurística, com sondas e realinhamentos periódicos, dá perda o(n). Não é uma prova. Por isso o artigo deve enunciar (ii) para tabelas com número limitado de células e dizer que o caso geral está aberto.

Os valores V(t,i) calculados sob deriva usam 50 blocos de tempo e todos os níveis, então (ii) não se aplica a eles diretamente.

## Situação

Provas escritas e conferidas aqui, sem leitura externa. A Proposição 6 tem conferência numérica na Entrada 329.
