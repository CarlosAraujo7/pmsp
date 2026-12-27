# Duas provas de limite inferior (passo C da nona revisão, 2026-12-26)

Processo, notação e Lema 1 de `prova_taxa_log_2026-12-25.md`. q é fixo na execução; a prior tem suporte finito, que não depende de n. Hipóteses comuns:

- (H1) a prior dá probabilidade positiva a algum q0 < 1/2 e a algum q1 > 1/2;
- (H2) T = cn² com 0 < c < 1/2, de modo que o RLS_1 sozinho não chega ao fim: seu nível em T é 2cn + o(n) < n.

## Fato 0 (acoplamento)

Seja π uma política qualquer, com memória e sorteios próprios. Sob q conhecido há um acoplamento em que o nível da política gulosa (o oráculo de q) é, em todo instante, maior ou igual ao de π. É a Proposição 1: as duas visitam a mesma sequência de níveis, e a gulosa espera menos em cada um. Logo, para qualquer evento F da execução de π, a perda de π sob q é pelo menos E[(X^gulosa_T − X^π_T) 1_F].

## Fato 1 (o oráculo de q1 passa do RLS_1 por Ω(n))

Sob q1, a curva fluida do oráculo segue x' = 2 max(1, 2 q1 (1 − x)). Começa em 0 com inclinação 4 q1 > 2, logo x(c) ≥ min(1, 2c + 3γ) para algum γ > 0 que só depende de c e q1; com 2c < 1, x(c) − 2c ≥ 3γ para γ pequeno. O nível do oráculo fica acima de (x(c) − γ)n, fora de um evento de probabilidade e^{−Ω(n)}.

Se π faz no máximo M = o(n²) tentativas do RLS_2, seu nível em T é no máximo o progresso de T passos de RLS_1 mais o de M tentativas de RLS_2. O primeiro é ≤ (2c + γ/2)n e o segundo O(M/n) + γn/2, fora de um evento de probabilidade e^{−Ω(n)} (soma de geométricas). A diferença é ≥ γn.

## Proposição 3 (o logaritmo é necessário)

Sob (H1) e (H2), O − B* = Ω(log n) níveis. Com a Proposição 2, O − B* e O − V(t,i) são Θ(log n).

*Prova.* Seja π qualquer e N o número de tentativas do RLS_2.

(a) *Custo sob q0.* O oráculo joga RLS_1, com taxa 1/n. Uma tentativa do RLS_2 melhora com probabilidade ≤ 2 q0/n, isto é, ao menos (1 − 2 q0)/n a menos. O salto médio truncado é 2 − 2^{−(n−i)+1}, igual a 2 a menos de e^{−Ω(n)} enquanto o nível está a Ω(n) do fim; por (H2) e porque toda taxa sob q0 é ≤ 1/n, isso vale até T fora de um evento de probabilidade e^{−Ω(n)}. Portanto a perda sob q0 é ≥ 2(1 − 2 q0) E_0[N]/n − o(1).

(b) Seja a > 0 uma constante a escolher. Se E_0[N] > a n ln n, a perda sob q0 é Ω(log n), e como a prior de q0 é positiva, acabou.

(c) *Mudança de medida.* Se E_0[N] ≤ a n ln n, o evento F = {N ≤ 2 a n ln n} tem P_0(F) ≥ 1/2 (Markov). A razão de verossimilhança entre q1 e q0 só recebe fatores das tentativas do RLS_2. Um sucesso multiplica por q1/q0 > 1. Uma falha no nível i multiplica por (1 − p_1)/(1 − p_0) ≥ 1 − (p_1 − p_0)/(1 − p_0) ≥ exp(−(2 + o(1)) (q1 − q0)/n). Logo, em F e em TODA trajetória, dP_1/dP_0 ≥ exp(−(4 + o(1)) a (q1 − q0) ln n), e

P_1(F) ≥ (1/2) n^{−(4 + o(1)) a (q1 − q0)}.

(d) Em F, π fez o(n²) tentativas do RLS_2. Pelos Fatos 0 e 1, a perda sob q1 é ≥ γ n (P_1(F) − e^{−Ω(n)}). Com a = 1/(16 (q1 − q0)), P_1(F) ≥ (1/2) n^{−1/4 − o(1)} e a perda é ≥ n^{3/4 − o(1)}, muito acima de log n. ∎

## Proposição 4 (valorizar uma observação por vez não basta)

Sob (H1) e (H2), o KG e o Bayes-míope com o processo e a prior verdadeiros perdem Ω(n) níveis para o oráculo. Pela Proposição 2, perdem Ω(n) também para a melhor política (t, i).

*Prova.* Seja q_min o menor valor da prior, q_min < 1/2.

(a) *A desistência é definitiva.* Com posteriori w, seja m = Σ w q e s = Σ w q² / Σ w q (a média de q depois de um sucesso). No nível i, a média do RLS_2 é 2m(n−i−1)/(n(n−1)). Se 2s < 1, então 2m ≤ 2s < 1: o RLS_2 é pior que o RLS_1 agora, depois de um sucesso e depois de uma falha. O ganho de informação de uma observação é exatamente zero, e o KG (como o míope) joga RLS_1, seja qual for o horizonte. O RLS_1 não muda w, e o fator (n−i−1)/(n−1) só cai. A decisão não volta.

(b) *Bastam Kn falhas.* Seja E_K o evento em que as primeiras ⌈Kn⌉ tentativas do RLS_2 (ou todas, se forem menos) falham. Em E_K só o RLS_1 avança, logo o nível é ≤ (2c + ε)n < n fora de um evento de probabilidade e^{−Ω(n)}. Cada falha multiplica as chances de q contra q_min por exp(−2(q − q_min)(1 − 2c − ε)/n) ou menos. Depois de Kn falhas elas caem por um fator exp(−2K(q − q_min)(1 − 2c − ε)), e para K constante grande s fica tão perto de q_min que 2s < 1. Logo, em E_K o KG faz no máximo ⌈Kn⌉ tentativas, todas falhas.

(c) Sob q1, cada tentativa do RLS_2 melhora com probabilidade ≤ 2 q1/n seja qual for o passado, então P_1(E_K) ≥ (1 − 2 q1/n)^{⌈Kn⌉} → e^{−2 q1 K} > 0. Pelos Fatos 0 e 1, a perda sob q1 é ≥ γ n (e^{−2 q1 K} − o(1)) = Ω(n). ∎

## Conferência numérica (Entrada 325)

`analysis/lo_patience_entrada325.py`, a partir do nível 0 e da prior uniforme em {0.3, 1, 3}: o KG desiste depois de 1.50n a 1.54n falhas seguidas para n = 100 a 6400, o míope depois de 0.78n a 0.79n, o KG em bloco depois de 0.44 a 0.50 n ln n. Sob q = 1, a probabilidade dessas falhas é 0.046 a 0.048 para o KG em todos os n, e cai como 1/n para o bloco.

## O que não está provado

- A camada B* − V(t,i) cresce? A Proposição 3 limita O − B*, não a camada.
- Que o KG em bloco perde só O(log n). Os números da Entrada 324 são compatíveis com isso.
- Que, com q mudando na execução, a camada é Ω(n). Para uma política (t, i) arbitrária falta mostrar que os níveis sob históricos diferentes de q se sobrepõem.
- O caso c ≥ 1/2, em que o RLS_1 sozinho chega ao fim.
- Provas escritas e conferidas aqui, sem leitura externa.
