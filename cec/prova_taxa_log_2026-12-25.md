# Prova: a vantagem do oráculo sobre a melhor política de tempo e nível é O(log n) níveis

Escrita em 2026-12-25, para o v15 (camada C da oitava revisão). Substitui a proposição do v14, O(n^{-1/2+ε}).

## Enunciado

RLS_1/RLS_2 em LeadingOnes com aceitação estrita, T = cn² com c > 0 fixo, q num conjunto finito de valores positivos, sorteado uma vez por execução. Seja O o valor do oráculo que conhece q, S o da melhor política determinística π(t, i) e B o da política de Bayes, em níveis. Então O − S = O(log n) e, como S ≤ B ≤ O, B − S = O(log n). Em pontos de n, O(log n / n).

## Notação

- P_1(i) = 1/n e P_2^q(i) = 2q(n−i−1)/(n(n−1)) (n grande o bastante para ser ≤ 1).
- Depois de uma melhora em i, o nível vai a min(n, i+1+G), P(G ≥ g) = 2^{−g}, seja qual for o operador.
- r_q(i) = max(P_1(i), P_2^q(i)) para i < n, r_q(n) = 0. Pela proposição da otimalidade míope, seguir r_q é ótimo para q conhecido.
- Valores com 2q ≤ 1 têm todos r_q = 1/n: o oráculo é o mesmo, e confundi-los não custa nada. Confundi-los não é um erro no sentido abaixo. Mantém-se uma trajetória por valor de q (na sondagem elas são distintas, com taxa 2q/n). Os outros têm limiar i/n = 1 − 1/(2q) > 0 e taxas iniciais 2q/n distintas.

## Lema 1 (o déficit esperado não cresce)

Se X_0 ≤ Y_0 e as duas cadeias seguem o oráculo de q, existe acoplamento com X_t ≤ Y_t para todo t e E[Y_t − X_t] não crescente.

*Prova.* (i) O núcleo é estocasticamente monótono. Para k > i+1, P(X_1 ≥ k | i) = r(i) 2^{−(k−i−1)} e P(X_1 ≥ k | i+1) = r(i+1) 2^{−(k−i−2)} para k > i+2, e 1·r(i+1) para k = i+2. Basta r(i) ≤ 2 r(i+1), que vale para i+1 < n porque r cai no máximo 2q/(n(n−1)) por nível e r ≥ 1/n (basta n ≥ 2q+1). Para k ≤ i+1 a probabilidade a partir de i+1 é 1, e n é absorvente. Logo o acoplamento ordenado existe.
(ii) A deriva em i é r(i)·E[min(n−i, 1+G)], produto de dois fatores não crescentes em i, logo não crescente. Com X ≤ Y, a deriva de Y não supera a de X. ∎

## Lema 2 (a sondagem custa O(log n) níveis)

Jogar RLS_2 por s = ⌈C n ln n⌉ passos e depois o oráculo de q perde no máximo O(log n) níveis contra o oráculo.

*Prova.* Em s passos o oráculo avança em média no máximo 2 s max(1, 2q)/n (1 + O(1/n)) = O(log n) níveis. Na sondagem as duas cadeias podem ser acopladas em ordem, com o oráculo à frente (as taxas do oráculo são maiores ou iguais nível a nível, e vale a monotonia do Lema 1). O déficit em s é O(log n) e, pelo Lema 1, não cresce depois. ∎

## Política

Sonda até s. Em t ≥ s, seja q̂(t, i) o valor de q cuja curva fluida m_q(t) (da trajetória "sonda e depois o oráculo de q") está mais perto de i; joga o operador do oráculo de q̂. É uma função determinística de (t, i).

Chame de Z^q a trajetória "sonda e depois o oráculo de q" com o q verdadeiro, e de A o evento em que, em algum t em [s, T), a ação de q̂(t, Z_t) difere da ação do oráculo de q. Fora de A a política e Z^q coincidem, e em A a perda é no máximo n. Portanto

O − S ≤ O(log n) + n·P(A).

Basta P(A) = O(log n / n).

## Lema 3 (fase inicial, s ≤ t ≤ s0 n²)

Existem s0, κ > 0, que não dependem de n nem de C, com P(erro de leitura em t) ≤ 2e^{−κ t/n}.

*Prova.* Até s0 n² o nível fica abaixo de ε n, fora de um evento de probabilidade e^{−Ω(n)}. Nessa faixa as taxas de cada classe estão a um fator 1 − O(ε) das iniciais: na sondagem 2q/n, depois dela max(1, 2q)/n. Nas duas fases as classes estão na mesma ordem e separadas por um fator constante, de modo que as curvas distam pelo menos δ t/n. Isso vale para as classes cuja confusão é um erro. O compensador (a soma das médias condicionais) fica a O(ε) t/n da curva, pois cada taxa está a um fator 1 − O(ε) da inicial; toma-se ε pequeno diante de δ. A parte martingal tem incrementos de cauda geométrica e variância condicional O(1/n) por passo, logo variância total O(t/n). Freedman clássico exige incrementos limitados e não se aplica; uma desigualdade de Bernstein para martingales com incrementos de cauda geométrica dá P(|Z_t − m_q(t)| ≥ δ t/(3n)) ≤ 2e^{−κ t/n} + e^{−Ω(n)}. ∎

Somando em t ≥ s: Σ 2e^{−κ t/n} = O(n·n^{−κC}). Com C > 2/κ isso é o(1/n).

## Lema 4 (fase final, s0 n² ≤ t ≤ T)

A probabilidade de um erro de leitura que muda a ação é e^{−Ω(n)}.

*Prova.* Em unidades x = i/n e τ = t/n², a curva é x' = 2 max(1, 2q(1−x)), com lado direito lipschitziano, até x = 1. Um passo tem variância O(1/n), logo a parte martingal tem variância O(n) até T, e a mesma desigualdade de Bernstein mais Gronwall dão sup_t |Z_t − n x_q(t/n²)| ≤ εn com probabilidade 1 − e^{−Ω(n)}.
Acima do maior limiar, x* = 1 − 1/(2 q_max), todos os oráculos jogam RLS_1 e nenhum erro muda a ação. Só importa Z_t/n ≤ x*, o que obriga x_q ≤ x* + ε < 1. Nessa região as curvas de classes distintas são estritamente ordenadas: em s0 já estão separadas, uma curva atrasada segue taxas menores ou iguais nível a nível e nunca alcança a outra antes de x = 1. Por continuidade no compacto {τ ∈ [s0, c] : x_q(τ) ≤ x* + ε}, a distância mínima é γ > 0. Com ε < γ/3 não há erro. ∎

Juntando: P(A) = o(1/n) + e^{−Ω(n)}, e O − S = O(log n). ∎

## Correções de 2026-12-26 (nona revisão)

Trocada a desigualdade de Freedman pela de Bernstein para caudas geométricas; explicitado o compensador na fase inicial; uma trajetória por valor de q, contando como erro só a leitura que muda o operador. O enunciado não muda; c, os valores de q e a prior não dependem de n.

## O que a prova não diz

- Não há limite inferior: não está provado que o log é necessário. A Entrada 319 calcula o limite superior, não O − S.
- A constante κ não foi calculada; C > 2/κ explica por que a sondagem curta (C = 1) perde cada vez mais na Entrada 319.
- Vale para q fixo na execução e que multiplica só o RLS_2. Com deriva, ou com q atuando nos dois operadores em sentidos opostos, as curvas podem se cruzar.
- O argumento foi escrito e conferido aqui, sem leitura externa. Os Lemas 1 e 2 têm teste numérico exato (`tests/test_lo_rate_lemmas.py`).
