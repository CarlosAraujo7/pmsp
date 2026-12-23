# Pré-registro da Entrada 313: potencial de políticas de três segmentos no DE em D = 20 (camada C3)

O Carlos aprovou ("Sim, pode seguir com os aprendizes e depois o C3").

**Pergunta.** Na Entrada 306b (D = 10, orçamento 10^4·D), o limite de retrospecto de dois segmentos não passou do nulo de ruído em nenhuma das 10 funções; 13 delas estavam no piso de erro. Num regime sem piso (D = 20, orçamento ~3000·D) e com três segmentos, há potencial além da estratégia fixa validada? O diagnóstico pré-execução o prevê?

**Desenho.**
- Código: `pmsp/de_bracket3.py` e `experiment/run_c3_de20_entrada313.py`.
- NP = 100, T = 600 gerações, cortes em 200 e 400. As 125 políticas rodam na mesma execução (estado e gerador bifurcados).
- 24 funções; instâncias 1–5 para afinação e 6–15 para teste; 2 sementes; 720 execuções.
- Sementes 313.000.000+.

**Análise pré-especificada.** Em `analysis/eval_entrada313.py`, também congelado. Calcula V, U3, U2, null3, net3, L3 com IC de 90% e Dhat (deixa uma instância de afinação de fora).

**Testes.** `tests/test_de_bracket3_entrada313.py`: a diagonal e os caminhos de dois e três segmentos reproduzem o hospedeiro. A análise foi testada com dados sintéticos sem efeito (net3 = 0 em todas as funções).

**Piloto, divulgado.** Rodei só as 5 estratégias fixas, na instância 1 de cada função, com sementes de piloto 7.600.000+:
- nenhuma função chegou ao piso;
- DE/rand/1 é a melhor fixa na maioria das funções.

Não rodei nenhuma política com troca.

**Previsões:** `results/entrada313_predictions.csv`.

**Hashes:** `results/entrada313_prereg_hashes.txt`.

**Execução:** 2 workers, prioridade BelowNormal, estimativa de 3 a 5 horas.
