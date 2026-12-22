# Pre-registro da Entrada 308 (Ciclo 71, camada C3 do plano da quinta revisao cega), 2026-12-22

Pedido do Carlos: "Pode seguir com o C2 e depois o C3".

## Pergunta
A Entrada 307 mostrou que o KG planejado num modelo multiplicativo ajustado fica ABAIXO da politica offline ajustada quando a variavel oculta muda a forma do retorno. Duas perguntas:
1. Num segundo laboratorio em que a variavel oculta muda a forma (verdades shape, both, add), o KG com a forma CERTA ainda captura a camada do historico?
2. Um modelo ajustado SEM supor a forma (mistura de 3 classes latentes com um fator por classe, por operador e por faixa de 20 niveis, por EM nas mesmas 500 execucoes de afinacao) recupera o valor?

## Desenho
- Verdades mult, shape, both e add; celulas X25 e X40; q em {0,3; 1; 3}.
- B* e (t, i) sob a verdade lidos das Entradas 305 (mult) e 307 (demais).
- Aprendizes em 20.000 execucoes de teste pareadas:
  - kg_true e my_true com as tabelas verdadeiras;
  - kg_em e my_em com o modelo EM;
  - em_ti, a politica (t, i) planejada no modelo EM e avaliada exatamente sob a verdade.
- Codigo: pmsp/lo_lab2.py (KG generico com os dois operadores informativos, indice mu_a + (T - t - 1) nu_a), experiment/run_cycle71_lab2_entrada308.py. Testes: tests/test_lo_lab2_entrada308.py, 3 testes que passam:
  - o KG por tabelas reproduz o KG multiplicativo em 100% das execucoes;
  - o EM recupera a mistura multiplicativa;
  - limites.
- K = 3 e 5 faixas foram fixados antes de rodar, sem escolha em dados de teste.
- Escala: 8 trabalhos, 2 workers, prioridade abaixo do normal.

## Revelacao (piloto feito antes deste registro)
Para conferir o codigo, rodei UM piloto em shape X25: as 500 execucoes de afinacao da bateria (sementes 300.000.000+) e 4.000 execucoes de aprendiz nas sementes de TESTE 5.000.000-5.003.999. Pelo protocolo deviam ter sido sementes de piloto (7.000.000+); o erro e' meu. Vi:
- kg_true 64,75, my_true 64,21, kg_em 64,17, my_em 64,09;
- pesos do EM 0,33/0,34/0,34; o fator do RLS_2 da classe de q = 3 por faixa foi 0,44/0,63/0,87/1,65/0,95 (verdade 3^(2i/n-1): 0,41/0,68/1/1,55/2,4).
As previsoes P308-1 (para shape X25), P308-3 (para shape X25) e P308-5 (que shape provavelmente fica abaixo de 0,5) foram escritas conhecendo esse piloto. As 4.000 execucoes do piloto sao um subconjunto das 20.000 da bateria. Nenhum outro numero dos aprendizes desta entrada foi visto.

## Previsoes
Ver results/entrada308_predictions.csv (P308-1 a P308-5).

## Conferencia
kg_true sob mult deve reproduzir o kg_true da Entrada 305 (mesmo simulador em efeito, mesmas sementes); diferenca < 0,01. E' conferencia, nao previsao.
