# Plano de destino: CEC 2027 primeiro, depois a edição especial do *Journal of Heuristics* (2026-12-03)

**Decisão do Carlos (03/12/2026):** "eu quero a SI, mas primeiro o CEC". Este documento junta o calendário, o risco de exclusividade, o rascunho de e-mail aos editores convidados e o que falta decidir.

## 1. Correção das datas do CEC (fonte oficial)

Em 01/12 eu disse "submissão em 15/03/2027 e notificação ≈ 01/05" a partir de um PDF mal extraído. **O site oficial ([ieeecec.org/2027](https://ieeecec.org/2027)) diz outra coisa:**

| Marco | Data |
|---|---|
| Artigo completo (até 8 páginas, incluindo figuras, tabelas e referências) | **28/02/2027, sem prorrogação** |
| Artigo curto | 15/03/2027 |
| **Notificação de aceitação** | **07/04/2027** |
| Versão final e inscrição antecipada | 01/05/2027 |
| Congresso | 25-28/07/2027, Edimburgo |

O v10 é um artigo completo de 8 páginas: o prazo é **28/02/2027**. Regras que importam ([instruções](https://ieeecec.org/2027/initial-paper-submission-instructions)): duplo-anônimo (autor "Anonymous Authors"), originalidade ("não pode estar em avaliação em outro lugar"), verificação de plágio, e não se podem acrescentar autores na versão final. Preprints (arXiv, TechRxiv) são permitidos pelo IEEE com a frase de aviso, mas **não vale a pena postar antes da decisão** (anonimato).

## 2. Calendário integrado

| Data | CEC 2027 | Edição especial (*J. of Heuristics*) |
|---|---|---|
| até 28/02/2027 | **submeter o v10** | preparar o manuscrito longo (não submeter ainda) |
| março | revisão da submissão fica com o comitê | terminar o manuscrito longo com a revisão cega e as melhorias |
| **07/04/2027** | **notificação** | a partir daqui o artigo do CEC não está mais "sob avaliação" |
| **07-18/04/2027** | (se aceito: versão final até 01/05) | **janela de 11 dias para submeter a versão estendida** (prazo 18/04/2027) |
| 25-28/07/2027 | apresentação | — |

**Por que dá certo:** o CEC exige que o artigo não esteja em avaliação em outro lugar, e a edição especial exige trabalho "não sob avaliação em outro lugar". Submetendo ao CEC até 28/02 e à edição especial só depois de 07/04, os dois pedidos ficam satisfeitos. O que o Springer permite: obra original "unless the new work concerns an expansion of previous work", com transparência sobre o reaproveitamento ([política de ética dos autores](https://www.springer.com/de/editorial-policies/ethical-responsibilities-of-authors)); o periódico aceitou versões "properly extended and revised" de artigos de conferência em edições especiais anteriores (Metaheuristics International Conference). Não achei um percentual mínimo de conteúdo novo exigido pelo periódico (a regra de bolso de 30% é de políticas de universidade): **perguntar aos editores**.

**Riscos:** (a) a janela de 11 dias exige o manuscrito longo pronto antes de 07/04 (só se incorporam os comentários do CEC); (b) se o CEC rejeitar, a edição especial continua possível; (c) se aceitar, a versão curta será publicada no IEEE Xplore depois do congresso, então a versão longa precisa citá-la e diferenciar-se (conteúdo novo, de preferência acima de 30%); (d) o CEC tem um caminho conferência-para-periódico só com o *IEEE Transactions on Evolutionary Computation* (convite depois do congresso, para poucos artigos): chegaria depois do prazo da edição especial, então só importa se você preferir esperar.

## 3. Rascunho de e-mail aos editores convidados (para o Carlos enviar; eu não envio nada)

Destinatários da chamada: Paola Festa, Daniele Ferone e Tommaso Pastore (Universidade de Nápoles Federico II; endereços na [chamada](https://link.springer.com/collections/bfcddefagi)).

> **Subject:** Special Issue "Metaheuristics for Shaping and Optimizing a Sustainable Future": extended version of a conference paper
>
> Dear Prof. Festa, Prof. Ferone and Prof. Pastore,
>
> We plan to submit to your special issue a substantially extended journal version of a paper that we are submitting to the IEEE Congress on Evolutionary Computation (CEC 2027, full-paper deadline 28 February 2027, notification 7 April 2027). The work is a budget-fair audit of online learning inside metaheuristics (hyper-heuristics and adaptive operator or parameter control): it measures, before a learner is built, how much an informed policy could gain beyond the best offline-tuned competitor with the same actions, and which learners realise it. It uses an exactly solvable laboratory and differential evolution, scheduling and ALNS hosts, and it also quantifies the compute spent on learning components that do not pay.
>
> Because the conference decision (7 April) comes eleven days before the special-issue deadline (18 April), we would submit to the special issue only after the conference decision, so that the paper is no longer under review elsewhere, we would cite and disclose the conference version in the cover letter, and the journal version would contain substantial new material (full scheduling and ALNS evidence, additional experiments and formal analysis).
>
> Could you confirm that (i) an extended version of a paper that will have been reviewed at CEC 2027 is acceptable for the special issue, (ii) a submission between 7 and 18 April is acceptable, and (iii) whether there is a minimum proportion of new material you expect? We would also be glad to know whether the topic fits the scope of the issue.
>
> Thank you very much,
> [name, affiliation]

(O parágrafo sobre "compute spent" é opcional: dá à chamada um vínculo honesto com recursos e sustentabilidade, mas só inclua se for ser dito também no artigo.)

## 4. O que a versão longa (edição especial) leva a mais

1. **Evidência prática completa** que o CEC comprimiu em um parágrafo: escalonamento P||Cmax e R||Cmax (sintético, famílias publicadas, 3.950 instâncias retidas), flowshop, GA, o ALNS de terceiros (CVRP), o preço da afinação, o irace; os revisores anteriores chamaram essa parte de "a mais forte da evidência".
2. **Formal:** prova completa da proposição (acoplamento) e as definições de potencial, eficiência e regra de paridade com enunciados; as melhorias que a revisão cega propuser.
3. **Fase 3 estendida:** análise de sensibilidade ao comprimento da sonda, outros tipos de sonda, o leave-one-function-out com desenho completo, e as funções onde o aprendiz perde.
4. **Controle de parâmetros** com o detalhe da escada e do SHADE.
5. **Eixo "recursos":** o custo de afinar (11 vezes o teste) e o desperdício de componentes de aprendizado que não pagam, para o vínculo com a chamada.

## 5. Formato e pendências formais

- **Template Springer Nature** (LaTeX), citações autor-ano, resumo de 150 a 250 palavras, 4 a 6 palavras-chave, "Statements and Declarations" (conflitos de interesse, financiamento, disponibilidade de dados), contribuições dos autores pelo sistema de submissão. **Baixar o template precisa do seu OK explícito** (nome, origem e tamanho são informados antes).
- **Uso de IA:** a política do IEEE/CEC ([diretrizes](https://ieeecec.org/2027/guidelines-for-ai-and-llm-use-by-authors-and-reviewers)) exige divulgar, na seção de agradecimentos, o conteúdo gerado por IA (texto, figuras, código), identificando o sistema e as seções e o nível de uso; edição de texto e gramática dispensa a divulgação (recomendada). O Springer não aceita um LLM como autor e pede que o uso seja documentado em Métodos (revisão de texto dispensada). **A redação e a decisão são suas.**
- Suas pendências de sempre: coautor (orientador), Zenodo/OSF, financiamento, link anônimo do repositório.
