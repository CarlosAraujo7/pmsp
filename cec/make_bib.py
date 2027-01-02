"""Extrai de paper/refs.bib as entradas citadas no artigo do CEC e acrescenta as tres que so' ele cita (LinUCB, DQN, REINFORCE). Uso: python cec/make_bib.py"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "paper" / "refs.bib").read_text(encoding="utf-8")
entries = {}
for m in re.finditer(r"^@\w+\{([^,\s]+),.*?^\}\s*$", src, flags=re.S | re.M):
    entries[m.group(1)] = m.group(0)
tex = (HERE / "cec2027_paper.tex").read_text(encoding="utf-8")
if (HERE / "cec2027_v8.tex").exists():                                  # rascunho v8 (re-enquadramento): une as chaves citadas
    tex += "\n" + (HERE / "cec2027_v8.tex").read_text(encoding="utf-8")
if (HERE / "cec2027_v9.tex").exists():                                  # rascunho v9 (laboratorio com verdade exata)
    tex += "\n" + (HERE / "cec2027_v9.tex").read_text(encoding="utf-8")
if (HERE / "cec2027_v10.tex").exists():                                 # rascunho v10 (potencial e estrutura)
    tex += "\n" + (HERE / "cec2027_v10.tex").read_text(encoding="utf-8")
if (HERE / "cec2027_v11.tex").exists():                                 # rascunho v11 (valor da informacao)
    tex += "\n" + (HERE / "cec2027_v11.tex").read_text(encoding="utf-8")
if (HERE / "cec2027_v12.tex").exists():                                 # rascunho v12 (quarta revisao cega)
    tex += "\n" + (HERE / "cec2027_v12.tex").read_text(encoding="utf-8")
cited = set()
for m in re.finditer(r"\\cite\{([^}]*)\}", tex):
    cited |= {k.strip() for k in m.group(1).split(",")}
EXTRA = r"""
@inproceedings{LiEtAl2010,
  author    = {Lihong Li and Wei Chu and John Langford and Robert E. Schapire},
  title     = {A contextual-bandit approach to personalized news article recommendation},
  booktitle = {Proceedings of the 19th International Conference on World Wide Web},
  pages     = {661--670},
  year      = {2010},
  doi       = {10.1145/1772690.1772758}
}

@article{MnihEtAl2015,
  author  = {Volodymyr Mnih and Koray Kavukcuoglu and David Silver and others},
  title   = {Human-level control through deep reinforcement learning},
  journal = {Nature},
  volume  = {518},
  number  = {7540},
  pages   = {529--533},
  year    = {2015},
  doi     = {10.1038/nature14236}
}

@article{Williams1992,
  author  = {Ronald J. Williams},
  title   = {Simple statistical gradient-following algorithms for connectionist reinforcement learning},
  journal = {Machine Learning},
  volume  = {8},
  number  = {3--4},
  pages   = {229--256},
  year    = {1992},
  doi     = {10.1007/BF00992696}
}
"""
EXTRA += r"""
@inproceedings{CoviniEtal2025,
  author    = {Gianluca Covini and Denis Antipov and Carola Doerr},
  title     = {Enhancing parameter control policies with state information},
  booktitle = {Proceedings of the 18th ACM/SIGEVO Conference on Foundations of Genetic Algorithms (FOGA 2025)},
  year      = {2025},
  note      = {arXiv:2507.08368}
}

@inproceedings{HongEtal2020,
  author    = {Joey Hong and Branislav Kveton and Manzil Zaheer and Yinlam Chow and Amr Ahmed and Craig Boutilier},
  title     = {Latent bandits revisited},
  booktitle = {Advances in Neural Information Processing Systems 33 (NeurIPS 2020)},
  pages     = {13423--13433},
  year      = {2020}
}

@inproceedings{VermettenEtal2023,
  author    = {Diederick Vermetten and Hao Wang and Kevin Sim and Emma Hart},
  title     = {To switch or not to switch: predicting the benefit of switching between algorithms based on trajectory features},
  booktitle = {Applications of Evolutionary Computation (EvoApplications 2023)},
  pages     = {335--350},
  year      = {2023},
  doi       = {10.1007/978-3-031-30229-9_22}
}
"""
EXTRA += r"""
@article{DrakeEtal2020,
  author  = {John H. Drake and Ahmed Kheiri and Ender {\"O}zcan and Edmund K. Burke},
  title   = {Recent advances in selection hyper-heuristics},
  journal = {European Journal of Operational Research},
  volume  = {285},
  number  = {2},
  pages   = {405--428},
  year    = {2020},
  doi     = {10.1016/j.ejor.2019.07.073}
}

@article{Talbi2021,
  author  = {El-Ghazali Talbi},
  title   = {Machine learning into metaheuristics: A survey and taxonomy},
  journal = {ACM Computing Surveys},
  volume  = {54},
  number  = {6},
  pages   = {129:1--129:32},
  year    = {2021},
  doi     = {10.1145/3459664}
}

@article{LaTorreEtal2021,
  author  = {Antonio LaTorre and Daniel Molina and Eneko Osaba and Javier Poyatos and Javier {Del Ser} and Francisco Herrera},
  title   = {A prescription of methodological guidelines for comparing bio-inspired optimization algorithms},
  journal = {Swarm and Evolutionary Computation},
  volume  = {67},
  pages   = {100973},
  year    = {2021},
  doi     = {10.1016/j.swevo.2021.100973}
}

@article{EibenSmit2011,
  author  = {Agoston E. Eiben and Selmar K. Smit},
  title   = {Parameter tuning for configuring and analyzing evolutionary algorithms},
  journal = {Swarm and Evolutionary Computation},
  volume  = {1},
  number  = {1},
  pages   = {19--31},
  year    = {2011}
}

@article{Lakens2017,
  author  = {Dani{\"e}l Lakens},
  title   = {Equivalence tests: A practical primer for t tests, correlations, and meta-analyses},
  journal = {Social Psychological and Personality Science},
  volume  = {8},
  number  = {4},
  pages   = {355--362},
  year    = {2017},
  doi     = {10.1177/1948550617697177}
}

@article{Goldberg1990,
  author  = {David E. Goldberg},
  title   = {Probability matching, the magnitude of reinforcement, and classifier system bidding},
  journal = {Machine Learning},
  volume  = {5},
  number  = {4},
  pages   = {407--425},
  year    = {1990},
  doi     = {10.1007/BF00116878}
}

@misc{SonneratEtal2021,
  author        = {Nicolas Sonnerat and Pengming Wang and Ira Ktena and Sergey Bartunov and Vinod Nair},
  title         = {Learning a large neighborhood search algorithm for mixed integer programs},
  year          = {2021},
  eprint        = {2107.10201},
  archivePrefix = {arXiv}
}

@misc{BartzBeielsteinEtal2020,
  author        = {Thomas Bartz-Beielstein and Carola Doerr and Daan van den Berg and others},
  title         = {Benchmarking in optimization: Best practice and open issues},
  year          = {2020},
  eprint        = {2007.03488},
  archivePrefix = {arXiv}
}
"""
EXTRA += r"""
@article{Russo2018,
  author  = {Daniel J. Russo and Benjamin {Van Roy} and Abbas Kazerouni and Ian Osband and Zheng Wen},
  title   = {A tutorial on {T}hompson sampling},
  journal = {Foundations and Trends in Machine Learning},
  volume  = {11},
  number  = {1},
  pages   = {1--96},
  year    = {2018},
  doi     = {10.1561/2200000070}
}

@inproceedings{DaCostaEtal2008,
  author    = {Lu{\'\i}s {Da Costa} and {\'A}lvaro Fialho and Marc Schoenauer and Mich{\`e}le Sebag},
  title     = {Adaptive operator selection with dynamic multi-armed bandits},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO)},
  pages     = {913--920},
  publisher = {ACM},
  year      = {2008}
}
"""
EXTRA += r"""
@incollection{Rice1976,
  author    = {John R. Rice},
  title     = {The algorithm selection problem},
  booktitle = {Advances in Computers},
  volume    = {15},
  pages     = {65--118},
  publisher = {Elsevier},
  year      = {1976},
  doi       = {10.1016/S0065-2458(08)60520-3}
}

@article{KerschkeEtal2019,
  author  = {Pascal Kerschke and Holger H. Hoos and Frank Neumann and Heike Trautmann},
  title   = {Automated algorithm selection: Survey and perspectives},
  journal = {Evolutionary Computation},
  volume  = {27},
  number  = {1},
  pages   = {3--45},
  year    = {2019},
  doi     = {10.1162/evco_a_00242}
}

@article{BischlEtal2016,
  author  = {Bernd Bischl and Pascal Kerschke and Lars Kotthoff and Marius Lindauer and Yuri Malitsky and Alexandre Frech{\'e}tte and Holger Hoos and Frank Hutter and Kevin Leyton-Brown and Kevin Tierney and Joaquin Vanschoren},
  title   = {{ASlib}: A benchmark library for algorithm selection},
  journal = {Artificial Intelligence},
  volume  = {237},
  pages   = {41--58},
  year    = {2016},
  doi     = {10.1016/j.artint.2016.04.003}
}

@article{LiFialhoEtal2014,
  author  = {Ke Li and {\'A}lvaro Fialho and Sam Kwong and Qingfu Zhang},
  title   = {Adaptive operator selection with bandits for a multiobjective evolutionary algorithm based on decomposition},
  journal = {IEEE Transactions on Evolutionary Computation},
  volume  = {18},
  number  = {1},
  pages   = {114--130},
  year    = {2014},
  doi     = {10.1109/TEVC.2013.2239648}
}

@inproceedings{BiedenkappEtal2020,
  author    = {Andr{\'e} Biedenkapp and H. Furkan Bozkurt and Theresa Eimer and Frank Hutter and Marius Lindauer},
  title     = {Dynamic algorithm configuration: foundation of a new meta-algorithmic framework},
  booktitle = {Proceedings of the 24th European Conference on Artificial Intelligence (ECAI 2020)},
  publisher = {IOS Press},
  year      = {2020},
  doi       = {10.3233/FAIA200122}
}
"""
EXTRA += r"""
@inproceedings{AlanaziLehre2014,
  author    = {Fawaz Alanazi and Per Kristian Lehre},
  title     = {Runtime analysis of selection hyper-heuristics with classical learning mechanisms},
  booktitle = {2014 IEEE Congress on Evolutionary Computation (CEC)},
  pages     = {2515--2523},
  year      = {2014}
}

@inproceedings{OchoaEtal2012,
  author    = {Gabriela Ochoa and Matthew Hyde and Tim Curtois and Jose A. V{\'a}zquez-Rodr{\'i}guez and James Walker and Michel Gendreau and Graham Kendall and Barry McCollum and Andrew J. Parkes and Sanja Petrovic and Edmund K. Burke},
  title     = {{HyFlex}: a benchmark framework for cross-domain heuristic search},
  booktitle = {Evolutionary Computation in Combinatorial Optimization (EvoCOP 2012)},
  series    = {Lecture Notes in Computer Science},
  volume    = {7245},
  pages     = {136--147},
  year      = {2012},
  publisher = {Springer}
}

@article{WoudaLan2023,
  author    = {Niels A. Wouda and Leon Lan},
  title     = {{ALNS}: a {Python} implementation of the adaptive large neighbourhood search metaheuristic},
  journal   = {Journal of Open Source Software},
  volume    = {8},
  number    = {81},
  pages     = {5028},
  year      = {2023},
  doi       = {10.21105/joss.05028}
}

@article{UchoaEtal2017,
  author    = {Eduardo Uchoa and Diego Pecin and Artur Pessoa and Marcus Poggi and Thibaut Vidal and Anand Subramanian},
  title     = {New benchmark instances for the capacitated vehicle routing problem},
  journal   = {European Journal of Operational Research},
  volume    = {257},
  number    = {3},
  pages     = {845--858},
  year      = {2017}
}

@inproceedings{SharmaEtal2019,
  author    = {Mudita Sharma and Alexandros Komninos and Manuel L{\'o}pez-Ib{\'a}{\~n}ez and Dimitar Kazakov},
  title     = {Deep reinforcement learning based parameter control in differential evolution},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2019)},
  pages     = {709--717},
  year      = {2019},
  doi       = {10.1145/3321707.3321813}
}
"""
EXTRA += r"""
@article{TurkesEtal2021,
  author    = {Renata Turke{\v{s}} and Kenneth S{\"o}rensen and Lars Magnus Hvattum},
  title     = {Meta-analysis of metaheuristics: quantifying the effect of adaptiveness in adaptive large neighborhood search},
  journal   = {European Journal of Operational Research},
  volume    = {292},
  number    = {2},
  pages     = {423--442},
  year      = {2021},
  doi       = {10.1016/j.ejor.2020.10.045}
}

@article{StornPrice1997,
  author    = {Rainer Storn and Kenneth Price},
  title     = {Differential evolution -- a simple and efficient heuristic for global optimization over continuous spaces},
  journal   = {Journal of Global Optimization},
  volume    = {11},
  number    = {4},
  pages     = {341--359},
  year      = {1997},
  doi       = {10.1023/A:1008202821328}
}

@article{QinEtal2009,
  author    = {A. K. Qin and V. L. Huang and P. N. Suganthan},
  title     = {Differential evolution algorithm with strategy adaptation for global numerical optimization},
  journal   = {IEEE Transactions on Evolutionary Computation},
  volume    = {13},
  number    = {2},
  pages     = {398--417},
  year      = {2009},
  doi       = {10.1109/TEVC.2008.927706}
}

@techreport{HansenEtal2009,
  author      = {Nikolaus Hansen and Steffen Finck and Raymond Ros and Anne Auger},
  title       = {Real-parameter black-box optimization benchmarking 2009: noiseless functions definitions},
  institution = {INRIA},
  number      = {RR-6829},
  year        = {2009}
}
"""
EXTRA += r"""
@article{OzcanEtal2008,
  author    = {Ender {\"O}zcan and Burak Bilgin and Emin Erkan Korkmaz},
  title     = {A comprehensive analysis of hyper-heuristics},
  journal   = {Intelligent Data Analysis},
  volume    = {12},
  number    = {1},
  pages     = {3--23},
  year      = {2008},
  doi       = {10.3233/IDA-2008-12102}
}

@article{LissovoiEtal2020,
  author    = {Andrei Lissovoi and Pietro S. Oliveto and John Alasdair Warwicker},
  title     = {Simple hyper-heuristics control the neighbourhood size of randomised local search optimally for {LeadingOnes}},
  journal   = {Evolutionary Computation},
  volume    = {28},
  number    = {3},
  pages     = {437--461},
  year      = {2020},
  doi       = {10.1162/evco_a_00258}
}

@inproceedings{DoerrEtal2018,
  author    = {Benjamin Doerr and Andrei Lissovoi and Pietro S. Oliveto and John Alasdair Warwicker},
  title     = {On the runtime analysis of selection hyper-heuristics with adaptive learning periods},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2018)},
  pages     = {1015--1022},
  year      = {2018},
  doi       = {10.1145/3205455.3205611}
}

@article{FawcettHoos2016,
  author    = {Chris Fawcett and Holger H. Hoos},
  title     = {Analysing differences between algorithm configurations through ablation},
  journal   = {Journal of Heuristics},
  volume    = {22},
  number    = {4},
  pages     = {431--458},
  year      = {2016},
  doi       = {10.1007/s10732-014-9275-9}
}

@article{CampeloTakahashi2019,
  author    = {Felipe Campelo and Fernanda Takahashi},
  title     = {Sample size estimation for power and accuracy in the experimental comparison of algorithms},
  journal   = {Journal of Heuristics},
  volume    = {25},
  number    = {2},
  pages     = {305--338},
  year      = {2019},
  doi       = {10.1007/s10732-018-9396-7}
}
"""
EXTRA += r"""
@inproceedings{FrancescaEtal2011,
  author    = {Gianpiero Francesca and Paola Pellegrini and Thomas St{\"u}tzle and Mauro Birattari},
  title     = {Off-line and on-line tuning: a study on operator selection for a memetic algorithm applied to the {QAP}},
  booktitle = {Evolutionary Computation in Combinatorial Optimization (EvoCOP 2011)},
  pages     = {203--214},
  year      = {2011},
  doi       = {10.1007/978-3-642-20364-0_18}
}

@inproceedings{YuanEtal2014,
  author    = {Zhi Yuan and Stephanus Daniel Handoko and Duc Thien Nguyen and Hoong Chuin Lau},
  title     = {An empirical study of off-line configuration and on-line adaptation in operator selection},
  booktitle = {Learning and Intelligent Optimization (LION 8)},
  pages     = {62--76},
  year      = {2014},
  doi       = {10.1007/978-3-319-09584-4_7}
}

@article{TanabeFukunaga2020,
  author    = {Ryoji Tanabe and Alex Fukunaga},
  title     = {Reviewing and benchmarking parameter control methods in differential evolution},
  journal   = {IEEE Transactions on Cybernetics},
  volume    = {50},
  number    = {3},
  pages     = {1170--1184},
  year      = {2020},
  doi       = {10.1109/TCYB.2019.2892735}
}

@incollection{DoerrDoerr2020,
  author    = {Benjamin Doerr and Carola Doerr},
  title     = {Theory of parameter control for discrete black-box optimization: provable performance gains through dynamic parameter choices},
  booktitle = {Theory of Evolutionary Computation},
  publisher = {Springer},
  pages     = {271--321},
  year      = {2020},
  doi       = {10.1007/978-3-030-29414-4_6}
}

@article{AdriaensenEtal2022,
  author    = {Steven Adriaensen and Andr{\'e} Biedenkapp and Gresa Shala and Noor Awad and Theresa Eimer and Marius Lindauer and Frank Hutter},
  title     = {Automated dynamic algorithm configuration},
  journal   = {Journal of Artificial Intelligence Research},
  volume    = {75},
  pages     = {1633--1699},
  year      = {2022},
  doi       = {10.1613/jair.1.13922}
}

@inproceedings{VermettenEtal2020,
  author    = {Diederick Vermetten and Hao Wang and Thomas B{\"a}ck and Carola Doerr},
  title     = {Towards dynamic algorithm selection for numerical black-box optimization: investigating {BBOB} as a use case},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2020)},
  pages     = {654--662},
  year      = {2020},
  doi       = {10.1145/3377930.3390189}
}

@inproceedings{BiedenkappEtal2022,
  author    = {Andr{\'e} Biedenkapp and Nguyen Dang and Martin S. Krejca and Frank Hutter and Carola Doerr},
  title     = {Theory-inspired parameter control benchmarks for dynamic algorithm configuration},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2022)},
  year      = {2022},
  doi       = {10.1145/3512290.3528846}
}

@misc{AntipovDoerr2026,
  author       = {Denis Antipov and Carola Doerr},
  title        = {When switching algorithms helps: a theoretical study of online algorithm selection},
  year         = {2026},
  howpublished = {arXiv:2604.07473}
}

@inproceedings{BottcherDoerrNeumann2010,
  author    = {S{\"u}ntje B{\"o}ttcher and Benjamin Doerr and Frank Neumann},
  title     = {Optimal fixed and adaptive mutation rates for the {LeadingOnes} problem},
  booktitle = {Parallel Problem Solving from Nature (PPSN XI)},
  series    = {LNCS},
  volume    = {6238},
  pages     = {1--10},
  publisher = {Springer},
  year      = {2010},
  doi       = {10.1007/978-3-642-15844-5_1}
}

@article{DoerrDoerrYang2020,
  author  = {Benjamin Doerr and Carola Doerr and Jing Yang},
  title   = {Optimal parameter choices via precise black-box analysis},
  journal = {Theoretical Computer Science},
  volume  = {801},
  pages   = {1--34},
  year    = {2020},
  doi     = {10.1016/j.tcs.2019.06.014}
}

@article{Rothschild1974,
  author  = {Michael Rothschild},
  title   = {A two-armed bandit theory of market pricing},
  journal = {Journal of Economic Theory},
  volume  = {9},
  number  = {2},
  pages   = {185--202},
  year    = {1974}
}

@article{EasleyKiefer1988,
  author  = {David Easley and Nicholas M. Kiefer},
  title   = {Controlling a stochastic process with unknown parameters},
  journal = {Econometrica},
  volume  = {56},
  number  = {5},
  pages   = {1045--1064},
  year    = {1988}
}

@article{HarrisonKeskinZeevi2012,
  author  = {J. Michael Harrison and N. Bora Keskin and Assaf Zeevi},
  title   = {Bayesian dynamic pricing policies: learning and earning under a binary prior distribution},
  journal = {Management Science},
  volume  = {58},
  number  = {3},
  pages   = {570--586},
  year    = {2012},
  doi     = {10.1287/mnsc.1110.1426}
}

@inproceedings{KostovskaEtal2022,
  author    = {Ana Kostovska and Anja Jankovic and Diederick Vermetten and Jacob de Nobel and Hao Wang and Tome Eftimov and Carola Doerr},
  title     = {Per-run algorithm selection with warm-starting using trajectory-based features},
  booktitle = {Parallel Problem Solving from Nature (PPSN XVII)},
  series    = {LNCS},
  volume    = {13398},
  pages     = {46--60},
  year      = {2022},
  doi       = {10.1007/978-3-031-14714-2_4}
}

@inproceedings{VermettenEtal2019,
  author    = {Diederick Vermetten and Sander van Rijn and Thomas B{\"a}ck and Carola Doerr},
  title     = {Online selection of {CMA-ES} variants},
  booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference (GECCO 2019)},
  pages     = {951--959},
  year      = {2019},
  doi       = {10.1145/3321707.3321803}
}

@misc{MencaroniEtal2026,
  author       = {Andrea Mencaroni and Robbert Reijnen and Yingqian Zhang and Dieter Claeys},
  title        = {When does learning pay off? {A} study on {DRL}-based dynamic algorithm configuration for carbon-aware scheduling},
  year         = {2026},
  howpublished = {arXiv:2604.01886}
}

@inproceedings{GarivierMoulines2011,
  author    = {Aur{\'e}lien Garivier and Eric Moulines},
  title     = {On upper-confidence bound policies for switching bandit problems},
  booktitle = {Algorithmic Learning Theory (ALT 2011)},
  pages     = {174--188},
  year      = {2011},
  doi       = {10.1007/978-3-642-24412-4_16}
}

@inproceedings{LevineEtal2017,
  author    = {Nir Levine and Koby Crammer and Shie Mannor},
  title     = {Rotting bandits},
  booktitle = {Advances in Neural Information Processing Systems 30 (NeurIPS 2017)},
  year      = {2017}
}

@article{BrestEtal2006,
  author    = {Janez Brest and Sa{\v s}o Greiner and Borko Bo{\v s}kovi{\'c} and Marjan Mernik and Viljem {\v Z}umer},
  title     = {Self-adapting control parameters in differential evolution: a comparative study on numerical benchmark problems},
  journal   = {IEEE Transactions on Evolutionary Computation},
  volume    = {10},
  number    = {6},
  pages     = {646--657},
  year      = {2006},
  doi       = {10.1109/TEVC.2006.872133}
}

@article{ZhangSanderson2009,
  author    = {Jingqiao Zhang and Arthur C. Sanderson},
  title     = {{JADE}: adaptive differential evolution with optional external archive},
  journal   = {IEEE Transactions on Evolutionary Computation},
  volume    = {13},
  number    = {5},
  pages     = {945--958},
  year      = {2009},
  doi       = {10.1109/TEVC.2009.2014613}
}

@inproceedings{TanabeFukunaga2013,
  author    = {Ryoji Tanabe and Alex Fukunaga},
  title     = {Success-history based parameter adaptation for differential evolution},
  booktitle = {2013 IEEE Congress on Evolutionary Computation (CEC)},
  pages     = {71--78},
  year      = {2013},
  doi       = {10.1109/CEC.2013.6557555}
}

@article{Hooker1995,
  author    = {John N. Hooker},
  title     = {Testing heuristics: we have it all wrong},
  journal   = {Journal of Heuristics},
  volume    = {1},
  number    = {1},
  pages     = {33--42},
  year      = {1995},
  doi       = {10.1007/BF02430364}
}

@article{RyzhovPowellFrazier2012,
  author  = {Ilya O. Ryzhov and Warren B. Powell and Peter I. Frazier},
  title   = {The knowledge gradient algorithm for a general class of online learning problems},
  journal = {Operations Research},
  volume  = {60},
  number  = {1},
  pages   = {180--195},
  year    = {2012},
  doi     = {10.1287/opre.1110.0999}
}

@article{RussoVanRoy2018IDS,
  author  = {Daniel Russo and Benjamin {Van Roy}},
  title   = {Learning to optimize via information-directed sampling},
  journal = {Operations Research},
  volume  = {66},
  number  = {1},
  pages   = {230--252},
  year    = {2018},
  doi     = {10.1287/opre.2017.1663}
}

@article{Howard1966,
  author  = {Ronald A. Howard},
  title   = {Information value theory},
  journal = {IEEE Transactions on Systems Science and Cybernetics},
  volume  = {2},
  number  = {1},
  pages   = {22--26},
  year    = {1966}
}

@phdthesis{Duff2002,
  author = {Michael O'Gordon Duff},
  title  = {Optimal Learning: Computational Procedures for {Bayes}-Adaptive {Markov} Decision Processes},
  school = {University of Massachusetts Amherst},
  year   = {2002}
}

@inproceedings{DoshiVelezKonidaris2016,
  author    = {Finale Doshi-Velez and George Konidaris},
  title     = {Hidden parameter {Markov} decision processes: a semiparametric regression approach for discovering latent task parametrizations},
  booktitle = {Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence (IJCAI)},
  pages     = {1432--1439},
  year      = {2016}
}

@article{GhavamzadehEtal2015,
  author  = {Mohammad Ghavamzadeh and Shie Mannor and Joelle Pineau and Aviv Tamar},
  title   = {{Bayesian} reinforcement learning: a survey},
  journal = {Foundations and Trends in Machine Learning},
  volume  = {8},
  number  = {5--6},
  pages   = {359--483},
  year    = {2015},
  doi     = {10.1561/2200000049}
}
"""

extra_keys = {"RyzhovPowellFrazier2012", "RussoVanRoy2018IDS", "Howard1966", "Duff2002", "DoshiVelezKonidaris2016", "GhavamzadehEtal2015","BottcherDoerrNeumann2010", "DoerrDoerrYang2020", "Rothschild1974", "EasleyKiefer1988", "HarrisonKeskinZeevi2012", "BiedenkappEtal2022","AntipovDoerr2026", "KostovskaEtal2022", "VermettenEtal2019", "FrancescaEtal2011", "YuanEtal2014", "TanabeFukunaga2020", "DoerrDoerr2020", "AdriaensenEtal2022", "VermettenEtal2020", "MencaroniEtal2026", "GarivierMoulines2011", "LevineEtal2017", "BrestEtal2006", "ZhangSanderson2009", "TanabeFukunaga2013", "Hooker1995", "OzcanEtal2008", "LissovoiEtal2020", "DoerrEtal2018", "FawcettHoos2016", "CampeloTakahashi2019", "TurkesEtal2021", "StornPrice1997", "QinEtal2009", "HansenEtal2009", "AlanaziLehre2014", "OchoaEtal2012", "WoudaLan2023", "UchoaEtal2017", "SharmaEtal2019", "LiFialhoEtal2014", "BiedenkappEtal2020", "Rice1976", "KerschkeEtal2019", "BischlEtal2016", "LiEtAl2010", "MnihEtAl2015", "Williams1992", "DrakeEtal2020", "Talbi2021", "LaTorreEtal2021", "EibenSmit2011", "Lakens2017", "Goldberg1990", "SonneratEtal2021", "BartzBeielsteinEtal2020", "Russo2018", "DaCostaEtal2008"}
missing = sorted(k for k in cited if k not in entries and k not in extra_keys)
assert not missing, f"chaves citadas sem entrada: {missing}"
EXTRA += r"""
@inproceedings{SinghEtal1994,
  author    = {Satinder P. Singh and Tommi Jaakkola and Michael I. Jordan},
  title     = {Learning without state-estimation in partially observable {M}arkovian decision processes},
  booktitle = {Machine Learning Proceedings 1994},
  pages     = {284--292},
  year      = {1994},
  doi       = {10.1016/B978-1-55860-335-6.50042-8}
}

@inproceedings{Littman1994,
  author    = {Michael L. Littman},
  title     = {Memoryless policies: Theoretical limitations and practical results},
  booktitle = {From Animals to Animats 3},
  pages     = {238--246},
  publisher = {MIT Press},
  year      = {1994},
  doi       = {10.7551/mitpress/3117.003.0041}
}

@article{FrazierPowell2010,
  author  = {Peter I. Frazier and Warren B. Powell},
  title   = {Paradoxes in learning and the marginal value of information},
  journal = {Decision Analysis},
  volume  = {7},
  number  = {4},
  pages   = {378--403},
  year    = {2010},
  doi     = {10.1287/deca.1100.0190}
}

@inproceedings{GhoshEtal2021,
  author    = {Dibya Ghosh and Jad Rahme and Aviral Kumar and Amy Zhang and Ryan P. Adams and Sergey Levine},
  title     = {Why generalization in {RL} is difficult: Epistemic {POMDP}s and implicit partial observability},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {34},
  pages     = {25502--25515},
  year      = {2021}
}

@article{CohenParmentier2023,
  author  = {Victor Cohen and Axel Parmentier},
  title   = {Future memories are not needed for large classes of {POMDP}s},
  journal = {Operations Research Letters},
  volume  = {51},
  number  = {3},
  pages   = {270--277},
  year    = {2023},
  doi     = {10.1016/j.orl.2023.02.011}
}

@article{LaiRobbins1985,
  author  = {T. L. Lai and Herbert Robbins},
  title   = {Asymptotically efficient adaptive allocation rules},
  journal = {Advances in Applied Mathematics},
  volume  = {6},
  number  = {1},
  pages   = {4--22},
  year    = {1985},
  doi     = {10.1016/0196-8858(85)90002-8}
}

@article{RyzhovFrazierPowell2010,
  author  = {Ilya O. Ryzhov and Peter I. Frazier and Warren B. Powell},
  title   = {On the robustness of a one-period look-ahead policy in multi-armed bandit problems},
  journal = {Procedia Computer Science},
  volume  = {1},
  number  = {1},
  pages   = {1635--1644},
  year    = {2010},
  doi     = {10.1016/j.procs.2010.04.183}
}

@article{EdwardsEtal2017,
  author  = {James Edwards and Paul Fearnhead and Kevin Glazebrook},
  title   = {On the identification and mitigation of weaknesses in the knowledge gradient policy for multi-armed bandits},
  journal = {Probability in the Engineering and Informational Sciences},
  volume  = {31},
  number  = {2},
  pages   = {239--263},
  year    = {2017},
  doi     = {10.1017/S0269964816000279}
}

@article{JansenZarges2014,
  author  = {Thomas Jansen and Christine Zarges},
  title   = {Performance analysis of randomised search heuristics operating with a fixed budget},
  journal = {Theoretical Computer Science},
  volume  = {545},
  pages   = {39--58},
  year    = {2014},
  doi     = {10.1016/j.tcs.2013.06.007}
}
"""
EXTRA += r"""
@inproceedings{OlivetoEtal2026,
  author    = {Pietro S. Oliveto and Zhenyu Wang and Peizhou Wu and Mengqing Xu},
  title     = {On the runtime analysis of reinforcement learning hyper-heuristics},
  booktitle = {Parallel Problem Solving from Nature (PPSN 2026)},
  year      = {2026},
  note      = {arXiv:2607.22036}
}

@inproceedings{AlanaziLehre2016,
  author    = {Fawaz Alanazi and Per Kristian Lehre},
  title     = {Limits to learning in reinforcement learning hyper-heuristics},
  booktitle = {Evolutionary Computation in Combinatorial Optimization (EvoCOP 2016)},
  pages     = {170--185},
  year      = {2016},
  doi       = {10.1007/978-3-319-30698-8_12}
}

@article{DoerrOlivetoWarwicker2026,
  author  = {Benjamin Doerr and Pietro S. Oliveto and John Alasdair Warwicker},
  title   = {Selection hyper-heuristics can automatically adjust the learning period to optimally solve pseudo-{Boolean} problems},
  journal = {Artificial Intelligence},
  volume  = {357},
  pages   = {104560},
  year    = {2026},
  doi     = {10.1016/j.artint.2026.104560}
}

@inproceedings{FialhoGongCai2010,
  author    = {{\'A}lvaro Fialho and Wenyin Gong and Zhihua Cai},
  title     = {Probability matching-based adaptive strategy selection vs. uniform strategy selection within differential evolution},
  booktitle = {GECCO 2010 Companion},
  pages     = {1527--1534},
  year      = {2010},
  doi       = {10.1145/1830761.1830769}
}

@misc{SharmaEtal2020,
  author       = {Mudita Sharma and Manuel L{\'o}pez-Ib{\'a}{\~n}ez and Dimitar Kazakov},
  title        = {Unified framework for the adaptive operator selection of discrete parameters},
  year         = {2020},
  howpublished = {arXiv:2005.05613}
}

@misc{PanagantiKalathil2020,
  author       = {Kishan Panaganti and Dileep Kalathil},
  title        = {Bounded regret for finitely parameterized multi-armed bandits},
  year         = {2020},
  howpublished = {arXiv:2003.01328}
}

@inproceedings{KaufmannCappeGarivier2012,
  author    = {Emilie Kaufmann and Olivier Capp{\'e} and Aur{\'e}lien Garivier},
  title     = {On {Bayesian} upper confidence bounds for bandit problems},
  booktitle = {Proc. 15th Int. Conf. on Artificial Intelligence and Statistics (AISTATS)},
  pages     = {592--600},
  year      = {2012}
}

@article{Doerr2019,
  author  = {Benjamin Doerr},
  title   = {Analyzing randomized search heuristics via stochastic domination},
  journal = {Theoretical Computer Science},
  volume  = {773},
  pages   = {115--137},
  year    = {2019},
  doi     = {10.1016/j.tcs.2018.09.024}
}
"""
out = "\n\n".join(entries[k] for k in sorted(cited) if k in entries) + "\n" + EXTRA
out = out.replace("{P}||{C}max", "{P}$||${C}max")
out = re.sub(r",\s*note\s*=\s*\{Report date.*?1982 report\}", "", out, flags=re.S)
for key, pg in (("Thierens2005", "1539--1546"), ("BiedenkappEtal2022", "766--775"), ("CoviniEtal2025", "37--48")):      # paginas conferidas no Crossref (2027-01-01)
    out, k = re.subn(r"(@inproceedings\{" + key + r",\n)(?![^@]*?pages)", r"\g<1>  pages     = {" + pg + "},\n", out)
    assert k == 1, key
(HERE / "refs_cec.bib").write_text(out, encoding="utf-8")
print(len(cited), "chaves;", len([k for k in cited if k in entries]), "de refs.bib + novas")
