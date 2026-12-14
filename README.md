# awesome-piml-antennas

A curated list of papers, with code where available, on **Pphysics-informed machine learning (PIML) for antenna, array and metasurface design**. It accompanies the review paper *Physics-Informed Machine Learning for Beyond-5G Antenna and Array Design* (submitted to MDPI *Electronics*).

## Taxonomy: Five-stage framework where physics can enter the machine learning (ML) workflow
Following Brunton's five-stage framework of ML ([Brunton, 2021](https://doi.org/10.1007/s10409-021-01143-6)), each paper is tagged with every stage of the ML pipeline where it embeds physical knowledge:

| Stage | Physics embedding |
|---|---|
| 'Problem' | Choosing "what" to learn, e.g., decompositions, reduced or physics-compliant models, learning corrections |
| 'Data' | Coarse/fine and multi-fidelity data, physics-based data generation, sampling restricted by physics |
| 'Architecture' | Layers encoding known structure: transfer functions, array theory, Green's functions, graphs, operators |
| 'Loss'| Residuals of Maxwell's equations, boundary conditions, array-factor or passivity penalties |
| 'Optimization' | Training procedures shaped by physics: loss balancing, causality, differentiable solvers, adjoints |

## Selection criteria
For reviewing PIML methods for B5G antenna and array design, we adopted a literature review methodology specifically proposed for wireless communications ([Niyato, D.; Dobre, O.A.; Duong, T.Q.; Karagiannidis, G.K.; Schober, R.](https://arxiv.org/abs/2509.25828)). First, we compared this literature review with existing reviews on PIML on applied EM. Second, we performed an extensive literature data search from established databases such as IEEE Xplore, Scopus, and Google Scholar using different combinations of the terms physics-informed, physics-aware, PIML, and knowledge-based with antenna, array, metasurfaces, RIS, and electromagnetic solver. The database search ran from 20th November 2026 to 1st December 2026. Additionally, several constraints to the literature review search were imposed: 1) Antenna-related papers were prioritized in journals with an impact factor above 2 and flagship antenna and propagation conferences; 2) AI and PIML  methodological papers were drawn from the flagship ML/DL conferences and from journals with an impact factor above 2. Studies from the last five years form the core of the review, complemented by seminal earlier works. After screening, 69 papers were retained for review, 49 were studied as core work on PIML methodology, and 10 related survey papers were kept for comparison. Third, every study is classified by the stage of the learning pipeline at which physical knowledge is embedded, following the five-stage view of ML by ([Brunton, 2021](https://doi.org/10.1007/s10409-021-01143-6)).

## Contents
- **Physics-Informed ML for Antennas and Electromagnetics**
  - [Related reviews](#related-reviews) (10)
  - [Background](#background) (6)
  - [Single-element antennas](#single-element-antennas) (15)
  - [Antenna arrays](#antenna-arrays) (17)
  - [Metasurfaces and RIS](#metasurfaces-and-ris) (11)
  - [PIML-accelerated EM solvers](#piml-accelerated-em-solvers) (26)
- **Physics-Informed ML: Methods**
  - [Method reviews and taxonomies](#method-reviews-and-taxonomies) (6)
  - [PINNs: foundations and training](#pinns-foundations-and-training) (14)
  - [Neural operators](#neural-operators) (13)
  - [Hybrid solvers, differentiable physics and learned simulators](#hybrid-solvers-differentiable-physics-and-learned-simulators) (8)
  - [Architectures and inductive biases](#architectures-and-inductive-biases) (5)
  - [Benchmarks and foundation models](#benchmarks-and-foundation-models) (3)
 
## Physics-Informed ML for Antennas and Electromagnetics

### Related reviews

ML/DL and physics-informed reviews in electromagnetics and antennas that this review compares with.

- **From Literature to Insights: Methodological Guidelines for Survey Writing in Communications Research**. Niyato, D.; Dobre, O.A.; Duong, T.Q.; Karagiannidis, G.K.; Schober, R. , 2025, [arXiv:cs.NI/2509.25828]. 
- **Advancements in Physics-Informed Neural Networks for Solving Maxwell's Equations: A Systematic Literature Review**. L. Schmeing, F. Pioch. *Electronics (MDPI)*, 2026. [[Paper]](https://doi.org/10.3390/electronics15112424)
- **Application of Artificial Intelligence in Antenna Design: Fundamentals, Algorithms, Applications and Opportunities**. Y. Amraoui, I. Halkhams, R. El Alami et al. *Arch. Comput. Methods Eng.*, 2026. [[Paper]](https://doi.org/10.1007/s11831-026-10723-3)
- **Deep Learning-Enabled Generative Antenna Design: Review and Prospects**. Z. N. Chen, P. Liu, Y. Kuang et al. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://doi.org/10.1109/TAP.2026.3662776)
- **Surrogate-Based EM Design of RF and Microwave Components: A Systematic Review of Workflow Roles, Inverse Design, Multifidelity, and Active Learning**. M. Prousali, S. Tsitsos. *Sensors (MDPI)*, 2026. [[Paper]](https://www.mdpi.com/1424-8220/26/8/2504)
- **From Maxwell's Equations to Artificial Intelligence: The Evolution of Physics-Guided AI in Nanophotonics and Electromagnetics**. O. A. M. Abdelraouf, A. M. A. Ahmed, E. Eldele et al. *Optics & Laser Technology*, 2025. [[Paper]](https://doi.org/10.1016/j.optlastec.2025.113828)
- **Physics-Informed Learning in Artificial Electromagnetic Materials**. Y. Deng, K. Fan, B. Jin et al. *Applied Physics Reviews*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Physics-Informed+Learning+in+Artificial+Electromagnetic+Materials%22)
- **Applications of Machine Learning and Deep Learning in Antenna Design, Optimization, and Selection: A Review**. N. Sarker, P. Podder, M. R. H. Mondal et al. *IEEE Access*, 2023. [[Paper]](https://doi.org/10.1109/ACCESS.2023.3317371)
- **A Review on Machine Learning and Deep Learning for Various Antenna Design Applications**. M. M. Khan, S. Hossain, P. Mozumdar et al. *Heliyon*, 2022. [[Paper]](https://doi.org/10.1016/j.heliyon.2022.e09317)
- **Artificial Neural Networks for Microwave Computer-Aided Design: The State of the Art**. F. Feng, W. Na, Q.-J. Zhang et al. *IEEE Trans. Microw. Theory Techn.*, 2022. [[Paper]](https://doi.org/10.1109/TMTT.2022.3197751)
- **DNNs as Applied to Electromagnetics, Antennas, and Propagation: A Review**. A. Massa, D. Marcantonio, X. Chen et al. *IEEE Antennas Wireless Propag. Lett.*, 2019. [[Scholar]](https://scholar.google.com/scholar?q=%22DNNs+as+Applied+to+Electromagnetics%2C+Antennas%2C+and+Propagation%3A+A+Review%22)

### Background

Seminal space-mapping / knowledge-based neural network papers and related non-PIML work.

- **Efficient Neural Network-Based Reconstruction of Three-Dimensional Antenna Radiation Patterns From Two-Dimensional Cuts**. S. Jan, Y. Liu, C. D. Sarris. *IEEE Open J. Antennas Propag.*, 2025. [[Paper]](https://doi.org/10.1109/OJAP.2025.3544968)
- **Optimization of Reconfigurable Intelligent Surface Codebooks Using a Mutual Coupling Aware CNN Model of Scattered Fields**. Y. Liu, C. D. Sarris. *IEEE Antennas Wireless Propag. Lett.*, 2025. [[Paper]](https://doi.org/10.1109/LAWP.2025.3585743)
- **Electromagnetic Sensitivity Analysis and Shape Optimization Using Method of Moments and Automatic Differentiation**. J. I. Toivanen, R. A. E. Mäkinen, S. Järvenpää et al. *IEEE Trans. Antennas Propag.*, 2009. [[Scholar]](https://scholar.google.com/scholar?q=%22Electromagnetic+Sensitivity+Analysis+and+Shape+Optimization+Using+Method+of+Moments+and+Automatic+Differentiation%22) 'Optimization'
- **Neural Space-Mapping Optimization for EM-Based Design**. J. W. Bandler, M. A. Ismail, J. E. Rayas-Sánchez et al. *IEEE Trans. Microw. Theory Techn.*, 2000. [[Scholar]](https://scholar.google.com/scholar?q=%22Neural+Space-Mapping+Optimization+for+EM-Based+Design%22) 'Problem' 'Data'
- **Knowledge-Based Neural Models for Microwave Design**. F. Wang, Q.-J. Zhang. *IEEE Trans. Microw. Theory Techn.*, 1997. [[Scholar]](https://scholar.google.com/scholar?q=%22Knowledge-Based+Neural+Models+for+Microwave+Design%22) 'Architecture'
- **Space Mapping Technique for Electromagnetic Optimization**. J. W. Bandler, R. M. Biernacki, S. H. Chen et al. *IEEE Trans. Microw. Theory Techn.*, 1994. [[Scholar]](https://scholar.google.com/scholar?q=%22Space+Mapping+Technique+for+Electromagnetic+Optimization%22) 'Problem' 'Data'

### Single-element antennas

Modeling, inverse design and tolerance analysis of individual antennas, feeds and matching networks.

- **A 2-D Physics-Informed Neural Network-Based Inverse-Design Method of Antenna Superstrate for Radiation and Scattering Problems**. Y. Zhao, Z. Bao, Y. Li. *IEEE Trans. Antennas Propag.*, 2026. [[Scholar]](https://scholar.google.com/scholar?q=%22A+2-D+Physics-Informed+Neural+Network-Based+Inverse-Design+Method+of+Antenna+Superstrate+for+Radiation+and+Scattering+Problems%22) 'Loss'
- **Performance Improvement of an HF Matching and Decoupling Network Using Physics-Informed Neural Networks**. S. Bilaki, A. Afsari, B. D. Van Veen et al. *IEEE Trans. Antennas Propag.*, 2026. [[Scholar]](https://scholar.google.com/scholar?q=%22Performance+Improvement+of+an+HF+Matching+and+Decoupling+Network+Using+Physics-Informed+Neural+Networks%22) 'Loss'
- **Reconstruction of 3-D Antenna Radiation Patterns From 2-D Cuts via Deep Learning of Spherical Harmonic Coefficients**. Y. Liu, C. D. Sarris. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://doi.org/10.1109/TAP.2026.3757133) 'Problem' 'Data'
- **Efficient Uncertainty Analysis for Printed Microstrip Antennas Using a Physics-Informed Deep Operator Network**. S. Qi, C. D. Sarris. *IEEE AP-S/URSI 2025*, 2025. [[Paper]](https://doi.org/10.1109/AP-S/CNC-USNC-URSI55537.2025.11266710) 'Architecture' 'Loss'
- **Microstrip Patch Antenna Modeling Using Neural Networks with Knowledge-Based Regularization**. E. S. Saçın, A. C. Durgun. *Neural Computing and Applications*, 2025. [[Paper]](https://doi.org/10.1007/s00521-024-10860-5) 'Loss'
- **Neuro-Transfer Function Model for Neutralization Lines Design of UWB MIMO Antennas**. W. Liu, Y. Zhang, F. Feng et al. *IEEE AP-S/CNC-USNC-URSI 2025*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Neuro-Transfer+Function+Model+for+Neutralization+Lines+Design+of+UWB+MIMO+Antennas%22) 'Architecture'
- **Physics-Informed Graph Neural Networks for the Inverse Design of GHz Reconfigurable Antenna**. C. Pan, N. Verma, J. C. Sturm. *EuCAP 2025*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Physics-Informed+Graph+Neural+Networks+for+the+Inverse+Design+of+GHz+Reconfigurable+Antenna%22) 'Architecture' 'Loss'
- **Inverse Design Method for Horn Antennas Based on Knowledge-Embedded Physics-Informed Neural Networks**. J.-P. Liu, B.-Z. Wang, C.-S. Chen et al. *IEEE Antennas Wireless Propag. Lett.*, 2024. [[Paper]](https://doi.org/10.1109/LAWP.2024.3365690) 'Architecture' 'Loss'
- **Accurate Modeling of Antenna Structures by Means of Domain Confinement and Pyramidal Deep Neural Networks**. S. Koziel, N. Çalık, P. Mahouti et al. *IEEE Trans. Antennas Propag.*, 2022. [[Paper]](https://doi.org/10.1109/TAP.2021.3111299) 'Data'
- **An Efficient Knowledge-Based Artificial Neural Network for the Design of Circularly Polarized 3-D-Printed Lens Antenna**. Y.-F. Liu, L. Peng, W. Shao. *IEEE Trans. Antennas Propag.*, 2022. [[Scholar]](https://scholar.google.com/scholar?q=%22An+Efficient+Knowledge-Based+Artificial+Neural+Network+for+the+Design+of+Circularly+Polarized+3-D-Printed+Lens+Antenna%22) 'Architecture'
- **Knowledge-Based Performance-Driven Modeling of Antenna Structures**. S. Koziel, A. Pietrenko-Dabrowska. *Knowledge-Based Systems*, 2022. [[Paper]](https://doi.org/10.1016/j.knosys.2021.107698) 'Data'
- **Inverse Artificial Neural Network for Multiobjective Antenna Design**. L.-Y. Xiao, W. Shao et al. *IEEE Trans. Antennas Propag.*, 2021. [[Scholar]](https://scholar.google.com/scholar?q=%22Inverse+Artificial+Neural+Network+for+Multiobjective+Antenna+Design%22) 'Problem'
- **Multiparameter Modeling With ANN for Antenna Design**. L.-Y. Xiao, W. Shao, F.-L. Jin et al. *IEEE Trans. Antennas Propag.*, 2018. [[Scholar]](https://scholar.google.com/scholar?q=%22Multiparameter+Modeling+With+ANN+for+Antenna+Design%22) 'Architecture'
- **Parametric Modeling of EM Behavior of Microwave Components Using Combined Neural Networks and Pole-Residue-Based Transfer Functions**. F. Feng, C. Zhang, J. Ma et al. *IEEE Trans. Microw. Theory Techn.*, 2016. [[Paper]](https://doi.org/10.1109/TMTT.2015.2504099) 'Architecture'
- **Antenna Optimization Through Space Mapping**. J. Zhu, J. W. Bandler, N. K. Nikolova et al. *IEEE Trans. Antennas Propag.*, 2007. [[Scholar]](https://scholar.google.com/scholar?q=%22Antenna+Optimization+Through+Space+Mapping%22) 'Problem' 'Data'

### Antenna arrays

Array synthesis with mutual coupling, active element patterns, sparse/thinned, time-modulated and series-fed arrays.

- **Efficient 2-D Pattern Synthesis for Planar Series-Fed Microstrip Antenna Arrays Using Physics-Informed Graph Convolutional Networks**. Z. Bao, Y. Liu, Y. Li et al. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://doi.org/10.1109/TAP.2026.3652247) 'Architecture'
- **Novel Physics-Aware Attention-Based Machine Learning Approach for Mutual Coupling Modeling**. C. Wang et al. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://arxiv.org/abs/2507.09561) 'Architecture' 'Loss'
- **Phase-Only Synthesis of Cosecant-Squared Patterns with Reduced Sidelobes in Large Planar Arrays via Physics-Informed Deep Neural Networks**. T. Sallam, A. M. Attiya. *Scientific Reports*, 2026. [[Paper]](https://doi.org/10.1038/s41598-026-58299-z) 'Loss'
- **Physics-Informed Generative Adversarial Network for Synthesis of Nonuniform Antenna Arrays with Mutual Coupling**. L. Zhang, Y. Liu, J. Chen et al. *Micromachines*, 2026. [[Paper]](https://doi.org/10.3390/mi17070788) 'Architecture' 'Loss'
- **A Planar Array Synthesis Method Based on Deep Learning and Radiation Pattern Superposition Method**. J. Huang, R. Liu, N. Zhang et al. *IEEE Trans. Antennas Propag.*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22A+Planar+Array+Synthesis+Method+Based+on+Deep+Learning+and+Radiation+Pattern+Superposition+Method%22) 'Data' 'Loss'
- **Accurate and Efficient Pattern Synthesis Using Generative Adversarial Network for Series-Fed Microstrip Antenna Array With New Elements**. K. Chen, Z. D. Bao, Y. T. Liu et al. *IEEE Trans. Antennas Propag.*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Accurate+and+Efficient+Pattern+Synthesis+Using+Generative+Adversarial+Network+for+Series-Fed+Microstrip+Antenna+Array+With+New+Elements%22) 'Loss'
- **Design of Sparse Antenna Arrays Using the Physics-Aware Generative Adversarial Network**. C. Wang, Y. Zhang, S. Gao et al. *IEEE Trans. Antennas Propag.*, 2025. [[Paper]](https://doi.org/10.1109/TAP.2025.3570528) 'Architecture' 'Loss'
- **Physics-Informed Deep Neural Network for Low Sidelobe Time-Modulated Antenna Array Synthesis With Harmonic Suppression**. T. Sallam, Q. Wang, A. M. Attiya. *IEEE Access*, 2025. [[Paper]](https://doi.org/10.1109/ACCESS.2025.3569091) 'Loss'
- **Beam Coefficient Prediction for Antenna Arrays Using Physics-Aware Convolutional Neural Networks**. G. D. King, M. A. Towfiq, A. C. Gurbuz et al. *IEEE Access*, 2024. [[Paper]](https://doi.org/10.1109/ACCESS.2024.3491828) 'Loss'
- **Circularly Polarized Antenna Array Synthesis Based on Machine-Learning-Assisted Surrogate Modeling**. X. Yang, Y. Zhao, M. Wan et al. *IEEE Trans. Antennas Propag.*, 2024. [[Paper]](https://doi.org/10.1109/TAP.2023.3335808) 'Problem'
- **Application of KNN for Linear Array Pattern Prediction Based on the Active Element Pattern Method**. X. Yang, Y. Chen, Y. Zhao et al. *IEEE Antennas Wireless Propag. Lett.*, 2023. [[Scholar]](https://scholar.google.com/scholar?q=%22Application+of+KNN+for+Linear+Array+Pattern+Prediction+Based+on+the+Active+Element+Pattern+Method%22) 'Problem'
- **Knowledge-Guided Active-Base-Element Modeling in Machine-Learning-Assisted Antenna-Array Design**. Q. Wu, W. Chen, C. Yu et al. *IEEE Trans. Antennas Propag.*, 2023. [[Scholar]](https://scholar.google.com/scholar?q=%22Knowledge-Guided+Active-Base-Element+Modeling+in+Machine-Learning-Assisted+Antenna-Array+Design%22) 'Problem' 'Data'
- **Synthesis of Linear Sparse Array Using DNN-Based Machine-Learning Method**. X. Yang, D. Yang, Y. Zhao et al. *IEEE Trans. Antennas Propag.*, 2023. [[Paper]](https://doi.org/10.1109/TAP.2023.3278878) 'Problem' 'Data'
- **Knowledge-Based Neural Network for Thinned Array Modeling With Active Element Patterns**. Y. Hong, W. Shao, Y.-H. Lv et al. *IEEE Trans. Antennas Propag.*, 2022. [[Paper]](https://doi.org/10.1109/TAP.2022.3187518) 'Problem' 'Architecture'
- **Machine Learning-Assisted Array Synthesis Using Active Base Element Modeling**. Q. Wu, W. Chen, C. Yu et al. *IEEE Trans. Antennas Propag.*, 2022. [[Paper]](https://doi.org/10.1109/TAP.2021.3137523) 'Problem'
- **Nonuniform Planar Array Synthesis Including Mutual Coupling Effects Based on ANN**. Y. Gong, S. Xiao, Y. Zheng et al. *IEEE AP-S/URSI 2021*, 2021. [[Paper]](https://doi.org/10.1109/APS/URSI47566.2021.9704519) 'Problem'
- **Multi-Grade Artificial Neural Network for the Design of Finite Periodic Arrays**. L.-Y. Xiao, W. Shao et al. *IEEE Trans. Antennas Propag.*, 2019. [[Paper]](https://doi.org/10.1109/TAP.2019.2900359) 'Problem' 'Architecture'

### Metasurfaces and RIS

Programmable metasurfaces, reconfigurable intelligent surfaces and physics-compliant models.

- **Efficient Modeling of Quasi-Periodic Structures Using a Physics-Informed Deep Operator Network**. S. Qi, C. D. Sarris. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://doi.org/10.1109/TAP.2026.3666999) 'Problem' 'Architecture' 'Loss' 'Optimization'
- **Physics-Informed Deep Learning Method for Real-Time Multi-Harmonic Beamforming Based on Space-Time-Coding Metasurface**. J. Bao et al. *Advanced Electronic Materials*, 2026. [[Paper]](https://doi.org/10.1002/aelm.202500595) 'Architecture' 'Loss'
- **RISnet: A Domain-Knowledge Driven Neural Network Architecture for RIS Optimization With Mutual Coupling and Partial CSI**. B. Peng, K.-L. Besser, S. Shen et al. *IEEE Trans. Wireless Commun.*, 2025. [[Paper]](https://doi.org/10.1109/TWC.2025.3536178) [[Code]](https://github.com/bilepeng/risnet) 'Architecture'
- **Experimentally Realized Physical-Model-Based Frugal Wave Control in Metasurface-Programmable Complex Media**. J. Sol, H. Prod'homme, L. Le Magoarou et al. *Nature Communications*, 2024. [[Paper]](https://doi.org/10.1038/s41467-024-46916-2) 'Problem' 'Architecture'
- **Mutual Coupling in RIS-Aided Communication: Model Training and Experimental Validation**. P. Zheng, R. Wang, A. Shamim et al. *IEEE Trans. Wireless Commun.*, 2024. [[Paper]](https://arxiv.org/abs/2311.10544) 'Problem' 'Data'
- **Physics-Driven Unsupervised Deep Learning Network for Programmable Metasurface-Based Beamforming**. J. Bao, W. Li, S. Huang et al. *iScience*, 2024. [[Paper]](https://doi.org/10.1016/j.isci.2024.110595) 'Architecture' 'Loss'
- **Physics-Informed Inverse Design of Programmable Metasurfaces**. Y. Xu, J.-Q. Yang, K. Fan et al. *Advanced Science*, 2024. [[Paper]](https://doi.org/10.1002/advs.202406878) 'Architecture'
- **Deep-Learning-Assisted Reconfigurable Metasurface Antenna for Real-Time Holographic Beam Steering**. H. Ma, J.-S. Kim, J.-H. Choe et al. *Nanophotonics*, 2023. [[Paper]](https://doi.org/10.1515/nanoph-2022-0789) 'Architecture' 'Loss'
- **PhysFad: Physics-Based End-to-End Channel Modeling of RIS-Parametrized Environments With Adjustable Fading**. R. Faqiri, C. Saigre-Tardif, G. C. Alexandropoulos et al. *IEEE Trans. Wireless Commun.*, 2023. [[Paper]](https://doi.org/10.1109/TWC.2022.3196834) 'Problem' 'Architecture'
- **Intelligent Beamforming via Physics-Inspired Neural Networks on Programmable Metasurface**. S. Li, Z. Liu, S. Fu et al. *IEEE Trans. Antennas Propag.*, 2022. [[Paper]](https://doi.org/10.1109/TAP.2022.3140891) 'Architecture' 'Loss'
- **Programmable Metasurface Intelligent Beamforming**. S. Li, Z. Liu, Y. Wang et al. *EuCAP 2022*, 2022. [[Paper]](https://doi.org/10.23919/EuCAP53622.2022.9769249) 'Architecture' 'Loss'

### PIML-accelerated EM solvers

Physics-informed and hybrid neural solvers for Maxwell's equations, scattering and time-domain modeling.

- **Data-Driven FDTD Modeling of Multipole Dispersive and Kerr-Raman Nonlinear Media**. T. Xu, C. D. Sarris. *IEEE Trans. Microw. Theory Techn.*, 2026. [[Paper]](https://doi.org/10.1109/TMTT.2026.3727191) 'Problem' 'Optimization'
- **Electromagnetic Inverse Design Based on Physics Informed Neural Network with Generalization Across 1D PEC Geometries**. H. Chang, J. Fan, R. Wang et al. *IEEE Trans. Antennas Propag.*, 2026. [[Paper]](https://doi.org/10.1109/TAP.2026.3675308) 'Loss'
- **Fast Full-Wave Electromagnetic Forward Solver Based on Kolmogorov-Arnold Network**. Q. Zhang, C. Yin, Q. Xu et al. *IEEE Trans. Antennas Propag.*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Fast+Full-Wave+Electromagnetic+Forward+Solver+Based+on+Kolmogorov-Arnold+Network%22) 'Architecture'
- **Hybrid Physics-Data-Driven Neural Network for Accurate Modeling of Scattering Problems**. X. Zheng, T. J. Peng, J. Hou et al. *IEEE Trans. Antennas Propag.*, 2025. [[Scholar]](https://scholar.google.com/scholar?q=%22Hybrid+Physics-Data-Driven+Neural+Network+for+Accurate+Modeling+of+Scattering+Problems%22) 'Data' 'Loss'
- **Physics-Informed Deep Learning for Inverse Scattering of Irregular Targets From Near-Field Data**. H. Li, J. G. Liu, Y. Wang et al. *IEEE Antennas Wireless Propag. Lett.*, 2025. [[Paper]](https://doi.org/10.1109/LAWP.2025.3602833) 'Loss'
- **Physics-Informed Deep Operator Network for 3-D Time-Domain Electromagnetic Modeling**. S. Qi, C. D. Sarris. *IEEE Trans. Microw. Theory Techn.*, 2025. [[Paper]](https://doi.org/10.1109/TMTT.2024.3521389) 'Architecture' 'Loss'
- **Physics-Informed Neural Modeling of 2D Transient Electromagnetic Fields**. S. Oh, S. K. Hong. *Applied Sciences (MDPI)*, 2025. [[Paper]](https://doi.org/10.3390/app152312612) 'Loss'
- **Spatial-Temporal Electromagnetic Field Simulation Based on Fourier Neural Operator**. D. Zhou, M. Fang, J. Feng et al. *IEEE Trans. Antennas Propag.*, 2025. [[Paper]](https://doi.org/10.1109/TAP.2025.3571529) 'Architecture'
- **A Domain-Adaptive Physics-Informed Neural Network for Inverse Problems of Maxwell's Equations in Heterogeneous Media**. S. Piao, H. Gu, A. Wang et al. *IEEE Antennas Wireless Propag. Lett.*, 2024. [[Scholar]](https://scholar.google.com/scholar?q=%22A+Domain-Adaptive+Physics-Informed+Neural+Network+for+Inverse+Problems+of+Maxwell%27s+Equations+in+Heterogeneous+Media%22) 'Loss'
- **FDTD-Equivalent Neural Network Model for Electromagnetic Simulations**. Y. Cheng, S. Huang, X. Zhang et al. *IEEE AP-S/INC-USNC-URSI 2024*, 2024. [[Scholar]](https://scholar.google.com/scholar?q=%22FDTD-Equivalent+Neural+Network+Model+for+Electromagnetic+Simulations%22) 'Architecture'
- **Hybrid Physics-Informed Neural Network for the Wave Equation With Unconditionally Stable Time-Stepping**. S. Qi, C. D. Sarris. *IEEE Antennas Wireless Propag. Lett.*, 2024. [[Scholar]](https://scholar.google.com/scholar?q=%22Hybrid+Physics-Informed+Neural+Network+for+the+Wave+Equation+With+Unconditionally+Stable+Time-Stepping%22) 'Problem' 'Loss'
- **Physics-Informed Deep Model for Fast Time-Domain Electromagnetic Simulation and Inversion**. H. Liu, Y. Fan, F. Ding et al. *IEEE Trans. Antennas Propag.*, 2024. [[Paper]](https://doi.org/10.1109/TAP.2024.3433389) 'Loss'
- **Physics-Informed Generative Neural Networks for RF Propagation Prediction with Application to Indoor Body Perception**. F. Fieramosca, V. Rampa, M. D'Amico et al. *EuCAP 2024*, 2024. [[Paper]](https://doi.org/10.23919/EuCAP60739.2024.10501077) 'Loss'
- **Solving Combined Field Integral Equations With Physics-Informed Graph Residual Learning for EM Scattering of 3-D PEC Targets**. T. Shan, M. Li, F. Yang et al. *IEEE Trans. Antennas Propag.*, 2024. [[Paper]](https://doi.org/10.1109/TAP.2023.3331262) 'Problem' 'Architecture'
- **Towards Physics-Informed Graph Neural Network-Based Computational Electromagnetics**. S. Bakirtzis, M. Fiore, I. Wassell. *IEEE AP-S/URSI 2024*, 2024. [[Scholar]](https://scholar.google.com/scholar?q=%22Towards+Physics-Informed+Graph+Neural+Network-Based+Computational+Electromagnetics%22) 'Architecture' 'Loss'
- **Electromagnetic Modeling Using an FDTD-Equivalent Recurrent Convolution Neural Network: Accurate Computing on a Deep Learning Framework**. L. Guo, M. Li, S. Xu et al. *IEEE Antennas Propag. Mag.*, 2023. [[Scholar]](https://scholar.google.com/scholar?q=%22Electromagnetic+Modeling+Using+an+FDTD-Equivalent+Recurrent+Convolution+Neural+Network%3A+Accurate+Computing+on+a+Deep+Learning+Framework%22) 'Architecture' 'Optimization'
- **Electromagnetic-Thermal Analysis With FDTD and Physics-Informed Neural Networks**. S. Qi, C. D. Sarris. *IEEE J. Multiscale Multiphys. Comput. Tech.*, 2023. [[Scholar]](https://scholar.google.com/scholar?q=%22Electromagnetic-Thermal+Analysis+With+FDTD+and+Physics-Informed+Neural+Networks%22) 'Problem' 'Loss'
- **Neural Operator-Based Surrogate Solver for Free-Form Electromagnetic Inverse Design**. Y. Augenstein, T. Repän, C. Rockstuhl. *ACS Photonics*, 2023. [[Paper]](https://doi.org/10.1021/acsphotonics.3c00156) [[Code]](https://github.com/tfp-photonics/neurop_invdes) 'Architecture'
- **Physics-Informed Supervised Residual Learning for 2-D Inverse Scattering Problems**. T. Shan, Z. Lin, X. Song et al. *IEEE Trans. Antennas Propag.*, 2023. [[Paper]](https://doi.org/10.1109/TAP.2023.3242372) 'Problem' 'Architecture'
- **Physics-Informed Supervised Residual Learning for Electromagnetic Modeling**. T. Shan, J. Zeng, X. Song et al. *IEEE Trans. Antennas Propag.*, 2023. [[Paper]](https://doi.org/10.1109/TAP.2023.3245281) 'Problem' 'Architecture'
- **High Speed Simulation and Freeform Optimization of Nanophotonic Devices with Physics-Augmented Deep Learning (WaveY-Net)**. M. Chen, R. Lupoiu, C. Mao et al. *ACS Photonics*, 2022. [[Paper]](https://doi.org/10.1021/acsphotonics.2c00876) 'Data' 'Loss'
- **Physics Informed Neural Networks for Electromagnetic Analysis**. A. Khan, D. A. Lowther. *IEEE Trans. Magn.*, 2022. [[Scholar]](https://scholar.google.com/scholar?q=%22Physics+Informed+Neural+Networks+for+Electromagnetic+Analysis%22) 'Loss'
- **Principle and Application of Physics-Inspired Neural Networks for Electromagnetic Problems**. Z. Liu, F. Xu. *IGARSS 2022*, 2022. [[Scholar]](https://scholar.google.com/scholar?q=%22Principle+and+Application+of+Physics-Inspired+Neural+Networks+for+Electromagnetic+Problems%22) 'Architecture'
- **A Theory-Guided Deep Neural Network for Time Domain Electromagnetic Simulation and Inversion Using a Differentiable Programming Platform**. Y. Hu et al. *IEEE Trans. Antennas Propag.*, 2021. [[Scholar]](https://scholar.google.com/scholar?q=%22A+Theory-Guided+Deep+Neural+Network+for+Time+Domain+Electromagnetic+Simulation+and+Inversion+Using+a+Differentiable+Programming+Platform%22) 'Architecture' 'Optimization'
- **Physics-Informed Deep Neural Networks for Transient Electromagnetic Analysis**. O. Noakoasteen, S. Wang, Z. Peng et al. *IEEE Open J. Antennas Propag.*, 2020. [[Scholar]](https://scholar.google.com/scholar?q=%22Physics-Informed+Deep+Neural+Networks+for+Transient+Electromagnetic+Analysis%22) 'Architecture'
- **Physics-Informed Neural Networks for Inverse Problems in Nano-Optics and Metamaterials**. Y. Chen, L. Lu, G. E. Karniadakis et al. *Optics Express*, 2020. [[Paper]](https://doi.org/10.1364/OE.384875) 'Loss'

## Physics-Informed ML: Methods

### Method reviews and taxonomies

- **Neural Operators for Accelerating Scientific Simulations and Design**. K. Azizzadenesheli, N. Kovachki, Z. Li et al. *Nature Reviews Physics*, 2024. [[Paper]](https://doi.org/10.1038/s42254-024-00712-5)
- **Integrating Scientific Knowledge with Machine Learning for Engineering and Environmental Systems**. J. Willard, X. Jia, S. Xu et al. *ACM Computing Surveys*, 2022. [[Paper]](https://doi.org/10.1145/3514228)
- **Scientific Machine Learning Through Physics-Informed Neural Networks: Where We Are and What's Next**. S. Cuomo, V. S. Di Cola, F. Giampaolo et al. *J. Scientific Computing*, 2022. [[Paper]](https://doi.org/10.1007/s10915-022-01939-z)
- **Applying Machine Learning to Study Fluid Mechanics**. S. L. Brunton. *Acta Mechanica Sinica*, 2021. [[Paper]](https://doi.org/10.1007/s10409-021-01143-6)
- **Physics-Informed Machine Learning**. G. E. Karniadakis, I. G. Kevrekidis, L. Lu et al. *Nature Reviews Physics*, 2021. [[Paper]](https://doi.org/10.1038/s42254-021-00314-5)
- **Theory-Guided Data Science: A New Paradigm for Scientific Discovery from Data**. A. Karpatne, G. Atluri, J. H. Faghmous et al. *IEEE Trans. Knowledge Data Eng.*, 2017. [[Paper]](https://doi.org/10.1109/TKDE.2017.2720168)

### PINNs: foundations and training

Physics in the loss, training pathologies, weighting, domain decomposition, multi-fidelity and UQ.

- **Challenges in Training PINNs: A Loss Landscape Perspective**. P. Rathore, W. Lei, Z. Frangella et al. *ICML (Oral)*, 2024. [[Paper]](https://arxiv.org/abs/2402.01868) [[Code]](https://github.com/pratikrathore8/opt_for_pinns) 'Optimization'
- **Respecting Causality for Training Physics-Informed Neural Networks**. S. Wang, S. Sankaran, P. Perdikaris. *Computer Methods Appl. Mech. Eng.*, 2024. [[Paper]](https://doi.org/10.1016/j.cma.2024.116813) [[Code]](https://github.com/PredictiveIntelligenceLab/jaxpi) 'Loss' 'Optimization'
- **Self-Adaptive Physics-Informed Neural Networks**. L. McClenny, U. Braga-Neto. *J. Computational Physics*, 2023. [[Paper]](https://doi.org/10.1016/j.jcp.2022.111722) [[Code]](https://github.com/levimcclenny/SA-PINNs) 'Loss' 'Optimization'
- **When and Why PINNs Fail to Train: A Neural Tangent Kernel Perspective**. S. Wang, X. Yu, P. Perdikaris. *J. Computational Physics*, 2022. [[Paper]](https://doi.org/10.1016/j.jcp.2021.110768) [[Code]](https://github.com/PredictiveIntelligenceLab/PINNsNTK) 'Loss' 'Optimization'
- **B-PINNs: Bayesian Physics-Informed Neural Networks for Forward and Inverse PDE Problems with Noisy Data**. L. Yang, X. Meng, G. E. Karniadakis. *J. Computational Physics*, 2021. [[Paper]](https://doi.org/10.1016/j.jcp.2020.109913) 'Loss' 'Optimization'
- **Characterizing Possible Failure Modes in Physics-Informed Neural Networks**. A. Krishnapriyan, A. Gholami, S. Zhe et al. *NeurIPS*, 2021. [[Paper]](https://arxiv.org/abs/2109.01050) [[Code]](https://github.com/a1k12/characterizing-pinns-failure-modes) 'Loss' 'Optimization'
- **DeepXDE: A Deep Learning Library for Solving Differential Equations**. L. Lu, X. Meng, Z. Mao et al. *SIAM Review*, 2021. [[Paper]](https://doi.org/10.1137/19M1274067) [[Code]](https://github.com/lululxvi/deepxde) 'Loss'
- **Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks**. S. Wang, Y. Teng, P. Perdikaris. *SIAM J. Scientific Computing*, 2021. [[Paper]](https://doi.org/10.1137/20M1318043) [[Code]](https://github.com/PredictiveIntelligenceLab/GradientPathologiesPINNs) 'Loss' 'Optimization'
- **A Composite Neural Network that Learns from Multi-Fidelity Data**. X. Meng, G. E. Karniadakis. *J. Computational Physics*, 2020. [[Paper]](https://doi.org/10.1016/j.jcp.2019.109020) 'Data' 'Architecture'
- **Extended Physics-Informed Neural Networks (XPINNs): A Generalized Space-Time Domain Decomposition Based Deep Learning Framework**. A. D. Jagtap, G. E. Karniadakis. *Commun. Computational Physics*, 2020. [[Paper]](https://doi.org/10.4208/cicp.OA-2020-0164) [[Code]](https://github.com/AmeyaJagtap/XPINNs) 'Problem' 'Loss'
- **Hidden Fluid Mechanics: Learning Velocity and Pressure Fields from Flow Visualizations**. M. Raissi, A. Yazdani, G. E. Karniadakis. *Science*, 2020. [[Paper]](https://doi.org/10.1126/science.aaw4741) [[Code]](https://github.com/maziarraissi/HFM) 'Loss'
- **Physics-Constrained Deep Learning for High-Dimensional Surrogate Modeling and Uncertainty Quantification without Labeled Data**. Y. Zhu, N. Zabaras, P.-S. Koutsourelakis et al. *J. Computational Physics*, 2019. [[Paper]](https://doi.org/10.1016/j.jcp.2019.05.024) [[Code]](https://github.com/cics-nd/pde-surrogate) 'Loss'
- **Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear PDEs**. M. Raissi, P. Perdikaris, G. E. Karniadakis. *J. Computational Physics*, 2019. [[Paper]](https://doi.org/10.1016/j.jcp.2018.10.045) [[Code]](https://github.com/maziarraissi/PINNs) 'Loss'
- **Artificial Neural Networks for Solving Ordinary and Partial Differential Equations**. I. E. Lagaris, A. Likas, D. I. Fotiadis. *IEEE Trans. Neural Networks*, 1998. [[Paper]](https://doi.org/10.1109/72.712178) 'Architecture' 'Loss'

### Neural operators

FNO, DeepONet, physics-informed operators and operators on irregular geometries.

- **Physics-Informed Neural Operator for Learning Partial Differential Equations (PINO)**. Z. Li, H. Zheng, N. Kovachki et al. *ACM/IMS J. Data Science*, 2024. [[Paper]](https://doi.org/10.1145/3648506) [[Code]](https://github.com/NeuralOperator/PINO) 'Architecture' 'Loss'
- **Transolver: A Fast Transformer Solver for PDEs on General Geometries**. H. Wu, H. Luo, H. Wang et al. *ICML*, 2024. [[Paper]](https://arxiv.org/abs/2402.02366) [[Code]](https://github.com/thuml/Transolver) 'Architecture'
- **Convolutional Neural Operators for Robust and Accurate Learning of PDEs**. B. Raonić, R. Molinaro, T. De Ryck et al. *NeurIPS*, 2023. [[Paper]](https://arxiv.org/abs/2302.01178) [[Code]](https://github.com/camlab-ethz/ConvolutionalNeuralOperator) 'Architecture'
- **Factorized Fourier Neural Operators**. A. Tran, A. Mathews, L. Xie et al. *ICLR*, 2023. [[Paper]](https://arxiv.org/abs/2111.13802) [[Code]](https://github.com/alasdairtran/fourierflow) 'Architecture'
- **Fourier Neural Operator with Learned Deformations for PDEs on General Geometries (Geo-FNO)**. Z. Li, D. Z. Huang, B. Liu et al. *J. Machine Learning Research*, 2023. [[Scholar]](https://scholar.google.com/scholar?q=%22Fourier+Neural+Operator+with+Learned+Deformations+for+PDEs+on+General+Geometries+%28Geo-FNO%29%22) [[Code]](https://github.com/neuraloperator/Geo-FNO) 'Architecture'
- **GNOT: A General Neural Operator Transformer for Operator Learning**. Z. Hao, Z. Wang, H. Su et al. *ICML*, 2023. [[Paper]](https://arxiv.org/abs/2302.14376) [[Code]](https://github.com/HaoZhongkai/GNOT) 'Architecture'
- **Geometry-Informed Neural Operator for Large-Scale 3D PDEs (GINO)**. Z. Li, N. Kovachki, C. Choy et al. *NeurIPS*, 2023. [[Paper]](https://arxiv.org/abs/2309.00583) [[Code]](https://github.com/neuraloperator/neuraloperator) 'Architecture'
- **Neural Operator: Learning Maps Between Function Spaces with Applications to PDEs**. N. Kovachki, Z. Li, B. Liu et al. *J. Machine Learning Research*, 2023. [[Paper]](https://www.jmlr.org/papers/v24/21-1524.html) [[Code]](https://github.com/neuraloperator/neuraloperator) 'Architecture'
- **A Comprehensive and Fair Comparison of Two Neural Operators (with Practical Extensions) Based on FAIR Data**. L. Lu, X. Meng, S. Cai et al. *Computer Methods Appl. Mech. Eng.*, 2022. [[Paper]](https://doi.org/10.1016/j.cma.2022.114778) [[Code]](https://github.com/lu-group/deeponet-fno) 'Architecture'
- **Choose a Transformer: Fourier or Galerkin**. S. Cao. *NeurIPS*, 2021. [[Paper]](https://arxiv.org/abs/2105.14995) [[Code]](https://github.com/scaomath/galerkin-transformer) 'Architecture'
- **Fourier Neural Operator for Parametric Partial Differential Equations**. Z. Li, N. Kovachki, K. Azizzadenesheli et al. *ICLR*, 2021. [[Paper]](https://arxiv.org/abs/2010.08895) [[Code]](https://github.com/neuraloperator/neuraloperator) 'Architecture'
- **Learning Nonlinear Operators via DeepONet Based on the Universal Approximation Theorem of Operators**. L. Lu, P. Jin, G. Pang et al. *Nature Machine Intelligence*, 2021. [[Paper]](https://doi.org/10.1038/s42256-021-00302-5) [[Code]](https://github.com/lululxvi/deeponet) 'Architecture'
- **Learning the Solution Operator of Parametric PDEs with Physics-Informed DeepONets**. S. Wang, H. Wang, P. Perdikaris. *Science Advances*, 2021. [[Paper]](https://doi.org/10.1126/sciadv.abi8605) [[Code]](https://github.com/PredictiveIntelligenceLab/Physics-informed-DeepONets) 'Architecture' 'Loss'

### Hybrid solvers, differentiable physics and learned simulators

- **PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers**. P. Lippe, B. Veeling, P. Perdikaris et al. *NeurIPS*, 2023. [[Paper]](https://arxiv.org/abs/2308.05732) [[Code]](https://github.com/microsoft/pdearena) 'Architecture'
- **Message Passing Neural PDE Solvers**. J. Brandstetter, D. Worrall, M. Welling. *ICLR*, 2022. [[Paper]](https://arxiv.org/abs/2202.03376) [[Code]](https://github.com/brandstetter-johannes/MP-Neural-PDE-Solvers) 'Architecture'
- **Learning Mesh-Based Simulation with Graph Networks (MeshGraphNets)**. T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez et al. *ICLR*, 2021. [[Paper]](https://arxiv.org/abs/2010.03409) [[Code]](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) 'Architecture'
- **Machine Learning-Accelerated Computational Fluid Dynamics**. D. Kochkov, J. A. Smith, A. Alieva et al. *PNAS*, 2021. [[Paper]](https://doi.org/10.1073/pnas.2101784118) [[Code]](https://github.com/google/jax-cfd) 'Problem' 'Architecture'
- **Combining Differentiable PDE Solvers and Graph Neural Networks for Fluid Flow Prediction**. F. de Avila Belbute-Peres, T. Economon, Z. Kolter. *ICML*, 2020. [[Paper]](https://arxiv.org/abs/2007.04439) [[Code]](https://github.com/locuslab/cfd-gcn) 'Architecture' 'Optimization'
- **Learning to Control PDEs with Differentiable Physics**. P. Holl, V. Koltun, N. Thuerey. *ICLR*, 2020. [[Paper]](https://arxiv.org/abs/2001.07457) [[Code]](https://github.com/tum-pbs/PhiFlow) 'Optimization'
- **Learning to Simulate Complex Physics with Graph Networks**. A. Sanchez-Gonzalez, J. Godwin, T. Pfaff et al. *ICML*, 2020. [[Paper]](https://arxiv.org/abs/2002.09405) [[Code]](https://github.com/google-deepmind/deepmind-research/tree/master/learning_to_simulate) 'Architecture'
- **Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers**. K. Um, R. Brand, Y. Fei et al. *NeurIPS*, 2020. [[Paper]](https://arxiv.org/abs/2007.00016) [[Code]](https://github.com/tum-pbs/Solver-in-the-Loop) 'Problem' 'Optimization'

### Architectures and inductive biases

Spectral bias, conservation laws and structure-preserving networks.

- **PirateNets: Physics-Informed Deep Learning with Residual Adaptive Networks**. S. Wang, B. Li, Y. Chen et al. *J. Machine Learning Research*, 2024. [[Paper]](https://www.jmlr.org/papers/v25/24-0313.html) [[Code]](https://github.com/PredictiveIntelligenceLab/jaxpi) 'Architecture'
- **Learning Physical Models that Can Respect Conservation Laws**. D. Hansen, D. C. Maddix, S. Alizadeh et al. *ICML*, 2023. [[Paper]](https://arxiv.org/abs/2302.11002) [[Code]](https://github.com/amazon-science/probconserv) 'Architecture'
- **Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains**. M. Tancik et al. *NeurIPS*, 2020. [[Paper]](https://arxiv.org/abs/2006.10739) [[Code]](https://github.com/tancik/fourier-feature-networks) 'Architecture'
- **Implicit Neural Representations with Periodic Activation Functions (SIREN)**. V. Sitzmann, J. N. P. Martel, A. W. Bergman et al. *NeurIPS*, 2020. [[Paper]](https://arxiv.org/abs/2006.09661) [[Code]](https://github.com/vsitzmann/siren) 'Architecture'
- **Hamiltonian Neural Networks**. S. Greydanus, M. Dzamba, J. Yosinski. *NeurIPS*, 2019. [[Paper]](https://arxiv.org/abs/1906.01563) [[Code]](https://github.com/greydanus/hamiltonian-nn) 'Architecture'

### Benchmarks and foundation models

- **Multiple Physics Pretraining for Spatiotemporal Surrogate Models**. M. McCabe et al. *NeurIPS*, 2024. [[Paper]](https://arxiv.org/abs/2310.02994) [[Code]](https://github.com/PolymathicAI/multiple_physics_pretraining) 'Data'
- **Poseidon: Efficient Foundation Models for PDEs**. M. Herde, B. Raonić, T. Rohner et al. *NeurIPS*, 2024. [[Paper]](https://arxiv.org/abs/2405.19101) [[Code]](https://github.com/camlab-ethz/poseidon) 'Data'
- **PDEBench: An Extensive Benchmark for Scientific Machine Learning**. M. Takamoto, T. Praditia, R. Leiteritz et al. *NeurIPS (Datasets & Benchmarks)*, 2022. [[Paper]](https://arxiv.org/abs/2210.07182) [[Code]](https://github.com/pdebench/PDEBench) 'Data'

## Contributing

Missing a paper or a code link? See [CONTRIBUTING.md](CONTRIBUTING.md). The list is generated from ['data/papers.csv'](data/papers.csv) by ['scripts/build_readme.py'](scripts/build_readme.py), so please edit the CSV, not this README.

## Citation

If you find this list useful, please cite the accompanying review (citation will be added on publication).
