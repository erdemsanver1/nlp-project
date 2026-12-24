# Error analysis (152 errors, unit: (claim, abstract) pair)

Claims with at least one error: 118.

| Category | Count | Share | Description |
|---|---:|---:|---|
| retrieval_miss | 1 | 0.7% | gold abstract not among first-stage candidates |
| rerank_demotion | 5 | 3.3% | gold abstract in first-stage top-k but reranked out of it |
| ranking_cutoff | 52 | 34.2% | gold abstract retrieved but ranked below the verified top-k |
| rationale_miss | 20 | 13.2% | abstract verified but no gold rationale sentence selected |
| false_nei | 9 | 5.9% | gold rationale (partly) selected but verdict NEI |
| label_flip | 15 | 9.9% | opposite verdict (SUPPORT vs CONTRADICT) |
| incomplete_rationale | 9 | 5.9% | correct label but no complete gold rationale in top-3 sentences |
| spurious_nei_claim | 25 | 16.4% | verdict asserted for a claim with no gold evidence |
| wrong_abstract | 16 | 10.5% | verdict asserted on a non-evidence abstract (claim has evidence elsewhere) |

## Phenomenon tags among errors

| Tag | Count | Share |
|---|---:|---:|
| low_lexical_overlap | 71 | 46.7% |
| directional | 63 | 41.4% |
| quantitative | 55 | 36.2% |
| multi_abstract | 31 | 20.4% |
| hedged_evidence | 30 | 19.7% |
| acronym_heavy | 26 | 17.1% |
| causal | 24 | 15.8% |
| negation | 21 | 13.8% |
| multi_sentence_rationale | 14 | 9.2% |
| long_abstract | 10 | 6.6% |

## Tag association with missed gold pairs (Fisher exact test)

| Tag | Gold pairs | Miss rate with | Miss rate without | Odds ratio | p |
|---|---:|---:|---:|---:|---:|
| acronym_heavy | 34 | 41.2% | 50.3% | 0.692 | 0.3544 |
| causal | 31 | 48.4% | 48.9% | 0.981 | 1.0 |
| directional | 94 | 46.8% | 50.4% | 0.865 | 0.6768 |
| hedged_evidence | 68 | 39.7% | 53.2% | 0.58 | 0.0772 |
| long_abstract | 18 | 44.4% | 49.2% | 0.826 | 0.8071 |
| low_lexical_overlap | 112 | 56.2% | 40.2% | 1.912 | 0.0263 |
| multi_abstract | 31 | 90.3% | 41.6% | 13.117 | 0.0 |
| multi_sentence_rationale | 24 | 45.8% | 49.2% | 0.874 | 0.83 |
| negation | 25 | 56.0% | 47.8% | 1.388 | 0.5245 |
| quantitative | 78 | 44.9% | 51.1% | 0.778 | 0.3944 |

## Claim-level confusions

- CONTRADICT->NEI: 24
- CONTRADICT->SUPPORT: 7
- NEI->CONTRADICT: 8
- NEI->SUPPORT: 17
- SUPPORT->CONTRADICT: 9
- SUPPORT->NEI: 26

## Examples (most confident errors per category)

### retrieval_miss

- **Claim 1110** (CONTRADICT -> NEI): Suboptimal nutrition is not predictive of chronic disease
  - Abstract 13770184 *Global, regional, and national comparative risk assessment of 79 behavioural, environmental and occupational, and metabolic risks or clusters of risks, 1990–2015: a systematic analysis for the Global Burden of Disease Study 2015*; gold CONTRADICT, predicted NOT_VERIFIED; ranks first/final None/None; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: In 2015, the ten largest contributors to global DALYs among Level 3 risks were high systolic blood pressure (211·8 million [192·7 million to 231·1 million] global DALYs), smoking (148·6 million [134·2 million to 163·1 million]), high fasting plasma glucose (143·1 million [125·1 million to 163·5 million]), high BMI (120·1 million [83·8 million to 158·4 million]), childhood undernutrition (113·3 million [103·9 million to 123·4 million]), ambient particulate matter (103·1 million [90·8 million to 115·1 million]), high total cholesterol (88·7 million [74·6 million to 105·7 million]), household air pollution (85·6 million [66·7 million to 106·1 million]), alcohol use (85·0 million [77·2 million to 93·0 million]), and diets high in sodium (83·0 million [49·3 million to 127·5 million]).
  - Selected: -

### rerank_demotion

- **Claim 54** (CONTRADICT -> CONTRADICT): AMP-activated protein kinase (AMPK) activation increases inflammation-related fibrosis in the lungs.
  - Abstract 49556906 *Metformin reverses established lung fibrosis in a bleomycin model*; gold CONTRADICT, predicted NOT_VERIFIED; ranks first/final 1/2; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: Pharmacological activation of AMPK in myofibroblasts from lungs of humans with IPF display lower fibrotic activity, along with enhanced mitochondrial biogenesis and normalization of sensitivity to apoptosis. In a bleomycin model of lung fibrosis in mice, metformin therapeutically accelerates the resolution of well-established fibrosis in an AMPK-dependent manner. These studies implicate deficient AMPK activation in non-resolving, pathologic fibrotic processes, and support a role for metformin (or other AMPK activators) to reverse established fibrosis by facilitating deactivation and apoptosis of myofibroblasts.
  - Selected: -

- **Claim 452** (CONTRADICT -> NEI): Gene expression does not vary appreciably across genetically identical cells.
  - Abstract 12804937 *Nature, Nurture, or Chance: Stochastic Gene Expression and Its Consequences*; gold CONTRADICT, predicted NOT_VERIFIED; ranks first/final 1/3; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: Gene expression is a fundamentally stochastic process, with randomness in transcription and translation leading to cell-to-cell variations in mRNA and protein levels.
  - Selected: -

- **Claim 598** (CONTRADICT -> CONTRADICT): Incidence rates of cervical cancer have increased due to nationwide screening programs based primarily on cytology to detect uterine cervical cancer.
  - Abstract 25742130 *Mass screening programmes and trends in cervical cancer in Finland and the Netherlands.*; gold CONTRADICT, predicted NOT_VERIFIED; ranks first/final 1/4; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: Incidence and mortality rates have declined more in Finland. The decline in mortality in Finland seems to be almost completely related to the screening programme whereas in the Netherlands it was initially considered to be a natural decline.
  - Selected: -

### ranking_cutoff

- **Claim 3** (SUPPORT -> NEI): 1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants.
  - Abstract 14717500 *Rare Variants Create Synthetic Genome-Wide Associations*; gold SUPPORT, predicted NOT_VERIFIED; ranks first/final 3/2; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: We propose as an alternative explanation that variants much less common than the associated one may create "synthetic associations" by occurring, stochastically, more often in association with one of the alleles at the common site versus the other allele. We show that they are not only possible, but inevitable, and that under simple but reasonable genetic models, they are likely to account for or contribute to many of the recently identified signals reported in genome-wide association studies. In conclusion, uncommon or rare genetic variants can easily create synthetic associations that are credited to common variants, and this possibility requires careful consideration in the interpretation and follow up of GWAS signals.
  - Selected: -

- **Claim 48** (CONTRADICT -> NEI): A total of 1,000 people in the UK are asymptomatic carriers of vCJD infection.
  - Abstract 13734012 *Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey*; gold CONTRADICT, predicted NOT_VERIFIED; ranks first/final 3/2; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: RESULTS Of the 32,441 appendix samples 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million).
  - Selected: -

- **Claim 70** (SUPPORT -> NEI): Activation of PPM1D suppresses p53 function.
  - Abstract 4414547 *Mosaic PPM1D mutations are associated with predisposition to breast and ovarian cancer*; gold SUPPORT, predicted NOT_VERIFIED; ranks first/final 5/10; p(S/C/N) = 0.00/0.00/0.00
  - Gold rationale: Functional studies demonstrate that the mutations result in enhanced suppression of p53 in response to ionizing radiation exposure, suggesting that the mutant alleles encode hyperactive PPM1D isoforms.
  - Selected: -

### rationale_miss

- **Claim 5** (SUPPORT -> NEI): 1/2000 in UK have abnormal PrP positivity.
  - Abstract 13734012 *Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey*; gold SUPPORT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.00/0.00/1.00
  - Gold rationale: RESULTS Of the 32,441 appendix samples 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million).
  - Selected: -

- **Claim 180** (CONTRADICT -> NEI): Blocking the interaction between TDP-43 and respiratory complex I proteins ND3 and ND6 leads to increased TDP-43-induced neuronal loss.
  - Abstract 16966326 *The Inhibition of TDP-43 Mitochondrial Localization Blocks Its Neuronal Toxicity*; gold CONTRADICT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.00/0.00/1.00
  - Gold rationale: The suppression of TDP-43 mitochondrial localization abolishes WT and mutant TDP-43-induced mitochondrial dysfunction and neuronal loss, and improves phenotypes of transgenic mutant TDP-43 mice.
  - Selected: -

- **Claim 233** (CONTRADICT -> NEI): Cell autonomous sex determination in somatic cells does not occur in Galliformes.
  - Abstract 4388470 *Somatic sex identity is cell-autonomous in the chicken*; gold CONTRADICT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.00/0.00/1.00
  - Gold rationale: These studies demonstrated that gynandromorph birds are genuine male:female chimaeras, and indicated that male and female avian somatic cells may have an inherent sex identity. In an example where female tissue was transplanted into a male host, donor cells contributing to the developing testis retained a female identity and expressed a marker of female function. Our study demonstrates that avian somatic cells possess an inherent sex identity and that, in birds, sexual differentiation is substantively cell autonomous.
  - Selected: -

### false_nei

- **Claim 808** (SUPPORT -> NEI): Most termination events in Okazaki fragments are sequence specific.
  - Abstract 36606083 *Quantitative, genome-wide analysis of eukaryotic replication initiation and termination.*; gold SUPPORT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.00/0.00/1.00
  - Gold rationale: Via the deep sequencing of Okazaki fragments, we comprehensively document replication fork directionality throughout the S. cerevisiae genome, which permits the systematic analysis of initiation, origin efficiency, fork progression, and termination.
  - Selected: Via the deep sequencing of Okazaki fragments, we comprehensively document replication fork directionality throughout the S. cerevisiae genome, which permits the systematic analysis of initiation, origin efficiency, fork progression, and termination.

- **Claim 759** (CONTRADICT -> NEI): Mathematical models predict that using Artemisinin-based combination therapy over nongametocytocidal drugs have a dramatic impact in reducing malaria transmission.
  - Abstract 1805641 *Modelling the Impact of Artemisinin Combination Therapy and Long-Acting Treatments on Malaria Transmission Intensity*; gold CONTRADICT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.01/0.00/0.99
  - Gold rationale: An efficacious antimalarial regimen with no specific gametocytocidal properties but a long prophylactic time was estimated to be more effective at reducing transmission than a short-acting ACT in the highest-transmission setting.
  - Selected: BACKGROUND Artemisinin derivatives used in recently introduced combination therapies (ACTs) for Plasmodium falciparum malaria significantly lower patient infectiousness and have the potential to reduce population-level transmission of the parasite. An efficacious antimalarial regimen with no specific gametocytocidal properties but a long prophylactic time was estimated to be more effective at reducing transmission than a short-acting ACT in the highest-transmission setting. ACT partner drugs and nonartemisinin regimens with longer prophylactic times could result in a larger impact in higher-transmission settings, although their long term benefit must be evaluated in relation to the risk of development of parasite resistance.

- **Claim 597** (SUPPORT -> NEI): Incidence rates of cervical cancer have decreased.
  - Abstract 36355784 *The effect of mass screening on incidence and mortality of squamous and adenocarcinoma of cervix uteri.*; gold SUPPORT, predicted NEI; ranks first/final 1/1; p(S/C/N) = 0.07/0.04/0.89
  - Gold rationale: RESULTS The mean incidence of cervical carcinoma in the early 1960s was 15.4 per 10(5) woman-years. In 1991, it was only 2.7 per 10(5) woman-years.
  - Selected: RESULTS The mean incidence of cervical carcinoma in the early 1960s was 15.4 per 10(5) woman-years.

### label_flip

- **Claim 1335** (SUPPORT -> CONTRADICT): UCB T cells maintain high TCR diversity after transplantation.
  - Abstract 27910499 *Quantitative assessment of T-cell repertoire recovery after hematopoietic stem cell transplantation*; gold SUPPORT, predicted CONTRADICT; ranks first/final 1/1; p(S/C/N) = 0.00/0.97/0.02
  - Gold rationale: After 6 months, cord blood-graft recipients approximated the TCR diversity of healthy individuals, whereas recipients of T cell-depleted peripheral-blood stem cell grafts had 28-fold and 14-fold lower CD4(+) and CD8(+) T cell diversities, respectively.
  - Selected: Delayed T cell recovery and restricted T cell receptor (TCR) diversity after allogeneic hematopoietic stem cell transplantation (allo-HSCT) are associated with increased risks of infection and cancer relapse. After 6 months, cord blood-graft recipients approximated the TCR diversity of healthy individuals, whereas recipients of T cell-depleted peripheral-blood stem cell grafts had 28-fold and 14-fold lower CD4(+) and CD8(+) T cell diversities, respectively.

- **Claim 593** (SUPPORT -> CONTRADICT): Incidence of heart failure decreased by 10% in women since 1979.
  - Abstract 19675911 *Trends in heart failure incidence and survival in a community-based population.*; gold SUPPORT, predicted CONTRADICT; ranks first/final 1/1; p(S/C/N) = 0.01/0.94/0.05
  - Gold rationale: RESULTS The incidence of heart failure was higher among men (378/100 000 persons; 95% confidence interval [CI], 361-395 for men; 289/100 000 persons; 95% CI, 277-300 for women) and did not change over time among men or women.
  - Selected: RESULTS The incidence of heart failure was higher among men (378/100 000 persons; 95% confidence interval [CI], 361-395 for men; 289/100 000 persons; 95% CI, 277-300 for women) and did not change over time among men or women. Survival after heart failure diagnosis was worse among men than women (relative risk, 1.33; 95% CI, 1.24-1.43) but overall improved over time (5-year age-adjusted survival, 43% in 1979-1984 vs 52% in 1996-2000, P<.001). CONCLUSION In this community-based cohort, the incidence of heart failure has not declined during 2 decades, but survival after onset of heart failure has increased overall, with less improvement among women and elderly persons.

- **Claim 1104** (SUPPORT -> CONTRADICT): Stroke patients with prior use of direct oral anticoagulants have a lower risk of in-hospital mortality than stroke patients with prior use of warfarin.
  - Abstract 3898784 *Association of Intracerebral Hemorrhage Among Patients Taking Non–Vitamin K Antagonist vs Vitamin K Antagonist Oral Anticoagulants With In-Hospital Mortality*; gold SUPPORT, predicted CONTRADICT; ranks first/final 1/1; p(S/C/N) = 0.06/0.92/0.01
  - Gold rationale: The unadjusted in-hospital mortality rates were 32.6% for warfarin, 26.5% for NOACs, and 22.5% for no OACs. Compared with patients without prior use of OACs, the risk of in-hospital mortality was higher among patients with prior use of warfarin (adjusted risk difference [ARD], 9.0% [97.5% CI, 7.9% to 10.1%]; adjusted odds ratio [AOR], 1.62 [97.5% CI, 1.53 to 1.71]) and higher among patients with prior use of NOACs (ARD, 3.3% [97.5% CI, 1.7% to 4.8%]; AOR, 1.21 [97.5% CI, 1.11-1.32]). Compared with patients with prior use of warfarin, patients with prior use of NOACs had a lower risk of in-hospital mortality (ARD, −5.7% [97.5% CI, −7.3% to −4.2%]; AOR, 0.75 [97.5% CI, 0.69 to 0.81]). Prior use of NOACs, compared with prior use of warfarin, was associated with lower risk of in-hospital mortality.
  - Selected: Compared with patients without prior use of OACs, the risk of in-hospital mortality was higher among patients with prior use of warfarin (adjusted risk difference [ARD], 9.0% [97.5% CI, 7.9% to 10.1%]; adjusted odds ratio [AOR], 1.62 [97.5% CI, 1.53 to 1.71]) and higher among patients with prior use of NOACs (ARD, 3.3% [97.5% CI, 1.7% to 4.8%]; AOR, 1.21 [97.5% CI, 1.11-1.32]). Compared with patients with prior use of warfarin, patients with prior use of NOACs had a lower risk of in-hospital mortality (ARD, −5.7% [97.5% CI, −7.3% to −4.2%]; AOR, 0.75 [97.5% CI, 0.69 to 0.81]). Conclusions and Relevance Among patients with ICH, prior use of NOACs or warfarin was associated with higher in-hospital mortality compared with no OACs.

### incomplete_rationale

- **Claim 133** (SUPPORT -> SUPPORT): Assembly of invadopodia is triggered by focal generation of phosphatidylinositol-3,4-biphosphate and the activation of the nonreceptor tyrosine kinase Src.
  - Abstract 16280642 *Sequential signals toward podosome formation in NIH-src cells*; gold SUPPORT, predicted SUPPORT; ranks first/final 1/1; p(S/C/N) = 0.98/0.00/0.02
  - Gold rationale: The expression of various phosphoinositide-binding domains revealed that the podosomes in Src-transformed NIH3T3 (NIH-src) cells are enriched with PtdIns(3,4)P2, suggesting an important role of this phosphoinositide in podosome formation. Live-cell imaging analysis revealed that Src-expression stimulated podosome formation at focal adhesions of NIH3T3 cells after PtdIns(3,4)P2 accumulation.
  - Selected: Live-cell imaging analysis revealed that Src-expression stimulated podosome formation at focal adhesions of NIH3T3 cells after PtdIns(3,4)P2 accumulation. These results indicate that augmentation of the N-WASP-Arp2/3 signal was accomplished on the platform of Tks5/FISH-Grb2 complex at focal adhesions, which is stabilized by PtdIns(3,4)P2.

- **Claim 1320** (CONTRADICT -> CONTRADICT): Transplanted human glial progenitor cells are incapable of forming a neural network with host animals' neurons.
  - Abstract 16284655 *Forebrain engraftment by human glial progenitor cells enhances synaptic plasticity and learning in adult mice.*; gold CONTRADICT, predicted CONTRADICT; ranks first/final 1/1; p(S/C/N) = 0.00/0.97/0.03
  - Gold rationale: Long-term potentiation (LTP) was sharply enhanced in the human glial chimeric mice, as was their learning, as assessed by Barnes maze navigation, object-location memory, and both contextual and tone fear conditioning.
  - Selected: The engrafted human glia were gap-junction-coupled to host astroglia, yet retained the size and pleomorphism of hominid astroglia, and propagated Ca2+ signals 3-fold faster than their hosts.

- **Claim 443** (SUPPORT -> SUPPORT): GATA-3 is important for hematopoietic stem cell (HSC) function.
  - Abstract 10165258 *GATA-3 regulates hematopoietic stem cell maintenance and cell-cycle entry.*; gold SUPPORT, predicted SUPPORT; ranks first/final 1/1; p(S/C/N) = 0.96/0.00/0.03
  - Gold rationale: In the present study, we show that Gata3-null mutant mice generate fewer LT-HSCs and that fewer Gata3-null LT-HSCs are in cycle. Furthermore, Gata3 mutant hematopoietic progenitor cells fail to be recruited into an increased cycling state after 5-fluorouracil-induced myelosuppression. Therefore, GATA-3 is required for the maintenance of a normal number of LT-HSCs and for their entry into the cell cycle.
  - Selected: Transcription factor GATA-3 is known to be vital for the development of T cells at multiple stages in the thymus and for Th2 differentiation in the peripheral organs. Although it is well documented that GATA-3 is expressed in HSCs, a role for GATA-3 in any prethymic progenitor cell has not been established. Therefore, GATA-3 is required for the maintenance of a normal number of LT-HSCs and for their entry into the cell cycle.

### spurious_nei_claim

- **Claim 300** (NEI -> SUPPORT): Cytosolic proteins bind to iron-responsive elements on mRNAs coding for DMT1. Cytosolic proteins bind to iron-responsive elements on mRNAs coding for proteins involved in iron uptake.
  - Abstract 16120395 *Multiple RNA surveillance pathways limit aberrant expression of iron uptake mRNAs and prevent iron toxicity in S. cerevisiae.*; gold NEI, predicted SUPPORT; ranks first/final 1/1; p(S/C/N) = 0.99/0.00/0.01
  - Gold rationale: -
  - Selected: We show that many mRNAs encoding iron uptake or iron mobilization proteins are expressed in iron-replete conditions in the absence of the S. cerevisiae RNase III ortholog Rnt1p or of the nuclear exosome component Rrp6p.

- **Claim 213** (NEI -> CONTRADICT): CRP is not predictive of postoperative mortality following Coronary Artery Bypass Graft (CABG) surgery.
  - Abstract 27054878 *Preoperative C-reactive protein predicts long-term mortality and hospital length of stay after primary, nonemergent coronary artery bypass grafting.*; gold NEI, predicted CONTRADICT; ranks first/final 1/1; p(S/C/N) = 0.00/0.98/0.01
  - Gold rationale: -
  - Selected: BACKGROUND Preoperative C-reactive protein (CRP) levels more than 10 mg/l have been shown to be associated with increased morbidity and mortality after cardiac surgery. After proportional hazards adjustment, the 3-10 and > 10 mg/l preoperative CRP groups were associated with long-term, all-cause mortality (hazards ratios [95% CI]: 2.50 [1.22-5.16], P = 0.01 and 2.66 [1.21-5.80], P = 0.02, respectively) and extended hospital length of stay (1.32 [1.07-1.63], P < 0.001 and 1.27 [1.02-1.62], P = 0.001, respectively). CONCLUSION We demonstrate that preoperative CRP levels as low as 3 mg/l are associated with increased long-term mortality and extended hospital length of stay in relatively lower-acuity patients undergoing primary, nonemergent coronary artery bypass graft-only surgery.

- **Claim 132** (NEI -> SUPPORT): Aspirin inhibits the production of PGE2.
  - Abstract 3866315 *Novel Functional Sets of Lipid-Derived Mediators with Antiinflammatory Actions Generated from Omega-3 Fatty Acids via Cyclooxygenase 2–Nonsteroidal Antiinflammatory Drugs and Transcellular Processing*; gold NEI, predicted SUPPORT; ranks first/final 1/1; p(S/C/N) = 0.98/0.00/0.02
  - Gold rationale: -
  - Selected: Aspirin therapy inhibits prostaglandin biosynthesis without directly acting on lipoxygenases, yet via acetylation of cyclooxygenase 2 (COX-2) it leads to bioactive lipoxins (LXs) epimeric at carbon 15 (15-epi-LX, also termed aspirin-triggered LX [ATL]).

### wrong_abstract

- **Claim 598** (CONTRADICT -> CONTRADICT): Incidence rates of cervical cancer have increased due to nationwide screening programs based primarily on cytology to detect uterine cervical cancer.
  - Abstract 46695481 *Human papillomavirus and Papanicolaou tests to screen for cervical cancer.*; gold NEI, predicted CONTRADICT; ranks first/final 3/1; p(S/C/N) = 0.01/0.98/0.01
  - Gold rationale: -
  - Selected: RESULTS At enrollment, the proportion of women in the intervention group who were found to have lesions of grade 2 or 3 cervical intraepithelial neoplasia or cancer was 51% greater (95% confidence interval [CI], 13 to 102) than the proportion of women in the control group who were found to have such lesions. At subsequent screening examinations, the proportion of women in the intervention group who were found to have grade 2 or 3 lesions or cancer was 42% less (95% CI, 4 to 64) and the proportion with grade 3 lesions or cancer was 47% less (95% CI, 2 to 71) than the proportions of control women who were found to have such lesions. CONCLUSIONS The addition of an HPV test to the Pap test to screen women in their mid-30s for cervical cancer reduces the incidence of grade 2 or 3 cervical intraepithelial neoplasia or cancer detected by subsequent screening examinations.

- **Claim 185** (CONTRADICT -> CONTRADICT): Breast cancer development is determined exclusively by genetic factors.
  - Abstract 21874312 *Risk for breast cancer development determined by mammographic parenchymal pattern.*; gold NEI, predicted CONTRADICT; ranks first/final 5/1; p(S/C/N) = 0.00/0.98/0.02
  - Gold rationale: -
  - Selected: A classification of risk for developing breast cancer has been devised based solely on the appearance of the breast parenchyma by mammography.

- **Claim 873** (CONTRADICT -> CONTRADICT): Obesity is determined solely by environmental factors.
  - Abstract 4345757 *Obesity as a medical problem.*; gold NEI, predicted CONTRADICT; ranks first/final 2/1; p(S/C/N) = 0.00/0.98/0.02
  - Gold rationale: -
  - Selected: Obesity is defined by a body-mass index (weight divided by square of the height) of 30 kg m(-2) or greater, but this does not take into account the morbidity and mortality associated with more modest degrees of overweight, nor the detrimental effect of intra-abdominal fat. The global epidemic of obesity results from a combination of genetic susceptibility, increased availability of high-energy foods and decreased requirement for physical activity in modern society.
