Trust-Region Diffusion Policies for Massively Parallel On-Policy RL
|     |     |     | HuyLe12 | OnurCelik*2 |     | DenisBlessing*2 | TaiHoang*2 |     |     |     |
| --- | --- | --- | ------- | ----------- | --- | --------------- | ---------- | --- | --- | --- |
ClaasAVoelcker3 AxelBrunnbauer4 FelixRichter1 MichaelVolpp1 GerhardNeumann2
Abstract wheredatafromthetargetdistributionisavailable,e.g.,im-
agegeneration(Hoetal.,2022;Sahariaetal.,2022;Rom-
Reinforcementlearningwithmassivelyparallel
simulations has become a standard framework bach et al., 2022) or imitation learning (Chi et al., 2023;
6202 nuJ 31  ]GL.sc[  1v06251.6062:viXra Zhou et al., 2024; Carvalho et al., 2025). More recently,
fordevelopingrobust,deployablepolicies;how-
theirstrongrepresentationalpropertieshavebeenexplored
ever,mostexistingapproachesstillrelyonsim-
inreinforcementlearning(RL)(Celiketal.,2025;Leetal.,
| pleGaussianpolicyparameterizations. |     |     |     | Diffusion |     |     |     |     |     |     |
| ----------------------------------- | --- | --- | --- | --------- | --- | --- | --- | --- | --- | --- |
2025;Wangetal.,2024;2023;Dingetal.,2024;Renetal.,
| models | provide |     | a more expressive | policy | class |     |     |     |     |     |
| ------ | ------- | --- | ----------------- | ------ | ----- | --- | --- | --- | --- | --- |
andhaveshownstrongperformanceonchalleng- 2024),wherethepolicyisrepresentedbyadiffusionmodel
andistrainedfromscratch.Here,generatinganactioncondi-
| ing | control | problems, | yet | most diffusion-based |     |     |     |     |     |     |
| --- | ------- | --------- | --- | -------------------- | --- | --- | --- | --- | --- | --- |
tionedonanobservationrequiresfirstrunningthediffusion
RLmethodsaredesignedforofflineoroff-policy
|           |                                  |     |     |     |     | process. Theactionafterthelastdiffusiontimestepisthen |     |     |     |     |
| --------- | -------------------------------- | --- | --- | --- | --- | ----------------------------------------------------- | --- | --- | --- | --- |
| training. | Inthiswork,weaskwhetherdiffusion |     |     |     |     |                                                       |     |     |     |     |
executedintheenvironment(Wangetal.,2023;Renetal.,
policiescanbetrainedeffectivelyinthemassively
parallel, on-policy regime. To this end, we in- 2024;Celiketal.,2025;Leetal.,2025). Diffusion-based
policieshavebeenprimarilyintegratedintooff-policyRL
troduceTrust-regionDiffusionPolicies(TruDi),
|     |     |     |     |     |     | settingstoleveragetheframework’sdataefficiency. |     |     |     | Thisap- |
| --- | --- | --- | --- | --- | --- | ----------------------------------------------- | --- | --- | --- | ------- |
whichenablesdiffusionpoliciesforon-policyRL
proachhasyieldedremarkableresultswithstate-of-the-art
| withmassivelyparallelsimulations. |     |     |     | Thissetting |     |     |     |     |     |     |
| --------------------------------- | --- | --- | --- | ----------- | --- | --- | --- | --- | --- | --- |
performanceonawiderangeofbenchmarks.
| isparticularly |         | challengingbecause |         | thedatadis-     |      |     |     |     |     |     |
| -------------- | ------- | ------------------ | ------- | --------------- | ---- | --- | --- | --- | --- | --- |
| tribution      | changes |                    | quickly | across updates, | mak- |     |     |     |     |     |
Recentadvancesinhighlyparallelizedsimulators(Mittal
ingstabletrainingwithcomplexpoliciesdifficult. etal.,2025;Zakkaetal.,2025;Taoetal.,2025;Hoangetal.,
TruDiaddressesthisbyintegratingatrust-region
2026)ledtoasignificantaccelerationofRLtrainingand
optimizationruletoenforceaKL-divergencecon-
toimpressivesim-to-realtransfercapabilitiesusingGaus-
straintovertheentirediffusiontrajectory. Empiri- sianpolicyrepresentations(Rudinetal.,2022;Zakkaetal.,
cally,weevaluateTruDionadiversesetof4mas-
2025;Kumaretal.,2021;Heetal.,2025)inon-policyRL.
sivelyparallelRLbenchmarkscomprisingatotal Despitethisbreakthrough,trainingdiffusion-basedpolicies
of73tasks.Acrossthesetasks,TruDiconsistently fromscratchusingon-policyRLhasnotbeenresearched
outperformsorison-parwithstrongbaselineson
|     |     |     |     |     |     | in the literature | due to | two main | reasons. | First, training |
| --- | --- | --- | --- | --- | --- | ----------------- | ------ | -------- | -------- | --------------- |
standardtasksandachievescleargainsonmore diffusion-based policies is generally more expensive, be-
challenginghumanoidcontroltasks,establishing
|     |     |     |     |     |     | cause several | diffusion | steps | are necessary | to generate a |
| --- | --- | --- | --- | --- | --- | ------------- | --------- | ----- | ------------- | ------------- |
astrongnewbaselineformassivelyparallelon- single action, and second, essential statistics such as the
policyRL. likelihoods are not easily tractable for diffusion models
|     |     |     |     |     |     | (Zhou et | al., 2024). | The latter | is particularly | important |
| --- | --- | --- | --- | --- | --- | -------- | ----------- | ---------- | --------------- | --------- |
becausetrust-regionconstraintshaveprovenessentialinon-
1.Introduction
policyRLmethodstoavoidprematureconvergence(Peters
|           |        |     |               |                |         | et al., 2010a; | Schulman | et al., | 2015; 2017; | Abdolmaleki |
| --------- | ------ | --- | ------------- | -------------- | ------- | -------------- | -------- | ------- | ----------- | ----------- |
| Diffusion | models | (Ho | et al., 2020; | Sohl-Dickstein | et al., |                |          |         |             |             |
etal.,2015;Hoangetal.,2025),buttheyrequireevaluating
| 2015; Song | et  | al., 2021) | have | shown remarkable | results |                           |     |                               |     |     |
| ---------- | --- | ---------- | ---- | ---------------- | ------- | ------------------------- | --- | ----------------------------- | --- | --- |
|            |     |            |      |                  |         | theseessentialstatistics. |     | Moreover,recentworks(Voelcker |     |     |
inhigh-dimensionalgenerativetasks,notablyindomains
etal.,2025)havedemonstratedthatexplicitlylearningaQ-
| *Equal |     |     | 1Bosch |     |     |     |     |     |     |     |
| ------ | --- | --- | ------ | --- | --- | --- | --- | --- | --- | --- |
contribution Center for Artificial Intelli- functioninthetrustregion-constrainedmaximumentropy
gence2AutonomousLearningRobots,KIT3UniversityofTexas
objectiveadditionallyimprovesperformanceinon-policy
4TU
at Austin Wien. Correspondence to: Huy Le <bao- RL and significantly outperforms PPO (Schulman et al.,
huy.le@de.bosch.com>.
|     |     |     |     |     |     | 2017), which | is the common |     | choice among | practitioners. |
| --- | --- | --- | --- | --- | --- | ------------ | ------------- | --- | ------------ | -------------- |
Proceedingsofthe43rd LearningthisQ-functionadditionallyprovidesgradientin-
InternationalConferenceonMachine
formationforupdatingthepolicy,whichiscommonlyused
Learning,Seoul,SouthKorea.PMLR306,2026.Copyright2026
bytheauthor(s).
1

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
indiffusion-basedinferencemethods(Berneretal.,2022; 2026)hasshiftedthecomputationalbottleneckfromdata
Vargasetal.,2023;Richter&Berner,2024;Nuskenetal., generationtopolicylearning. Toleveragethisthroughput,
2024). These insights motivate the question of whether researchinitiallyfocusedonscalingoff-policyalgorithms:
we can leverage the strong representational capacities of pioneeringeffortslikeParallelQ-Learning(Lietal.,2023)
diffusionmodelsinthetrust-regionconstrainedmaximum decoupledactorandlearnerprocesses,whilerecentstate-
entropyon-policyRLsetting. of-the-artmethodssuchasFastTD3(Seoetal.,2025b)and
FastSAC(Seoetal.,2025a)utilizelarge-batchupdateswith
ThispaperaimstoanswerthisquestionbyproposingTrust-
|                                 |     |     |                     |     |     | on-GPUreplaybufferstominimizetraininglatency. |     |     |     |     | How- |
| ------------------------------- | --- | --- | ------------------- | --- | --- | --------------------------------------------- | --- | --- | --- | --- | ---- |
| regionDiffusionPolicies(TruDi). |     |     | Webuildupontheprob- |     |     |                                               |     |     |     |     |      |
ever,despitetheirspeed,theseoff-policyapproachesincur
| abilistic inference | perspective | on  | maximum | entropy | RL  |     |     |     |     |     |     |
| ------------------- | ----------- | --- | ------- | ------- | --- | --- | --- | --- | --- | --- | --- |
significantmemoryoverheads,asmaintaininglargebuffers
(Toussaint,2009;Ziebartetal.,2008;Haarnojaetal.,2017;
inmemoryconstrainsthecapacityforparallelenvironments
Levine,2018)andadoptthetractablelowerboundfordif-
|     |     |     |     |     |     | andlargenetworkarchitectures. |     |     | Thishasrenewedinterest |     |     |
| --- | --- | --- | --- | --- | --- | ----------------------------- | --- | --- | ---------------------- | --- | --- |
fusionpoliciesonthisobjectiveasproposedbyCeliketal.
inon-policymethods,whichminimizememoryfootprintby
(2025). WhileCeliketal.(2025)appliedthisformulationto
|     |     |     |     |     |     | consumingdataimmediately. |     |     | Thislineagespansfromcon- |     |     |
| --- | --- | --- | --- | --- | --- | ------------------------- | --- | --- | ------------------------ | --- | --- |
off-policylearning,inon-policyRL,trust-regionconstraints
strainedoptimizationformulationslikeREPS(Petersetal.,
havebeenwellestablishedforstabletraining(Petersetal.,
2010a)andMORE(Abdolmalekietal.,2015)toscalable
| 2010b;Schulmanetal.,2015;2017). |     |     | However,thesetrust- |     |     |     |     |     |     |     |     |
| ------------------------------- | --- | --- | ------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
deepRLapproximationslikePPO(Schulmanetal.,2017)
regionsarenon-trivialtoenforcefordiffusionpoliciesdue
|     |     |     |     |     |     | and differentiable |     | projection | layers (Otto | et al., | 2021; Li |
| --- | --- | --- | --- | --- | --- | ------------------ | --- | ---------- | ------------ | ------- | -------- |
totheirintractablemarginallikelihoods(Zhouetal.,2024).
|     |     |     |     |     |     | etal.,2024a). | Buildingonthesefoundations,REPPO(Voel- |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ------------- | -------------------------------------- | --- | --- | --- | --- |
Toaddressthis,wederiveatractableupperboundonthe
|     |     |     |     |     |     | cker et al., | 2025) | demonstrated | that rigorously |     | enforcing |
| --- | --- | --- | --- | --- | --- | ------------ | ----- | ------------ | --------------- | --- | --------- |
marginalKullback-Leibler(KL)divergencebyconstraining
trust-regionconstraintsviadualascentallowson-policyRL
thedivergencebetweentheentirediffusiontrajectoriesof
tomatchoff-policysampleefficiencywithouttheassociated
| thecurrentandbehaviorpolicies. |          |         | Constrainingthisupper |          |       |                    |     |                                 |     |     |     |
| ------------------------------ | -------- | ------- | --------------------- | -------- | ----- | ------------------ | --- | ------------------------------- | --- | --- | --- |
|                                |          |         |                       |          |       | memorybottlenecks. |     | Whilethisprimal-dualframeworkis |     |     |     |
| bound effectively              | enforces | a trust | region                | over the | whole |                    |     |                                 |     |     |     |
straightforwardforGaussianpolicieswithexactactionlike-
generationprocess,ensuringthestabilityrequiredformas-
lihoods,applyingittodiffusionpoliciesisfundamentally
| sivelyparallelon-policylearning. |             |           | Theresultingalgorithm |        |         |              |          |             |            |       |       |
| -------------------------------- | ----------- | --------- | --------------------- | ------ | ------- | ------------ | -------- | ----------- | ---------- | ----- | ----- |
|                                  |             |           |                       |        |         | bottlenecked | by their | intractable | marginals. | TruDi | over- |
| is a trust-region                | constrained | on-policy | RL                    | method | that is |              |          |             |            |       |       |
comesthisbarrierbyintroducinganoveltrajectory-level
sample-efficientandrequiresonlymarginallylongerwall-
trustregion,successfullyenablinghighlyexpressive,mul-
| clocktrainingtimecomparedtoGaussiancounterparts. |     |     |     |     | Ad- |     |     |     |     |     |     |
| ------------------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
timodaldiffusionpoliciesformassivelyparallelon-policy
ditionally,wedemonstratehowtoleveragetheprobability
RL.Synthesizingthesedirections,REPPO(Voelckeretal.,
flowODE(Songetal.,2021)togeneratehigh-returnactions
2025)stabilizespathwisepolicygradientsviaprimal-dual
withahigherlikelihoodcomparedtothoseobtainedusing
trust-regionupdates,allowingon-policyRLtomatchoff-
theSDEandotherevaluationtechniquesindiffusion-based
policysampleefficiencywithoutthememorybottlenecks.
policies.
WhilethisframeworkisrestrictedtoGaussianpoliciesdue
Tosummarize,ourcontributionsarethreefold: (i)weintro- totheneedfortractableactionlikelihoods,TruDiovercomes
duceaprincipledframeworkfortrainingdiffusionpolicies thisbottleneckbyintroducinganoveltrajectory-leveltrust
in the on-policy, massively parallel RL setting by enforc- region,enablingexpressivediffusionpoliciesformassively
ing a trust-region constraint over the full diffusion trajec- parallelon-policyRL.
tory;(ii)weprovideacomprehensiveempiricalevaluation
|     |     |     |     |     |     | Diffusion-based | policies |     | in RL. Early | research | on diffu- |
| --- | --- | --- | --- | --- | --- | --------------- | -------- | --- | ------------ | -------- | --------- |
acrossstandardcontinuous-controlandlarge-scalerobotic
sionmodelsinreinforcementlearningprimarilyfocusedon
benchmarks,showingthatourmethodiscompetitivewith
theofflinesetting(Wangetal.,2023;Janneretal.,2022;
strongGaussianon-policybaselinesonstandardtaskswhile
|     |     |     |     |     |     | Chenetal.,2023). |     | Theseworksutilizeddiffusionmodels |     |     |     |
| --- | --- | --- | --- | --- | --- | ---------------- | --- | --------------------------------- | --- | --- | --- |
deliveringcleargainsonchallenginghigh-dimensionalhu-
|                 |           |            |          |          |     | either as | high-fidelity | trajectory | generators | (Janner | et al., |
| --------------- | --------- | ---------- | -------- | -------- | --- | --------- | ------------- | ---------- | ---------- | ------- | ------- |
| manoid control; | and (iii) | we present | detailed | analyses | of  |           |               |            |            |         |         |
2022)orasexpressivepolicypriorstoregularizebehavior
keydesignchoices,includingtheeffectofthetrust-region
instaticdatasets(Hansen-Estruchetal.,2023;Kangetal.,
threshold,differentsamplingstrategiesforthepolicyeval-
2023;Luetal.,2023;Maoetal.,2024;Fangetal.,2025).
uation(e.g.,SDE/ODE/best-of-K),andmultimodalityon
|     |     |     |     |     |     | The success | of these | methods | catalyzed | the development |     |
| --- | --- | --- | --- | --- | --- | ----------- | -------- | ------- | --------- | --------------- | --- |
symmetrictasks,highlightingwhichcomponentsaremost
|     |     |     |     |     |     | of online | diffusion-based |     | RL. Initial approaches, |     | such as |
| --- | --- | --- | --- | --- | --- | --------- | --------------- | --- | ----------------------- | --- | ------- |
importantforstableandeffectivetraining.
DIPO(Yangetal.,2023)anditsmultimodalextension(Li
etal.,2024b),employedbehaviorcloningupdateswithQ-
2.RelatedWork
|                    |     |            |                    |     |     | function     | guidance                              | but relied | on intrinsic | stochasticity | for |
| ------------------ | --- | ---------- | ------------------ | --- | --- | ------------ | ------------------------------------- | ---------- | ------------ | ------------- | --- |
|                    |     |            |                    |     |     | exploration. | SubsequentmethodslikeQSM(Psenkaetal., |            |              |               |     |
| Massively Parallel | RL. | The advent | of GPU-accelerated |     |     |              |                                       |            |              |               |     |
2024)andQVPO(Dingetal.,2024)streamlinedoptimiza-
simulators(Mittaletal.,2025;Taoetal.,2025;Hoangetal.,
2

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
tionbymatchingscoresorweightingdiffusionlosseswith densityoftransitioningtothestates isdenotedbyp :
t+1
Q-values. However,thesemethodsoftendisregardedpol- S×S×A→R+. Wefollowpriorwork(Haarnojaetal.,
icyentropy,necessitatingad-hocexplorationheuristicslike 2018a) and overload the notation for the state and state-
Gaussiannoiseinjection(Psenkaetal.,2024)oruniform action distributions induced by the policy by referring to
sampling(Dingetal.,2024). DACER(Wangetal.,2024) bothdistributionsasρ .
π
attemptedtoaddressthiswithanentropyregulatorbutrelied
|                                     |     |     |     |            |     | MaximumEntropyReinforcementLearning. |     |     |     |     |     |     | Tocon- |
| ----------------------------------- | --- | --- | --- | ---------- | --- | ------------------------------------ | --- | --- | --- | --- | --- | --- | ------ |
| onapproximateGaussianMixtureModels. |     |     |     | DIME(Celik |     |                                      |     |     |     |     |     |     |        |
troltheexploration-exploitationtradeoff,maximumentropy
etal.,2025)introducesdiffusionmodelsintotheMaximum
|                                                       |                   |                |         |          |             | RL                                      | (MaxEnt     | RL)     | (Ziebart                        | et al.,  | 2008; Toussaint, |           | 2009;     |
| ----------------------------------------------------- | ----------------- | -------------- | ------- | -------- | ----------- | --------------------------------------- | ----------- | ------- | ------------------------------- | -------- | ---------------- | --------- | --------- |
| Entropy                                               | RL framework      | for continuous |         | control. | In paral-   |                                         |             |         |                                 |          |                  |           |           |
|                                                       |                   |                |         |          |             | Haarnoja                                |             | et al., | 2017)                           | augments | the reward       | in        | each time |
| lel, HyDo                                             | (Le et al., 2025) | leveraged      |         | maximum  | entropy     |                                         |             |         |                                 |          |                  |           |           |
|                                                       |                   |                |         |          |             | stepwiththeentropyofthecurrentpolicyH(π |             |         |                                 |          |                  | θ (a|s))= |           |
| formulationforhybridactionspacesinmanipulationtasks.  |                   |                |         |          |             |                                         | (cid:82)    |         |                                 |          |                  |           |           |
|                                                       |                   |                |         |          |             | −                                       | π (a|s)logπ |         | (a|s)da,resultingintheobjective |          |                  |           |           |
| However,despitetheirtheoreticalrigor,thesemethodsgen- |                   |                |         |          |             |                                         | θ           |         | θ                               |          |                  |           |           |
|                                                       | off-policy        |                |         |          |             |                                         |             |         | ∞                               |          |                  |           |           |
| erally operate                                        | in the            |                | regime. | Their    | reliance on |                                         |             |         | (cid:88)                        |          |                  |           |           |
|                                                       |                   |                |         |          |             |                                         | J(π         | )=      | γtE                             | [r +αH(π | (a               | |s ))],   | (1)       |
largeexperiencereplaybufferscreatessubstantialmemory θ ρπ t θ t t
| bottlenecks, | making it | difficult | to scale | to the | massively |     |     |         | t=0 |     |     |     |     |
| ------------ | --------- | --------- | -------- | ------ | --------- | --- | --- | ------- | --- | --- | --- | --- | --- |
|              |           |           |          |        |           |     | α   | ∈ [0,∞) |     |     |     |     |     |
parallelsimulationenvironmentsrequiredformodernrobot where is a entropy scaling factor. Note that
≜
learning(Seoetal.,2025b;a). wedenotetherewardattimesteptasr r(s ,a ). We
|     |     |     |     |     |     |     |     |     |     |     | t   | t   | t   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
similarlydefinetheentropy-augmentedQ-functionunder
Toovercomethesescalabilitybottlenecks,arecentwaveof
|                                           |     |     |     |     |           | thecurrentpolicyπ |     |     | θ as |     |     |     |     |
| ----------------------------------------- | --- | --- | --- | --- | --------- | ----------------- | --- | --- | ---- | --- | --- | --- | --- |
| workshasshiftedtowardtheon-policysetting. |     |     |     |     | Onelineof |                   |     |     |      |     |     |     |     |
research retains the diffusion formulation, adapting trust- ∞ (cid:20)
|     |     |     |     |     |     |     | Qπθ(s |            | (cid:88) | γlE |       |     |     |
| --- | --- | --- | --- | --- | --- | --- | ----- | ---------- | -------- | --- | ----- | --- | --- |
|     |     |     |     |     |     |     |       | t ,a t )=r | t +      | ρπ  | r t+l |     |     |
regionormirrordescentmethodstohandlestochasticchains.
| Forinstance,DPPO(Renetal.,2024)fine-tunesdiffusion |     |     |     |     |     |     |     |     | l=1 |     |     |     | (2) |
| -------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
(cid:21)
|     |     |     |     |     |     |     |     |     |     |     | (cid:0) |     | (cid:1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------- | --- | ------- |
policies using PPO, while GenPO (Ding et al., 2025) ap- +αH π (a |s ) .
|     |     |     |     |     |     |     |     |     |     |     | θ t+l | t+l |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ----- | --- | --- |
proximateslikelihoodstoenablelearningfromscratch.This
directionhasalsoextendedtodiscretecombinatorialspaces,
Inthecontextofpolicyiteration,thepolicyimprovement
where Ma et al. (2025) utilized Policy Mirror Descent to stepcanbeformulatedasanapproximateinferenceprob-
optimize discrete diffusion policies. A parallel direction lem (Haarnoja et al., 2017). Given the Q-function of the
leveragesflowmatchingtobypasstheintractabilityofdiffu- previouspolicyπ ,weseektofindanewpolicyπ that
|     |     |     |     |     |     |     |     |     | old |     |     |     | θ   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
sionlikelihoods,asseeninFPO(McAllisteretal.,2025), minimizestheKLdivergencetotheBoltzmanndistribution
| FlowRL(Lvetal.,2025),andReinFlow(Zhangetal.,2026). |     |     |     |     |     | inducedbyQπold: |     |     |     |     |     |     |     |
| -------------------------------------------------- | --- | --- | --- | --- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- |
H o w e v e r , s ta n d a r d fl o w - b a se d m e t h o d s o f t e n la c k e x p l ic i t (cid:18) (cid:19)
|     |     |     |     |     |     |     |     |     |     | exp(Qπold(s |     | ,a )/α) |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ----------- | --- | ------- | --- |
en tr o p y r e g u la r i z a tio n , a n d c o nc ur r e n t d if f u s i on a p p ro a c h e s L(π )=D π (a |s )|| t t ,
|     |     |     |     |     |     |     | θ   | KL  | θ   | t t | Zπold(s |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------- | --- | --- |
t )
likeDPPO(Renetal.,2024)andGenPO(Dingetal.,2025)
(3)
| rely on | heuristic per-step | clipping | or  | complex | invertible |     |     |     |     |     |     |     |     |
| ------- | ------------------ | -------- | --- | ------- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
mappings. TruDiderivesaprincipledtrust-regionformula- Zπold(s (cid:82) exp(Qπold(s
|     |     |     |     |     |     | where |     | t   | ) = |     | t ,a t )/α)da | is  | the parti- |
| --- | --- | --- | --- | --- | --- | ----- | --- | --- | --- | --- | ------------- | --- | ---------- |
tionoverthefulldiffusiontrajectorywithintheMaximum tionfunction. MinimizingthisKLdivergenceprojectsthe
EntropyRLframework,utilizingatractabletrajectory-level parametric policy π onto the target Boltzmann distribu-
θ
KL bound to enable stable, Q-based pathwise policy up- tion,therebyguaranteeinganimprovementintheMaxEnt
| dates. |     |     |     |     |     | objectiveinEq.1. |     |           |     |         |             |     |            |
| ------ | --- | --- | --- | --- | --- | ---------------- | --- | --------- | --- | ------- | ----------- | --- | ---------- |
|        |     |     |     |     |     | Denoising        |     | Diffusion |     | Policy. | We consider |     | the state- |
3.Preliminaries
conditionedvariancepreserving(VP)stochasticdifferential
Notation. WeconsideraMarkovdecisionprocessdefined equation(SDE)inwhichtheforwardornoisingprocessis
|                      |          |                          |     |         |            | givenbyanOrnstein-Uhlenbeck(OU)process(Sa¨rkka¨ |     |     |     |     |     |     | &   |
| -------------------- | -------- | ------------------------ | --- | ------- | ---------- | ----------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
| bythetuple(S,A,r,p,ρ |          | ,γ),whereweaimtooptimize |     |         |            |                                                 |     |     |     |     |     |     |     |
|                      |          | π                        |     |         |            | Solin,2019)definedbytheSDE                      |     |     |     |     |     |     |     |
| a probabilistic      | policy π | : S ×A                   | →   | R+ that | is defined |                                                 |     |     |     |     |     |     |     |
θ
(cid:112)
in continuous state and action spaces denoted by S and daτ =−βτaτdτ +η 2βτdBτ, a0 ∼⃗π0(·|s), (4)
| A, respectively, | and is | parameterized |     | with parameters | θ.  |     |     |     |     |     |     |     |     |
| ---------------- | ------ | ------------- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
TheobjectivefunctionJ(π )isdefinedasthediscounted withBrownianmotion(Bτ)τ∈[0,T],diffusioncoefficientβ :
θ
[0,T]→R+andthepriordistribution’sstandarddeviation
| sumofexpectedfuturerewards,whereγ |     |     |     | ∈ [0,1)denotes |     |     |     |     |     |     |     |     |     |
| --------------------------------- | --- | --- | --- | -------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
η.1
the discount factor, and r : S × A → [r ,r ] is a Givenastates,theforwardprocessstartsfromatarget
|     |     |     |     | min | max |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
bounded reward function. In state s t ∈ S at time step 1Notethatwedeviatefromthestandardnotationanddenote
| t, theagenttransitionstostates |     |     | ∈   | S byexecutingan |     |     |     |     |     |     |     |     |     |
| ------------------------------ | --- | --- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
t+1 the diffusion time parameter by superscript τ here, in order to
| actiona | thatissampledfromthepolicyπ |     |     | .Theprobability |     |     |     |     |     |     |     |     |     |
| ------- | --------------------------- | --- | --- | --------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
t θ distinguish from the MDP time step which we denoted by the
subscriptt.
3

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
policya0 ∼⃗π0(·|s)atτ =0andcontinuouslyaddsnoise, constraint that the KL divergence between the old policy
such that (for large enough T) the marginal distribution π0 ⃗ = π0 ⃗ andthecurrentpolicy π0isboundedbyϵ∈R+. ⃗
|     |     |     |     |     |     |     | old | θold |     |     | θ   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | --- | --- | --- | --- |
definedbytheSDEisgivenby⃗πT(·|s)≈N(0,η2I).
|     |     |     |     |     |     |     | BoththeobjectiveinEq. |     |     | 8andtheconstraintinEq. |     |     | 9re- |
| --- | --- | --- | --- | --- | --- | --- | --------------------- | --- | --- | ---------------------- | --- | --- | ---- |
quirecalculatingthelikelihoodofthemarginaldistribution
Thebackward(orgenerative)processcorrespondingtothe
π0(a |s ),whichishardtocalculatefordiffusionmodels
θ t t
SDEinEq.4isgivenby
(Zhouetal.,2024).
| daτ |     | (cid:0) −βτaτ | −2η2βτ∇ |     | log⃗πτ(aτ | (cid:1) |     |     |     |     |     |     |     |
| --- | --- | ------------- | ------- | --- | --------- | ------- | --- | --- | --- | --- | --- | --- | --- |
= a |s) dτ Toguidethereader,webrieflyoutlinethemainstepsofthis
(5)
(cid:112)
|     |     |     |     |     | +η  | 2βτdBτ, | section. | Wefirstinterpretthedenoisingprocess(Eq.7)asa |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ------- | -------- | -------------------------------------------- | --- | --- | --- | --- | --- |
latent-variablemodel(Luo,2022;Hoetal.,2020),which
| whichstartsfromGaussiannoiseatτ |     |     |     |     | = T | andgradually |        |             |       |       |        |            |       |
| ------------------------------- | --- | --- | --- | --- | --- | ------------ | ------ | ----------- | ----- | ----- | ------ | ---------- | ----- |
|                                 |     |     |     |     |     |              | yields | a tractable | lower | bound | on the | objective. | Based |
transformsitintosamplesfromthetargetactiondistribu-
|     |     |     |     |     |     |     | on this | view, | we derive | a tractable |     | upper bound | for the |
| --- | --- | --- | --- | --- | --- | --- | ------- | ----- | --------- | ----------- | --- | ----------- | ------- |
logpτ(aτ
tion at τ = 0. In practice, the score ∇ a | s) is KL constraint in Eq. 9 and use it to formulate our final
unknownandapproximatedbyaneuralnetworkfτ(aτ,s).
|     |     |     |     |     |     | θ   | optimizationproblem. |     |     | Wethendescribetheresultingpolicy |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | -------------------- | --- | --- | -------------------------------- | --- | --- | --- |
Aftertraining,simulatingthereverseprocessyieldsasam- updateandparameterlearningprocedureforTruDi. Finally,
| plea0,whichweexecuteastheactiona∼π |     |     |     |     |     | (·|s). |                                                  |     |     |     |     |     |     |
| ---------------------------------- | --- | --- | --- | --- | --- | ------ | ------------------------------------------------ | --- | --- | --- | --- | --- | --- |
|                                    |     |     |     |     |     | θ      | weintroduceadeterministicevaluationschemebasedon |     |     |     |     |     |     |
DiscretizingtheDiffusionPolicy. Thediscretizationim- theprobability-flowordinarydifferentialequation(ODE)
associatedwiththediffusionpolicy.
pliesGaussiantransitionkernelsbetweensuccessivediffu-
| sion steps, | and | the | corresponding |     | trajectory | distributions |     |     |     |     |     |     |     |
| ----------- | --- | --- | ------------- | --- | ---------- | ------------- | --- | --- | --- | --- | --- | --- | --- |
4.1.DiffusionPoliciesasLatentVariableModelsin
factorizeas
MaxEntRL
N−1
(cid:89)
⃗π0:N(a0:N |s)=⃗π0(a0 |s) ⃗πn+1|n(an+1 |an,s), ThediscretizedprocessesinEq.6andEq.7motivateview-
|           |      |     |       | n=0      |             |         | ingdiffusionpoliciesaslatentvariablemodels(Luo,2022) |         |      |             |                            |           |      |
| --------- | ---- | --- | ----- | -------- | ----------- | ------- | ---------------------------------------------------- | ------- | ---- | ----------- | -------------------------- | --------- | ---- |
|           |      |     |       |          |             | (6)     | inwhichthefinalactiona0                              |         |      |             | ofthediffusionprocessisthe |           |      |
|           |      |     |       | N        |             |         | resultofsamplingfromthemarginalpolicy                |         |      |             |                            |           |      |
| π0:N(a0:N |      |     | πN(aN | (cid:89) | πn−1|n(an−1 | |an,s), |                                                      |         |      |             |                            |           |      |
| ⃗         | |s)= |     | ⃗     | |s)      | ⃗           |         |                                                      |         |      | (cid:90)    |                            |           |      |
| θ         |      |     |       |          | θ           |         |                                                      |         |      |             |                            |           |      |
|           |      |     |       | n=1      |             |         |                                                      | π0(a0 ⃗ | |s)= | π0:N(a0:N ⃗ |                            | |s)da1:N, | (10) |
|           |      |     |       |          |             |         |                                                      | θ       |      | θ           |                            |           |      |
(7)
|     |     |     |     |     |     |     | wherea1:N | areconsideredlatentvariables. |     |     |     | Evaluatingthe |     |
| --- | --- | --- | --- | --- | --- | --- | --------- | ----------------------------- | --- | --- | --- | ------------- | --- |
πN(·|s)denotesthe(fixed)Gaussianprioratdiffu- ⃗
| where |     |     |     |     |     |     | likelihoodinEq.10isnotstraightforward,whichrenders |     |     |     |     |     |     |
| ----- | --- | --- | --- | --- | --- | --- | -------------------------------------------------- | --- | --- | --- | --- | --- | --- |
sionstepN.Theexecutedactiondistributionisthemarginal
thecommonlyusedapproximateinferencescheme(Eq.3)
| ofthereversechain,π |     |     | (a  | | s) ≡ | π0(a0 ⃗ | s),obtainedby |     |             |     |         |                |     |                     |     |
| ------------------- | --- | --- | --- | ------ | ----------------------- | --- | ----------- | --- | ------- | -------------- | --- | ------------------- | --- |
|                     |     |     | θ   |        | θ                       |     | for maximum |     | entropy | RL intractable |     | for diffusion-based |     |
integratingoutthelatenttrajectorya1:N.
Thesetractable
policies. However,wecanobtainatractableupperbound
trajectoryfactorizationswillbecentralinthenextsection,
byapplyingthedataprocessinginequality(Cover,1999)
| where | we derive | tractable |     | bounds | for MaxEnt | policy im- |     |          |     |     |          |     |     |
| ----- | --------- | --------- | --- | ------ | ---------- | ---------- | --- | -------- | --- | --- | -------- | --- | --- |
|       |           |           |     |        |            |            |     | (cid:18) |     |     | (cid:19) |     |     |
provement and trust-region constraints in joint trajectory π0(a0 |s)||⃗π0(a0|s)
D ⃗
| space.                          |     |     |     |     |     |     | KL  | θ   |     |         |                      |     |         |
| ------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------- | -------------------- | --- | ------- |
|                                 |     |     |     |     |     |     |     |     |     | (cid:0) |                      |     | (cid:1) |
|                                 |     |     |     |     |     |     |     |     | ≤D  | π       | ⃗ (a0:N |s)||⃗π(a0:N |     | |s) ,   |
|                                 |     |     |     |     |     |     |     |     |     | KL      | θ                    |     |         |
| 4.Trust-regionDiffusionPolicies |     |     |     |     |     |     |     |     |     |         |                      |     | (11)    |
π(s,a0)/α ⃗
Acommonapproachforpreventingprematureconvergence where ⃗π0(a0|s) = expQ ϕ . Instead of matching
π(s) ⃗
| andstabilizingthetraininginon-policyreinforcementlearn- |     |     |     |     |     |     |            |           |     | Z    |                     |     |            |
| ------------------------------------------------------- | --- | --- | --- | --- | --- | --- | ---------- | --------- | --- | ---- | ------------------- | --- | ---------- |
|                                                         |     |     |     |     |     |     | the action | marginals |     | (LHS | of the inequality), |     | this upper |
ing is employing a trust region on the policy π θ (Peters boundprovidesanobjectivetomatchthedenoising(Eq. 6)
etal.,2010b;Schulmanetal.,2015;Ottoetal.,2021;Voel-
|     |     |     |     |     |     |     | withthenoisingprocess(Eq. |     |     |     | 7). Inotherwords,aligning |     |     |
| --- | --- | --- | --- | --- | --- | --- | ------------------------- | --- | --- | --- | ------------------------- | --- | --- |
ckeretal.,2025),leadingtotheconstrainedoptimization
|     |     |     |     |     |     |     | thedenoisingprocess |     |     | π ⃗ (a0:N|s)withthenoisingprocess |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ------------------- | --- | --- | --------------------------------- | --- | --- | --- |
θ
| problem |          |     |           |     |     |           | ⃗π(a0:N|s)minimizestheapproximateinferenceobjective |        |            |     |             |     |            |
| ------- | -------- | --- | --------- | --- | --- | --------- | --------------------------------------------------- | ------ | ---------- | --- | ----------- | --- | ---------- |
|         | ∞        |     |           |     |     |           | and hence                                           | allows | maximizing |     | the maximum |     | entropy RL |
|         | (cid:88) |     | (cid:104) |     |     | (cid:105) |                                                     |        |            |     |             |     |            |
max γtE r +αH( π0(a0 ⃗ |s )) (8) objectiveinEq. 8. (Celiketal.,2025;Berneretal.,2022;
|     |     | ρπ  | t   |     | θ t t |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- |
θ
|     | t=0 |     |     |     |     |     | Nuskenetal.,2024)demonstratedthattheupperboundin |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ------------------------------------------------ | --- | --- | --- | --- | --- | --- |
(cid:104) (cid:16) π0 π0(a0 (cid:17)(cid:105) Eq.11 leads to the lower bound on the marginal entropy
| s.t. | E   | D   | ⃗ (a0 | |s  | )|| ⃗ | |s ) ≤ϵ, |                  |     |              |     |     |     |     |
| ---- | --- | --- | ----- | --- | ----- | -------- | ---------------- | --- | ------------ | --- | --- | --- | --- |
|      | ρπ  | KL  | old   | t t | θ t   | t        | H( π0(a0|s))≥l ⃗ |     | (a0,s),where |     |     |     |     |
|      |     |     |       |     |       |          | θ                |     | πθ ⃗         |     |     |     |     |
(9)
|     |     |     |     |     |     |     |     |     |     | (cid:34) |              |        | (cid:35) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | -------- | ------------ | ------ | -------- |
|     |     |     |     |     |     |     |     |     |     |          | ⃗π1:N|0(a1:N | |a0,s) |          |
where the policy parameters θ are updated such that the l (a0,s)=E log , (12)
|         |         |     |              |     |              |           | πθ ⃗ |     | π0:N ⃗ |     | π0:N(a0:N |     |     |
| ------- | ------- | --- | ------------ | --- | ------------ | --------- | ---- | --- | ------ | --- | --------- | --- | --- |
| maximum | entropy |     | RL objective |     | is maximized | under the |      |     | θ      |     | ⃗         | |s) |     |
θ
4

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
whichredefinestheQfunctionfordiffusion-basedpolicies
Q ⃗ π(s ,a0)=r + (cid:88) γlE (cid:2) r +αl ϕ t t t ρπ t+l
l=1
⃗ (a0 ,s ) (cid:3) . πθ t+l t+l
(13)
Crucially,thislatentvariablemodelviewallowsustoim-
posetrust-regionconstraintsdirectlyonthejointtrajectory
distributions,yieldingatractableandprincipledalternative to marginal KL constraints (Eq. 9), which are otherwise
intractablefordiffusionpolicies. Wedevelopthisideain
thenextsection.
4.2.EnforcingTrust-RegionforDiffusionPolicies
Similar to the entropy in Eq. 8, the trust region in Eq. 9
requiresevaluatingthemarginallikelihood(Eq.10),which
isnotstraightforwardtocalculate. However,insteadofcon-
strainingthepolicyupdateusingEq. 9,whichmeasuresthe
KLbetweenthemarginalactiondistributions,wepropose
usinganupperboundthatmeasurestheinformationlosson
thejointdistributionsofthedenoisingprocesses
(cid:18)
D
KL
⃗ π0 (a0 |s)||
old
⃗
(cid:19)
π0(a0 |s) (14)
θ
(cid:18) ≤D KL ⃗ π0:N(a0:N |s)| old ⃗ (cid:19) π0:N(a0:N |s) . θ
AderivationisprovidedinAppendixA.Thisupperbound
can now easily be approximated by samples as the likeli-
hoodsarew.r.t. tothetractablejointdistribution(Eq. 7).
Using the upper bounds for the objective (Eq. 11) and
the constraint (Eq. 14), we can now formulate our final
optimizationproblemas
(cid:104) (cid:16)
min E D ρπ KL
θ
⃗
(cid:17)(cid:105)
π0:N(a0:N |s)||⃗π0:N(a0:N |s) θ
(15)
(cid:104) (cid:16)
s.t. E D ρπ KL ⃗ π0:N(a0:N |s)|| old ⃗
This represents a Monte-Carlo estimate of the soft Q-
function generated with the data from the current policy π . Here,G(n)isdefinedas
θ
n−1 (cid:18)
(cid:88)
G(n)(s ,a )= γk r(s ,a )−αlogπN(aN |s )
t t k k k
k=t
−α (cid:88) N log ⃗πn|n−1(an k |an k −1,s k )
n=1
(cid:17)(cid:105)
π0:N(a0:N |s) ≤ϵ. θ
(16)
4.3.PolicyandCriticOptimization
We are now ready to describe TruDi update rules. Here,
building on the formulation in Section 4.2, we fol-
low the standard actor-critic policy iteration framework
from(Haarnojaetal.,2018a)andadaptittotheon-policy
setting,asinREPPO(Voelckeretal.,2025).
Fitting the Q-function. For optimizing the parameters
ϕ of the Q-function in Eq. 13, we rely on recent insights
for on-policy RL methods (Voelcker et al., 2025). More
precisely,weemployTD-λ(Sutton,1988)forgenerating
thesofttargetvaluescorrespondingtothecurrentpolicyπ :
θ
N
1 (cid:88)
Gλ(s,a)= λnG(n)(x,a). (17)
(cid:80)N λn
n=0 n=0
⃗
(cid:19) +γnQ(s ,a ).
πn−1|n(an−1 |an,s ) n n θ k
(18)
ForfittingtheQ-function’sparametersϕ,weuseHL-Gauss
(Imani & White, 2018; Farebrother et al., 2024), which
relies on the cross-entropy loss function rather than the
known squared Bellman residual that is prone to outliers
(Farebrotheretal.,2024;Voelckeretal.,2025).
PolicyUpdate.ForafixedLagrangianmultiplierλ(distinct
fromtheTD-λtraceparameterusedabove)totheconstraint
inEq. 16andafixedentropy-scalingparameterα,recent
on-policyapproaches(Voelckeretal.,2025)havesuggested
asplitobjective
B (cid:40)
L (θ |λ,α,{s }B )= 1 (cid:88) h(s i ,a), if c(s i )≤ϵ TR i i=1 B g(s ,λ), otherwise. i=1 i
(19)
Thisobjectivefirstcheckswhetherthetrustregionisvio-
latedbyevaluating
K N 1 (cid:88)(cid:88) c(s )= log
i K
j=1n=1
⃗ πn−1|n(an−1 |an,s ) old j j i
⃗
,
πn−1|n(an−1 |an,s )
θ j j i
whichisasample-basedapproximationofthetrustregion
upperboundEq.14withK actionsamplesa ∼ π (· | s )
θ i
fromthecurrentpolicy. Forthecasec(s )≤ϵ(trustregion
i
notviolated), thisobjectiveconsidersthelower-boundto
themaximumentropyRLobjective
h(s ,a0)=αlog
i
⃗ πN(aN |s )−Q
i
⃗ π(s,a0)
ϕ
N (cid:88) +α log
n=1
⃗ πn−1|n(an−1 |an,s) (20) θ ,
⃗πn|n−1(an |an−1,s)
Recallthata0 ∼ π (·|s ). Finally, forthecasec(s ) > ϵ θ i i
(trust region violated), the parameters θ of the policy are
updatedpurelybasedon
g(s ,λ)=λc(s ),
i i
wherec(s )isthetrust-regionestimatefromEq.20. i
Dual Parameter Updates. Following recent actor-critic
RL frameworks (Haarnoja et al., 2018b; Voelcker et al.,
2025), we auto-tune the entropy temperature α toward a
targetentropyϵ H¯,andweupdatetheLagrangianmultiplier
5

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
|     |     | (a)SDE |     |     |     |     | (b)ODEforc=0.5 |     |     |     | (c)ODEforc=1.0 |     |     |     |
| --- | --- | ------ | --- | --- | --- | --- | -------------- | --- | --- | --- | -------------- | --- | --- | --- |
Figure1.Scalingthescorefunctionmodifiesthemarginaldistributionsineachtimestep,inducinggreediersamplingathigher
scalingvalues.Fig.(a)visualizesthetrajectories(white)ofthe(unscaled)denoisingprocessstartingattheGaussianprior(right)and
generatingsamplesfromthetargetdistribution(left).(b)visualizesthetrajectories(white)oftheODEwhosemarginaldistributionsare
thesameastheSDEin(a).Thisalignmentresultsfromscalingthescorewithc=0.5(Songetal.,2021).Highervaluesforcresultin
sharpermarginaldistributions,leadingtomoregreedysamples,asshownbythetrajectoriesoftheODEforc=1.0in(c).Duringthe
evaluationofadiffusion-basedpolicy,simulatingtheODEwithascaledscorefunctionleadstohigherreturns.
1
λassociatedwiththetrust-regionconstraintinEq.16using returnregions. Inpractice,weusec> asanevaluation-
2
thedualupdates onlyheuristicthatbiasestrajectoriestowardhigher-density
|     |       |     |     |           |          |         |      | regions | and | empirically | increases | the likelihood |     | of high- |
| --- | ----- | --- | --- | --------- | -------- | ------- | ---- | ------- | --- | ----------- | --------- | -------------- | --- | -------- |
|     | α←α−η |     | ∇ E | (cid:2) l | (a0,s)−ϵ | (cid:3) | (21) |         |     |             |           |                |     |          |
α α ρπ πθ ⃗ H¯ returnactions(Figure1c). Intuitively,scalingthescorecan
beinterpretedastemperingintermediatemarginalssince
|       |           |      | (cid:20) |              |             | (cid:21) |        |     |             |     |                    |     |      |      |
| ----- | --------- | ---- | -------- | ------------ | ----------- | -------- | ------ | --- | ----------- | --- | ------------------ | --- | ---- | ---- |
|       |           | E    |          | (cid:0) π0:N | π0:N(cid:1) |          |        |     |             |     |                    |     |      |      |
| λ←λ−η |           | ∇    | D        | ⃗            | || ⃗        | −ϵ       | , (22) |     |             |     |                    |     |      |      |
|       |           | λ λ  | ρπ       | KL old       | θ           |          |        |     |             |     |                    |     |      |      |
|       |           |      |          |              |             |          |        |     | ∇log(⃗πn(an |     | |s))c =c∇log⃗πn(an |     | |s), | (25) |
|       |           | π0:N |          | π0:N(a0:N|s) |             |          | π0:N   |     |             |     |                    |     |      |      |
| where | we denote |      | ⃗ =      | ⃗            |             | and      | ⃗ =    |     |             |     |                    |     |      |      |
|       |           |      | θ        | θ            |             |          | old    |     |             |     |                    |     |      |      |
π0:N(a0:N|s) solargercsharpensthedistributionandsmallercsmoothsit.
| ⃗   |     | in the | dual update, |     | respectively. | Although |     |     |     |     |     |     |     |     |
| --- | --- | ------ | ------------ | --- | ------------- | -------- | --- | --- | --- | --- | --- | --- | --- | --- |
old
iterativelyupdatingϕ,θandα,λdoesnotguaranteethatthe Notethatc̸= 1 changesthescorefield(Songetal.,2021).
2
constraintsaresatisfied,thisdualdescentstrategyhasempir- However,weapplythismodificationonlyatevaluationtime
icallyshownasufficientlyfastadaptationoftheLagrangian anddonotupdatethescorenetwork.
multiplierswhilebeingeasytoimplementinpractice.
5.ExperimentalSetup
4.4.Probability-FlowODEforPolicyEvaluation
WeevaluateTruDiagainststate-of-the-arton-policybase-
Duringevaluation,weaimtogenerateactionsdeterministi-
|                                         |     |     |     |     |     |             |     | lines,  | covering | both  | Gaussian  | policies (PPO  | (Schulman |      |
| --------------------------------------- | --- | --- | --- | --- | --- | ----------- | --- | ------- | -------- | ----- | --------- | -------------- | --------- | ---- |
| callythatarelikelytoachievehighreturns. |     |     |     |     |     | ForGaussian |     |         |          |       |           |                |           |      |
|                                         |     |     |     |     |     |             |     | et al., | 2017),   | REPPO | (Voelcker | et al., 2025), | SPO       | (Xie |
policies,anaturaldeterministicrepresentativeisthemean et al., 2025)) and diffusion-based (or flow-based) poli-
action;fordiffusionpolicies,actionsareobtainedthrough
cies(DIME(Celiketal.,2025),DPPO(Renetal.,2024),
aniterativedenoisingprocess,soananalogousprocedure
|                |     |                                      |     |     |     |     |     | FPO    | (McAllister | et al.,     | 2025)). | See Section | B.5      | for de- |
| -------------- | --- | ------------------------------------ | --- | --- | --- | --- | --- | ------ | ----------- | ----------- | ------- | ----------- | -------- | ------- |
| islessobvious. |     | Wethereforeusetheprobability-flowODE |     |     |     |     |     |        |             |             |         |             |          |         |
|                |     |                                      |     |     |     |     |     | tails. | We conduct  | experiments |         | on three    | commonly | used    |
associatedwiththereversediffusionprocess(Songetal.,
|     |     |     |     |     |     |     |     | RL  | benchmark | suites: | 20 tasks | from the | MuJoCo | Play- |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --------- | ------- | -------- | -------- | ------ | ----- |
2021). UsinganEulerdiscretization,weobtain groundDMCsuite,13ManiSkillenvironments(Taoetal.,
an−1 =an+ (cid:0) βnan+c2η2βn∇log⃗πn(an (cid:1) 2025),30Humanoid-Benchenvironments(Sferrazzaetal.,
|     |     |     |     |     |     | |s) | δ,  |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
2024),and6environmentsinIsaacLab(Mittaletal.,2025).
(23)
ManiSkill,MuJoCoPlaygroundandIsaacLabprovideGPU-
R+ 1, accelerated simulation, which is particularly well suited
| where | c ∈ | scales | the | score | term. For | c = | the |     |           |             |     |                  |     |           |
| ----- | --- | ------ | --- | ----- | --------- | --- | --- | --- | --------- | ----------- | --- | ---------------- | --- | --------- |
|       |     |        |     |       |           |     | 2   | for | on-policy | RL methods. |     | These benchmarks |     | include a |
probability-flowdynamicsformthedeterministiccounter-
parttothefollowingSDE(Sa¨rkka¨ &Solin,2019) widerangeoftasks, fromclassicalcontroltoroboticma-
|      |      |                              |     |     |     |             |       | nipulationandlocomotion.                          |     |           | Tofurtherstress-testthebenefit |          |     |          |
| ---- | ---- | ---------------------------- | --- | --- | --- | ----------- | ----- | ------------------------------------------------- | --- | --------- | ------------------------------ | -------- | --- | -------- |
| an−1 | =an+ | (cid:0) βnan+2η2βn∇log⃗πn(an |     |     |     | |s) (cid:1) | δ+ξn, |                                                   |     |           |                                |          |     |          |
|      |      |                              |     |     |     |             |       | of diffusion                                      |     | policies, | we additionally                | evaluate |     | TruDi on |
|      |      |                              |     |     |     |             | (24)  | Humanoid-Bench(Sferrazzaetal.,2024),arecentbench- |     |           |                                |          |     |          |
andmatchitsmarginals(Songetal.,2021). Thisalignment markconsistingof36challengingwhole-bodymanipulation
| is also           | reflected | by  | the similar                    | behavior | of  | the stochastic |     | tasksonahumanoid. |     |     |     |     |     |     |
| ----------------- | --------- | --- | ------------------------------ | -------- | --- | -------------- | --- | ----------------- | --- | --- | --- | --- | --- | --- |
| SDEtrajectoriesin |           |     | Figure1aandthedeterministicODE |          |     |                |     |                   |     |     |     |     |     |     |
Wereportaveragereturnsand,whenavailable,successrates
| trajectoriesin |     | Figure1b. |     |     |     |     |     |     |     |     |     |     |     |     |
| -------------- | --- | --------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
usingtheinterquartilemean(IQM)with95%confidence
Whilematchingmarginalsisdesirable,itdoesnotnecessar- intervals over 10 seeds for all methods as suggested by
ilyconcentratethedeterministictrajectoryonthehighest- (Agarwaletal.,2021).
6

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
|                |     |     |                  | TruDi(Ours) |     |     | REPPO                   | DIME(on-policy) |                |     | PPO |                |     |     |
| -------------- | --- | --- | ---------------- | ----------- | --- | --- | ----------------------- | --------------- | -------------- | --- | --- | -------------- | --- | --- |
| ×102           |     |     |                  | ×101        |     |     | nruteR dezilamroN ×10 1 |                 | ×101           |     |     | ×102           |     |     |
|                |     |     | nruteR edosipE 5 |             |     |     | 10                      |                 | nruteR edosipE |     |     | nruteR edosipE |     |     |
| nruteR edosipE |     |     |                  |             |     |     |                         |                 | 3              |     |     | 6              |     |     |
| 8              |     |     | 4                |             |     |     | 8                       |                 |                |     |     |                |     |     |
|                |     |     |                  |             |     |     | 6                       |                 |                |     |     | 4              |     |     |
| 6              |     |     | 3                |             |     |     |                         |                 | 2              |     |     |                |     |     |
4
| 4   |     |     | 2   |     |     |     |     |     | 1   |     |     | 2   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2   |     |     | 1   |     |     |     | 2   |     |     |     |     |     |     |     |
0
| 0   |     |     | M 0 |     |     | M   | 0   |     | M   |     |     | M 0 |     | M   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
0 10 20 30 40 50 0 10 20 30 40 50 0 100 200 300 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps Environment Steps
|     | (a) |     |     |     | (b) |     |     | (c) |     | (d) |     |     | (e) |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Figure2. AggregatedPerformanceonContinuousControlBenchmarks. WecompareTruDiagainststrongon-policybaselines
(REPPO,PPO)andthediffusion-basedonlineRLmethodDIME.CurvesdepicttheInterquartileMean(IQM)ofepisodereturnswith
95%stratifiedbootstrapconfidenceintervals.Theevaluationspansfivedistinctbenchmarks:(a)Standardcontinuouscontrol(MuJoCo
PlaygroundDMC,20tasks);(b)Fine-grainedmanipulation(ManiSkill3,14tasks);(c)Robustlocomotion&dexterity(IsaacLab,6
tasks,normalizedreturns);(d)Humanoidlocomotion(MuJoCoPlayground,4tasks);and(e)Whole-bodycontrol(HumanoidBench,
27tasks). TruDimatchesorexceedstheperformanceofstrongon-policybaselines(REPPO)onstandardcontroltasks(a-c)while
significantlyoutperformingbaselinesondifficult,high-dimensionalhumanoidtasks(d-e).
6.Results added expressivity of diffusion policies when the action
distributionbecomesmorecomplexinhumanoidcontrol.
| StandardBenchmarks. |     |     | OnthestandardRLbenchmarks |     |     |     |     |     |     |     |     |     |     |     |
| ------------------- | --- | --- | ------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
includingtheMuJoCoPlaygroundDMCsuite(Figure2a), TruDi(Ours) FPO DPPO
ManiSkill (Figure 2b), and IsaacLab (Figure 2c), TruDi ×102 ×101
|                                                       |     |     |     |     |     |     |     | nruteR edosipE |     |     |     | nruteR edosipE |     |     |
| ----------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | -------------- | --- | --- | --- | -------------- | --- | --- |
| consistentlyoutperformsallbaselinesthroughouttraining |     |     |     |     |     |     |     | 8              |     |     |     |                |     |     |
3
| andachievesthebestfinalperformance.              |     |     |     |     |     | Inthesesettings, |     | 6   |     |     |     | 2   |     |     |
| ------------------------------------------------ | --- | --- | --- | --- | --- | ---------------- | --- | --- | --- | --- | --- | --- | --- | --- |
| TruDiandREPPOformacleartoptier,whiletheremaining |     |     |     |     |     |                  |     | 4   |     |     |     |     |     |     |
1
| methodsoftenconvergeearlyandappeartogetstuckinsub- |     |     |     |     |     |     |     | 2   |     |     |     |     |     |     |
| -------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
0
| optimal | regions. | Compared |     | to REPPO, | TruDi | converges |     | 0   |         |       | M   |      |          | M   |
| ------- | -------- | -------- | --- | --------- | ----- | --------- | --- | --- | ------- | ----- | --- | ---- | -------- | --- |
|         |          |          |     |           |       |           |     |     | 0 10 20 | 30 40 | 50  | 0 10 | 20 30 40 | 50  |
toahigherasymptoticreturnonbothDMCandIsaacLab
|     |     |     |     |     |     |     |     |     | Environment Steps |     |     | Environment Steps |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ----------------- | --- | --- | ----------------- | --- | --- |
with a visible gap in the final performance. DIME also Figure3.EvaluationonDiffusion/FlowbasedPolicies.Left:
Mu-
| performs | strongly | on  | the DMC | suite, | consistent |     | with the |                          |     |     |                           |     |     |     |
| -------- | -------- | --- | ------- | ------ | ---------- | --- | -------- | ------------------------ | --- | --- | ------------------------- | --- | --- | --- |
|          |          |     |         |        |            |     |          | jocoPlaygroundDMC.Right: |     |     | MujocoPlaygroundHumanoid. |     |     |     |
resultsreportedintheoriginalpaper,butitsperformance
| dropswhenscalingtothehigh-dimensional, |     |     |     |     |     | contact-rich |     |     |     |     |     |     |     |     |
| -------------------------------------- | --- | --- | --- | --- | --- | ------------ | --- | --- | --- | --- | --- | --- | --- | --- |
ComparisonwithDiffusionandFlow-BasedBaselines.
environmentspresentinourexperiments.
WeevaluateTruDiagainsttwostate-of-the-artmethodsthat
Complex Humanoid Tasks. We next move to the hu- alsoutilizeexpressivegenerativepolicies:DPPO(Renetal.,
manoidbenchmarks,namelytheMuJoCoPlaygroundHu- 2024),whichappliesPPO-styleclippingtodiffusionpoli-
| manoid | tasks | and Humanoid-Bench, |     |     | which | require | high- |     |     |     |     |     |     |     |
| ------ | ----- | ------------------- | --- | --- | ----- | ------- | ----- | --- | --- | --- | --- | --- | --- | --- |
cies,andFPO(McAllisteretal.,2025),whichutilizesFlow
dimensionalwhole-bodycontrolwithlong-horizonbehav- Matching for policy parameterization. Figure 3 presents
| iorsandcomplexcoordination. |     |     |     | Figure2(d,e)showaclear |     |     |     |     |     |     |     |     |     |     |
| --------------------------- | --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
theaggregatedlearningcurvesontheMuJoCoPlayground
gapbetweenTruDianditsmaincompetitorREPPO,with DMC(Left)andHumanoid(Right)benchmarks. OnDMC
TruDiachievingsubstantiallyhigherepisodereturnonboth suite,TruDiachievescomparableorsuperiorsampleeffi-
suites. Thishighlightsthebenefitofcombiningdiffusion
ciencytoFPOandsignificantlyoutperformsDPPO.This
policieswithourtrust-regionupdate,whichimprovesex- performance gap becomes more pronounced on the high-
plorationwhileremainingstableinthesedifficultsettings, dimensionalHumanoidtasks(Right).
| whereas | the | adaptive | on-policy | diffusion |     | approach | from |     |     |     |     |     |     |     |
| ------- | --- | -------- | --------- | --------- | --- | -------- | ---- | --- | --- | --- | --- | --- | --- | --- |
DIMEoftenfailstomakeconsistentprogressinourmas- MultimodalityofDiffusionPolicies. Toempiricallyvali-
| sivelyparallelsetup. |     |     | Lookingattheper-taskresultsinAp- |     |     |     |     |     |     |     |     |     |     |     |
| -------------------- | --- | --- | -------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
datethecapacityofTruDitorepresentmultimodalaction
pendixFigure13and14,theadvantagebecomesmostvisi- distributions, weevaluateitonthePushTandStackCube
bleonthehardestenvironmentssuchaswindowcleaning, tasks. As shown in Figure 4, these environments are de-
balancing,hurdling,andcube,whereGaussianbaselinesfre- signed with symmetric optimal solutions (e.g., stacking
quentlyplateauearly,andTruDicontinuestoimproveand Red-on-Bluevs. Blue-on-Red)inspiredbytheobjectma-
| reacheshigherfinalperformance. |     |     |     |     | Crucially,theseresults |     |     |     |     |     |     |     |     |     |
| ------------------------------ | --- | --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
nipulationsetupsinManiSkill3(Taoetal.,2025),creatinga
alsosupportthestabilityofourmethod, sinceitmatches bimodaloptimizationproblem. Toquantifythismultimodal-
tunedGaussianpoliciesonstandarddomains,butusesthe ity,weadopttheBehaviorEntropymetric(Jiaetal.,2024).
7

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
Table1.MultimodalityAnalysis.Evaluationofsolutiondiversity Table2.ComputationalEfficiency.Wall-clocktimeandaggregated
onsymmetrictasks(200deterministicruns). BehaviorEntropy performanceafter50MstepsonMuJoCoPlaygroundHumanoid
(∗)(seedefinitioninAppendixSectionD.3)isnormalizedwith1 tasks.TruDiachievesthehighestperformancewithamanageable
indicatingauniformdistributionand0indicatingmodecollapse. increase in training duration. Best results are highlighted with
| As expected, | diffusion policies | such as | TruDi and DIME can | orange. |     |     |     |     |     |     |
| ------------ | ------------------ | ------- | ------------------ | ------- | --- | --- | --- | --- | --- | --- |
capturemultiplemodeswhilethepure-Gaussianpolicycollapses.
Bestresultsarehighlightedwithorange. Method TrainingTime(Hours) EpisodeReturn(IQM)
|       |        |           |               | PPO         |     | 0.95±0.35 |     | 0.1±3.7  |     |     |
| ----- | ------ | --------- | ------------- | ----------- | --- | --------- | --- | -------- | --- | --- |
| Task  | Method | Entropy∗  | EpisodeReturn |             |     |           |     |          |     |     |
|       |        |           |               | REPPO       |     | 1.07±0.35 |     | 29.6±7.2 |     |     |
|       |        |           |               | DIME        |     | 1.38±0.36 |     | 15.6±9.4 |     |     |
| PushT | REPPO  | 0         | 154.92±5.85   |             |     |           |     |          |     |     |
|       |        |           |               | TruDi(Ours) |     | 1.95±0.46 |     | 34.8±3.0 |     |     |
|       | DIME   | 0.20±0.20 | 171.92±1.08   |             |     |           |     |          |     |     |
|       | TruDi  | 0.32±0.13 | 167.32±4.42   |             |     |           |     |          |     |     |
StackCube REPPO 0 83.92±0.24 ComputationalEfficiencyandWall-ClockTime. We
|     | DIME | 0.68±0.15 | 84.40±0.69 |     |     |     |     |     |     |     |
| --- | ---- | --------- | ---------- | --- | --- | --- | --- | --- | --- | --- |
0.87±0.08 84.69±0.10 measurewall-clocktrainingcostonthehigh-dimensional
TruDi
|     |     |     |     | MuJoCoPlaygroundHumanoidtasks. |     |     |     | Diffusionpoliciesin- |     |     |
| --- | --- | --- | --- | ------------------------------ | --- | --- | --- | -------------------- | --- | --- |
curadditionalcomputeduetoiterativedenoising,andTruDi
LetBrepresentthediscretesetofsuccessfulbehaviormodes furtheraddsoverheadfromevaluatingthetrust-regioncon-
straintagainstthepreviouspolicyateachupdate.Asaresult,
| (|B|=2foroursymmetrictasks). |     | Thenormalizedentropy |     |     |     |     |     |     |     |     |
| ---------------------------- | --- | -------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
iscomputedovertheempiricalbehaviordistributionπ(β) forafixedbudgetof50Menvironmentsteps,TruDiisslower
| as: |     |     |     | thantheGaussianREPPObaselineandDIME,butthisextra   |     |     |     |     |     |     |
| --- | --- | --- | --- | -------------------------------------------------- | --- | --- | --- | --- | --- | --- |
|     |     |     |     | costisoffsetbysubstantiallybetterfinalperformance. |     |     |     |     |     | To  |
ensureafaircomparisonagainstthiscomputationalover-
(cid:88)
H(π(β))=− π(β)log π(β) head,weadditionallyevaluateTruDiagainstREPPOunder
|B|
|     |     |     |     | a strictly | matched | wall-clock | time budget. |     | As shown | in  |
| --- | --- | --- | --- | ---------- | ------- | ---------- | ------------ | --- | -------- | --- |
β∈B
|     |     |     |     | Figure 5                                      | (Left), | TruDi substantially |     | outperforms | REPPO    |     |
| --- | --- | --- | --- | --------------------------------------------- | ------- | ------------------- | --- | ----------- | -------- | --- |
|     |     |     |     | evenunderidenticaltimeconstraints(≈2.5hours). |         |                     |     |             | Further- |     |
Thisscalesthemetricstrictlyintothe[0,1]interval,where0
more,extendingREPPO’strainingto150Menvironment
indicatescompletemodecollapseand1indicatesperfectly
steps(2.78hours)yieldsnofurtherimprovementinepisode
| balanceddiversity. | Weconduct200evaluationrunsfrom |     |     |     |     |     |     |     |     |     |
| ------------------ | ------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- |
return. ThisindicatesthatTruDi’sadvantagestemsfunda-
| a fixed initial | state, using | deterministic | generation (ODE |     |     |     |     |     |     |     |
| --------------- | ------------ | ------------- | --------------- | --- | --- | --- | --- | --- | --- | --- |
mentallyfromtheexpressivenessofthediffusionpolicyand
fordiffusion,meanforGaussian)toensurethatobserved
thestabilityofourtrust-regionupdates,ratherthanbeingan
diversityarisesfromlearnedmodesratherthanstochastic
artifactofadditionalcomputetime.
noise. AsshowninTable1,theGaussian-basedbaseline,
| REPPO, | exhibits zero entropy | across | both tasks, indicat- |      |     |     |      |     |     |     |
| ------ | --------------------- | ------ | -------------------- | ---- | --- | --- | ---- | --- | --- | --- |
|        |                       |        |                      | ×101 |     |     | ×101 |     |     |     |
ingacompletecollapsetoasingledeterministicsolution.
|     |     |     |     | nruteR edosipE |     |     | nruteR edosipE |     |     |     |
| --- | --- | --- | --- | -------------- | --- | --- | -------------- | --- | --- | --- |
In contrast, TruDi achieves high entropy (0.32 and 0.87), 3 3
| confirmingthatitsuccessfullyleveragestheexpressivityof |     |     |     |     |     |     | 2   |     |     |     |
| ------------------------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
2
diffusionmodelstocapturemultiplevalidsolutionsinthe
|     |     |     |     | 1   |     |     | 1   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
on-policysettingwithoutsacrificingperformance.
|     |     |     |     | 0                   |          |             | 0                   |                   |             | M   |
| --- | --- | --- | --- | ------------------- | -------- | ----------- | ------------------- | ----------------- | ----------- | --- |
|     |     |     |     | 0.0 0.5             | 1.0      | 1.5 2.0 2.5 | 0                   | 10 20             | 30 40       | 50  |
|     |     |     |     | Wall-clock Time (h) |          |             |                     | Environment Steps |             |     |
|     |     |     |     | Figure 5.           | Left:    | Wall-clock  | time comparison     | on                | the MuJoCo  |     |
|     |     |     |     | Playground          | Humanoid | tasks.      | TruDi substantially |                   | outperforms |     |
REPPOwhenevaluatedunderastrictlymatchedwall-clocktime
|     |     |     |     | budget. Right: |     | Ablation on | diffusion | steps T. | We evaluate |     |
| --- | --- | --- | --- | -------------- | --- | ----------- | --------- | -------- | ----------- | --- |
T ∈{1,4,8,16,32},withcolorsindicatingthestepcount(e.g.,
|     |     |     |     | T =1,                     | T           | =4, T | =8,                      | T =32). | Performance |        |
| --- | --- | --- | --- | ------------------------- | ----------- | ----- | ------------------------ | ------- | ----------- | ------ |
|     |     |     |     | saturatesatT              | =8.         |       |                          |         |             |        |
|     |     |     |     | AblationonDiffusionSteps. |             |       | Tounderstandthetrade-off |         |             |        |
|     |     |     |     | between                   | performance | and   | computational            | cost,   | we          | ablate |
Figure4.Environmentsforevaluatingmultimodalbehavior.Left: thenumberofdiffusionstepsK usedduringtrainingand
PushT,whererotatingaT-shapedblock180degreestoagoalori-
|     |     |     |     | inference. | Figure5(Right)illustratestheaggregatedper- |     |     |     |     |     |
| --- | --- | --- | --- | ---------- | ------------------------------------------ | --- | --- | --- | --- | --- |
entationisoptimallysolvedeitherclockwiseorcounter-clockwise.
|     |     |     |     | formance | for T | ∈ {1,4,8,16,32}. |     | At T = | 1, the | policy |
| --- | --- | --- | --- | -------- | ----- | ---------------- | --- | ------ | ------ | ------ |
Right:StackCube,wherestackingred-on-blueorblue-on-redare
bothoptimalstrategies.Bothconfigurationscreatebimodalequiv- fails to learn effectively, confirming that an iterative dif-
alentsolutions. fusionprocessisessentialforrepresentingthesecomplex
|     |     |     |     | actiondistributions. |     | PerformanceimprovessteadilyasT |     |     |     |     |
| --- | --- | --- | --- | -------------------- | --- | ------------------------------ | --- | --- | --- | --- |
8

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
increases but strongly saturates at T = 8. Beyond this to marginal KL constraints for diffusion models. Across
threshold, computational time continues to grow linearly 4 benchmark suites with 73 tasks, TruDi is competitive
withoutyieldingfurtherimprovementsinfinalperformance, withstrongGaussianon-policybaselinesonstandardcon-
establishingT =8astheoptimalbalancebetweenpolicy troltaskswhileachievingcleargainsonchallenginghigh-
expressivityandcomputationalefficiency. dimensional humanoid control, where stable exploration
|     |     |     |     |     |     |     | and expressive |     | action | distributions | matter | most. In addi- |
| --- | --- | --- | --- | --- | --- | --- | -------------- | --- | ------ | ------------- | ------ | -------------- |
1.0 ×101 tion,ouranalyseshighlightpracticalingredientsforstrong
| nruteR edosipE |     |     | nruteR edosipE |     |     |     |                                                       |     |     |     |     |     |
| -------------- | --- | --- | -------------- | --- | --- | --- | ----------------------------------------------------- | --- | --- | --- | --- | --- |
| 0.8            |     |     | 3              |     |     |     | performanceinthissetting,includingthesensitivityofthe |     |     |     |     |     |
0.6 1.0 trust-regionthresholdandthebenefitofdeterministicpol-
2
| 0.4 |     |     |     |     |     | SDE        | icyevaluationviatheprobability-flowODEcomparedto |     |     |     |            |          |
| --- | --- | --- | --- | --- | --- | ---------- | ------------------------------------------------ | --- | --- | --- | ---------- | -------- |
|     | 0.9 |     |     |     |     | ODE (1.0)  |                                                  |     |     |     |            |          |
| 0.2 |     |     | 1   |     |     |            |                                                  |     |     |     |            |          |
|     |     |     |     |     |     | Best-of-10 | standardSDEsamplingandbest-of-K                  |     |     |     | selection. | Overall, |
Best-of-20
0.0 0.8 M 0 M TruDiestablishesastrongbaselineforcombiningdiffusion
| 0   | 100 | 200 300 |     | 0 10 | 20  | 30 40 50 |     |     |     |     |     |     |
| --- | --- | ------- | --- | ---- | --- | -------- | --- | --- | --- | --- | --- | --- |
Environment Steps Environment Steps policieswithtrust-regionoptimizationinmassivelyparallel
on-policyRL.
| Figure6. | Left: Sensitivityanalysisofthetrust-regionthreshold |     |     |     |     |     |     |     |     |     |     |     |
| -------- | --------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ϵ.WevarytheKLconstraintfromstrict( 0.01)toloose( Limitations and Future Work.
|            |        |                                         |     |     |     |     |     |     |     |     | A current | limitation is |
| ---------- | ------ | --------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --------- | ------------- |
| 50)bounds. | Right: | Comparisonofpolicyevaluationstrategies, |     |     |     |     |     |     |     |     |           |               |
theaddedcomputationalcostofdiffusionpoliciesdueto
includingSDEsampling,ODEsampling,andbest-of-Ksampling.
|                                        |     |     |     |     |     |            | iterative | sampling, | which     | motivates | improving     | efficiency     |
| -------------------------------------- | --- | --- | --- | --- | --- | ---------- | --------- | --------- | --------- | --------- | ------------- | -------------- |
|                                        |     |     |     |     |     |            | through   | fewer     | denoising | steps,    | distillation, | or faster sam- |
| Sensitivitytothetrust-regionthreshold. |     |     |     |     |     | Westudythe |           |           |           |           |               |                |
plers. Lookingahead,itwouldbeinterestingtoextendour
| effect of | the trust-region |     | constraint | by  | varying | ϵ on Isaa- |     |     |     |     |     |     |
| --------- | ---------------- | --- | ---------- | --- | ------- | ---------- | --- | --- | --- | --- | --- | --- |
trust-regiondiffusionframeworktomoresophisticatedtrain-
| cLabbenchmark. |     | Wesweepϵfrom0.01to50andreport |         |         |       |        |               |      |                      |     |     |                 |
| -------------- | --- | ----------------------------- | ------- | ------- | ----- | ------ | ------------- | ---- | -------------------- | --- | --- | --------------- |
|                |     |                               |         |         |       |        | ing settings, | such | as offline-to-online |     | RL  | and sim-to-real |
| the aggregated |     | normalized                    | episode | return, | where | curves |               |      |                      |     |     |                 |
transferwithricherobservations.
| arecolor-codedbylog |     | (ϵ). | AsshowninFigure6(Left), |     |     |     |     |     |     |     |     |     |
| ------------------- | --- | ---- | ----------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
10
intermediatevaluesaround0.1to0.4(cyan)givethebest
performance, and the optimal region is reasonably broad ImpactStatement
| withinthisrange. |     | Whenϵissettoolarge(darkblue),the |     |     |     |     |     |     |     |     |     |     |
| ---------------- | --- | -------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Thispaperpresentsworkwhosegoalistoadvancethefield
constraintbecomesloose,andtheupdatebehavescloserto
|     |     |     |     |     |     |     | ofRobotLearning. |     | Ourresearchenablesstabletrainingof |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ---------------- | --- | ---------------------------------- | --- | --- | --- |
theunconstrainedcase,whichleadstoacleardropinfinal
return. Ontheotherhand,averysmallϵisoverlyconser- expressivediffusionpoliciesinon-policy,massivelyparallel
reinforcementlearning,whichmayimprovelearningperfor-
| vative, limiting |     | the policy | update | and | resulting | in slower |     |     |     |     |     |     |
| ---------------- | --- | ---------- | ------ | --- | --------- | --------- | --- | --- | --- | --- | --- | --- |
manceonchallenginghigh-dimensionalcontroltasksand
learningandlowerasymptoticperformance.
|     |     |     |     |     |     |     | broaden | the practical |     | use of diffusion | models | in robotics |
| --- | --- | --- | --- | --- | --- | --- | ------- | ------------- | --- | ---------------- | ------ | ----------- |
Ablation on Evaluation Strategies. We investigate the simulation. Asfarasweareaware,ourworkdoesnotraise
impactofdifferentactiongenerationstrategiesduringeval-
anyspecificethicalissues.
| uation. While |        | stochastic | sampling      | (SDE) | is        | essential for |     |     |     |     |     |     |
| ------------- | ------ | ---------- | ------------- | ----- | --------- | ------------- | --- | --- | --- | --- | --- | --- |
| exploration   | during | training,  | deterministic |       | execution | with          |     |     |     |     |     |     |
Acknowledgements
| high-returnactionismorepreferredduringevaluation. |     |     |     |     |     | We  |     |     |     |     |     |     |
| ------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
comparethestandardSDEsampleragainsttheProbability Wethanktheanonymousreviewersfortheirvaluablefeed-
| FlowODE(withscorescalingc |     |     |     | = 1.0)andaBest-of-K |     |     |                     |     |     |                               |     |     |
| ------------------------- | --- | --- | --- | ------------------- | --- | --- | ------------------- | --- | --- | ----------------------------- | --- | --- |
|                           |     |     |     |                     |     |     | backandsuggestions. |     |     | GNissupportedbytheEuropeanRe- |     |     |
strategy(K ={10,20}),whichsamplesKactionsviaSDE searchCouncil(ERC)undertheEuropeanUnion’sHorizon
andselectstheonemaximizingthelearnedQ-value. The Europe programme through the project SMARTI³ (Grant
aggregatedresultsontheMuJoCoPlaygroundHumanoid
|     |     |     |     |     |     |     | Agreement | No. | 101171393), | and | by the German | Federal |
| --- | --- | --- | --- | --- | --- | --- | --------- | --- | ----------- | --- | ------------- | ------- |
benchmark (Figure 6 (Right)) demonstrate that the ODE Ministry of Research, Technology, and Space (BMFTR)
| integrator(c | =   | 1.0)consistentlyyieldsthehighestperfor- |     |     |     |     |     |     |     |     |     |     |
| ------------ | --- | --------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
undertheRoboticsInstituteGermany(RIG).Theauthors
mance.Notably,theODEsolveroutperformstheBest-of-K
acknowledgesupportbythestateofBaden-Wu¨rttemberg
baselines,suggestingthatdeterministicallytracingthrough through bwHPC, as well as the HoreKa supercomputer
| probability | flow | to the mode | of  | the policy | distribution | is  |     |     |     |     |     |     |
| ----------- | ---- | ----------- | --- | ---------- | ------------ | --- | --- | --- | --- | --- | --- | --- |
fundedbytheMinistryofScience,ResearchandtheArts
morereliablethanthestandardsamplingstrategies. Baden-Wu¨rttembergandbytheGermanFederalMinistry
ofEducationandResearch.
7.Conclusion
| We introduced |          | TruDi, a          | principled | approach  |     | for training |     |     |     |     |     |     |
| ------------- | -------- | ----------------- | ---------- | --------- | --- | ------------ | --- | --- | --- | --- | --- | --- |
| diffusion     | policies | in the on-policy, |            | massively |     | parallel RL  |     |     |     |     |     |     |
regimebyenforcingatrust-regionconstraintoverthefull
| diffusion | trajectory, | which | yields | a tractable |     | alternative |     |     |     |     |     |     |
| --------- | ----------- | ----- | ------ | ----------- | --- | ----------- | --- | --- | --- | --- | --- | --- |
9

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
| References |     |     |     |     |     |     | Ding,S.,Hu,K.,Zhong,S.,Luo,H.,Zhang,W.,Wang,J., |     |     |     |     |     |     |
| ---------- | --- | --- | --- | --- | --- | --- | ----------------------------------------------- | --- | --- | --- | --- | --- | --- |
Wang,J.,andShi,Y.GenPO:Generativediffusionmodels
| Abdolmaleki,               | A., | Lioutikov, | R.,                      | Peters,             | J. R., | Lau, N., |                      |                   |               |                        |           |             |             |
| -------------------------- | --- | ---------- | ------------------------ | ------------------- | ------ | -------- | -------------------- | ----------------- | ------------- | ---------------------- | --------- | ----------- | ----------- |
|                            |     |            |                          |                     |        |          | meet                 | on-policy         | reinforcement |                        | learning. | In          | The Thirty- |
| PualoReis,L.,andNeumann,G. |     |            |                          | Model-basedrelative |        |          |                      |                   |               |                        |           |             |             |
|                            |     |            |                          |                     |        |          | ninth                | Annual Conference |               | on                     | Neural    | Information | Pro-        |
| entropystochasticsearch.   |     |            | InCortes,C.,Lawrence,N., |                     |        |          |                      |                   |               |                        |           |             |             |
|                            |     |            |                          |                     |        |          | cessingSystems,2025. |                   |               | URLhttps://openreview. |           |             |             |
Lee,D.,Sugiyama,M.,andGarnett,R.(eds.),Advances
net/forum?id=BmRNz1TpCc.
| in Neural | Information |     | Processing | Systems, |     | volume 28. |     |     |     |     |     |     |     |
| --------- | ----------- | --- | ---------- | -------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- |
CurranAssociates,Inc.,2015.
Fang,L.,Liu,R.,Zhang,J.,Wang,W.,andJing,B.-Y.Diffu-
|     |     |     |     |     |     |     | sionactor-critic: |     | Formulatingconstrainedpolicyiteration |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ----------------- | --- | ------------------------------------- | --- | --- | --- | --- |
Agarwal,R.,Schwarzer,M.,Castro,P.S.,Courville,A.C.,
|                 |                    |                                |            |          |     |           | as diffusion       | noise                                   | regression |     | for offline | reinforcement |     |
| --------------- | ------------------ | ------------------------------ | ---------- | -------- | --- | --------- | ------------------ | --------------------------------------- | ---------- | --- | ----------- | ------------- | --- |
| andBellemare,M. |                    | Deepreinforcementlearningatthe |            |          |     |           |                    |                                         |            |     |             |               |     |
|                 |                    |                                |            |          |     |           | learning.          | InInternationalConferenceonLearningRep- |            |     |             |               |     |
| edge            | of the statistical |                                | precipice. | Advances |     | in Neural | resentations,2025. |                                         |            |     |             |               |     |
InformationProcessingSystems,34,2021.
|     |     |     |     |     |     |     | Farebrother, | J., Orbay, | J., | Vuong, | Q., Ta¨ıga, |     | A.A., Cheb- |
| --- | --- | --- | --- | --- | --- | --- | ------------ | ---------- | --- | ------ | ----------- | --- | ----------- |
Ba,J.L.,Kiros,J.R.,andHinton,G.E. Layernormaliza- otar, Y., Xiao, T., Irpan, A., Levine, S., Castro, P. S.,
tion,2016. URLhttps://arxiv.org/abs/1607. Faust, A., et al. Stop regressing: Training value func-
06450.
|     |     |     |     |     |     |     | tionsviaclassificationforscalabledeeprl. |     |     |     |     | arXivpreprint |     |
| --- | --- | --- | --- | --- | --- | --- | ---------------------------------------- | --- | --- | --- | --- | ------------- | --- |
arXiv:2403.03950,2024.
| Berner, | J., Richter, | L., and | Ullrich, | K.  | An optimal | con- |     |     |     |     |     |     |     |
| ------- | ------------ | ------- | -------- | --- | ---------- | ---- | --- | --- | --- | --- | --- | --- | --- |
trolperspectiveondiffusion-basedgenerativemodeling. Haarnoja, T., Tang, H., Abbeel, P., and Levine, S. Rein-
arXivpreprintarXiv:2211.01364,2022. forcementlearningwithdeepenergy-basedpolicies. In
Internationalconferenceonmachinelearning,pp.1352–
Bradbury,J.,Frostig,R.,Hawkins,P.,Johnson,M.J.,Leary,
1361.PMLR,2017.
C.,Maclaurin,D.,Necula,G.,Paszke,A.,VanderPlas,J.,
Wanderman-Milne,S.,andZhang,Q. JAX:composable Haarnoja,T.,Zhou,A.,Abbeel,P.,andLevine,S.Softactor-
transformationsofPython+NumPyprograms,2018.URL critic: Off-policymaximumentropydeepreinforcement
|     |     |     |     |     |     |     | learning | with a | stochastic | actor. | In  | Proceedings | of the |
| --- | --- | --- | --- | --- | --- | --- | -------- | ------ | ---------- | ------ | --- | ----------- | ------ |
http://github.com/jax-ml/jax.
InternationalConferenceonMachineLearning,2018a.
| Carvalho,J.,Le,A.,Kicki,P.,Koert,D.,andPeters,J. |          |            |           |         |          | Mo-   |           |            |     |              |            |         |             |
| ------------------------------------------------ | -------- | ---------- | --------- | ------- | -------- | ----- | --------- | ---------- | --- | ------------ | ---------- | ------- | ----------- |
|                                                  |          |            |           |         |          |       | Haarnoja, | T., Zhou,  | A., | Hartikainen, | K.,        | Tucker, | G., Ha,     |
| tion planning                                    |          | diffusion: | Learning  | and     | adapting | robot |           |            |     |              |            |         |             |
|                                                  |          |            |           |         |          |       | S., Tan,  | J., Kumar, | V., | Zhu,         | H., Gupta, | A.,     | Abbeel, P., |
| motion                                           | planning | with       | diffusion | models, | 2025.    | URL   |           |            |     |              |            |         |             |
https://arxiv.org/abs/2412.19948. etal. Softactor-criticalgorithmsandapplications. arXiv
preprintarXiv:1812.05905,2018b.
Celik,O.,Li,Z.,Blessing,D.,Li,G.,Palenicek,D.,Peters,
Hansen-Estruch,P.,Kostrikov,I.,Janner,M.,Kuba,J.G.,
| J.,Chalvatzaki,G.,andNeumann,G.           |        |               |     |            | DIME:Diffusion- |         |             |             |           |          |            |       |              |
| ----------------------------------------- | ------ | ------------- | --- | ---------- | --------------- | ------- | ----------- | ----------- | --------- | -------- | ---------- | ----- | ------------ |
|                                           |        |               |     |            |                 |         | and Levine, | S.          | Idql:     | Implicit | q-learning |       | as an actor- |
| basedmaximumentropyreinforcementlearning. |        |               |     |            |                 | InPro-  |             |             |           |          |            |       |              |
|                                           |        |               |     |            |                 |         | critic      | method with | diffusion |          | policies.  | arXiv | preprint     |
| ceedings                                  | of the | International |     | Conference | on              | Machine |             |             |           |          |            |       |              |
arXiv:2304.10573,2023.
Learning,2025.
|           |         |       |         |         |      |            | He, T., | Wang, Z., | Xue, | H., Ben, | Q., | Luo, Z., | Xiao, W., |
| --------- | ------- | ----- | ------- | ------- | ---- | ---------- | ------- | --------- | ---- | -------- | --- | -------- | --------- |
| Chen, H., | Lu, C., | Ying, | C., Su, | H., and | Zhu, | J. Offline |         |           |      |          |     |          |           |
Yuan,Y.,Da,X.,Castan˜eda,F.,Sastry,S.,Liu,C.,Shi,
reinforcementlearningviahigh-fidelitygenerativebehav-
|              |     |                                     |     |     |     |     | G., Fan, | L., and      | Zhu,               | Y. Viral: | Visual | sim-to-real | at       |
| ------------ | --- | ----------------------------------- | --- | --- | --- | --- | -------- | ------------ | ------------------ | --------- | ------ | ----------- | -------- |
| iormodeling. |     | InInternationalConferenceonLearning |     |     |     |     |          |              |                    |           |        |             |          |
|              |     |                                     |     |     |     |     | scale    | for humanoid | loco-manipulation. |           |        | arXiv       | preprint |
Representations,2023.
arXiv:2511.15200,2025.
Chi,C.,Feng,S.,Du,Y.,Xu,Z.,Cousineau,E.,Burchfiel, Ho,J.,Jain,A.,andAbbeel,P. Denoisingdiffusionproba-
| B., and                     | Song, | S. Diffusion | policy: | Visuomotor               |     | policy |                 |     |                                     |     |     |     |     |
| --------------------------- | ----- | ------------ | ------- | ------------------------ | --- | ------ | --------------- | --- | ----------------------------------- | --- | --- | --- | --- |
|                             |       |              |         |                          |     |        | bilisticmodels. |     | Advancesinneuralinformationprocess- |     |     |     |     |
| learningviaactiondiffusion. |       |              |         | InProceedingsofRobotics: |     |        |                 |     |                                     |     |     |     |     |
ingsystems,33:6840–6851,2020.
ScienceandSystems(RSS),2023.
Ho,J.,Chan,W.,Saharia,C.,Whang,J.,Gao,R.,Gritsenko,
| Cover,T.M. | Elementsofinformationtheory. |     |     |     | JohnWiley& |     |     |     |     |     |     |     |     |
| ---------- | ---------------------------- | --- | --- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
A.,Kingma,D.P.,Poole,B.,Norouzi,M.,Fleet,D.J.,
| Sons,1999. |     |     |     |     |     |     | andSalimans, | T.  | Imagenvideo: |     | Highdefinitionvideo |     |     |
| ---------- | --- | --- | --- | --- | --- | --- | ------------ | --- | ------------ | --- | ------------------- | --- | --- |
URLhttps:
generationwithdiffusionmodels,2022.
| Ding, S., | Hu, K., | Zhang, | Z., Yu, | J., Wang, |     | J., Ren, K., |     |     |     |     |     |     |     |
| --------- | ------- | ------ | ------- | --------- | --- | ------------ | --- | --- | --- | --- | --- | --- | --- |
//arxiv.org/abs/2210.02303.
| Shi, Y., | andZhang, | W.  | Diffusion-basedreinforcement |     |     |     |     |     |     |     |     |     |     |
| -------- | --------- | --- | ---------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
learningviaq-weightedvariationalpolicyoptimization. Hoang, T., Le, H., Becker, P., Ngo, V. A., and Neumann,
arXivpreprintarXiv:2405.16173,2024. G. Geometry-aware RL for manipulation of varying
10

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
shapes and deformable objects. In The Thirteenth In- Li, Z., Krohn, R., Chen, T., Ajay, A., Agrawal, P., and
ternational Conference on Learning Representations, Chalvatzaki, G. Learning multimodal behaviors from
URLhttps://openreview.net/forum?
| 2025.          |     |     |     |     |     |     | scratch                 | with diffusion |     | policy | gradient. | arXiv | preprint |     |
| -------------- | --- | --- | --- | --- | --- | --- | ----------------------- | -------------- | --- | ------ | --------- | ----- | -------- | --- |
| id=7BLXhmWvwF. |     |     |     |     |     |     | arXiv:2406.00681,2024b. |                |     |        |           |       |          |     |
Hoang,T.,Trenta,A.,Gravina,A.,Freymuth,N.,Becker, Lu,C.,Chen,H.,Chen,J.,Su,H.,Li,C.,andZhu,J. Con-
P.,Bacciu,D.,andNeumann,G. Improvinglong-range trastiveenergypredictionforexactenergy-guideddiffu-
interactionsingraphneuralsimulatorsviahamiltonian
|     |     |     |     |     |     |     | sionsampling |     | inoffline | reinforcementlearning. |     |     |     | arXiv |
| --- | --- | --- | --- | --- | --- | --- | ------------ | --- | --------- | ---------------------- | --- | --- | --- | ----- |
dynamics. InTheFourteenthInternationalConference preprintarXiv:2304.12824,2023.
| on Learning | Representations, |     |     | 2026. | URL | https:// |                                      |     |     |     |     |                  |     |     |
| ----------- | ---------------- | --- | --- | ----- | --- | -------- | ------------------------------------ | --- | --- | --- | --- | ---------------- | --- | --- |
|             |                  |     |     |       |     |          | Luo,C. Understandingdiffusionmodels: |     |     |     |     | Aunifiedperspec- |     |     |
openreview.net/forum?id=x66u6TEDUw.
tive. arXivpreprintarXiv:2208.11970,2022.
| Imani,E.andWhite,M.       |     |     | Improvingregressionperformance |     |     |     |             |          |          |     |       |         |            |     |
| ------------------------- | --- | --- | ------------------------------ | --- | --- | --- | ----------- | -------- | -------- | --- | ----- | ------- | ---------- | --- |
|                           |     |     |                                |     |     |     | Lv, L., Li, | Y., Luo, | Y., Sun, | F., | Kong, | T., Xu, | J., andMa, |     |
| withdistributionallosses. |     |     | InInternationalconferenceon    |     |     |     |             |          |          |     |       |         |            |     |
machinelearning,pp.2157–2166.PMLR,2018. X. Flow-based policy for online reinforcement learn-
|                                             |           |     |          |          |            |       | ing,2025. | URLhttps://arxiv.org/abs/2506. |     |     |     |     |     |     |
| ------------------------------------------- | --------- | --- | -------- | -------- | ---------- | ----- | --------- | ------------------------------ | --- | --- | --- | --- | --- | --- |
| Janner,M.,Du,Y.,Tenenbaum,J.B.,andLevine,S. |           |     |          |          |            | Plan- | 12811.    |                                |     |     |     |     |     |     |
| ning with                                   | diffusion | for | flexible | behavior | synthesis. | In    |           |                                |     |     |     |     |     |     |
Ma,H.,Nabati,O.,Rosenberg,A.,Dai,B.,Lang,O.,Szpek-
InternationalConferenceonMachineLearning,pp.9902–
9915.PMLR,2022. tor, I., Boutilier, C., Li, N., Mannor, S., Shani, L., and
|     |     |     |     |     |     |     | Tenneholtz, | G.  | Reinforcement |     | learning |     | with discrete |     |
| --- | --- | --- | --- | --- | --- | --- | ----------- | --- | ------------- | --- | -------- | --- | ------------- | --- |
Jia,X.,Blessing,D.,Jiang,X.,Reuss,M.,Donat,A.,Li- diffusionpoliciesforcombinatorialactionspaces,2025.
| outikov, | R., and | Neumann, | G.  | Towards | diverse | behav- |     |     |     |     |     |     |     |     |
| -------- | ------- | -------- | --- | ------- | ------- | ------ | --- | --- | --- | --- | --- | --- | --- | --- |
URLhttps://arxiv.org/abs/2509.22963.
| iors: A | benchmark | for | imitation | learning |     | with human |     |     |     |     |     |     |     |     |
| ------- | --------- | --- | --------- | -------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
demonstrations. In The Twelfth International Confer- Mao, L., Zhan, X., Zhang, W., Xu, H., and Zhang, A.
enceonLearningRepresentations,2024. URLhttps: Diffusion-dice: In-samplediffusionguidanceforoffline
//openreview.net/forum?id=6pPYRXKPpw. reinforcementlearning.arXivpreprintarXiv:2407.20109,
2024.
| Kang,B.,Ma,X.,Du,C.,Pang,T.,andYan,S. |     |     |     |     |     | Efficient |     |     |     |     |     |     |     |     |
| ------------------------------------- | --- | --- | --- | --- | --- | --------- | --- | --- | --- | --- | --- | --- | --- | --- |
diffusionpoliciesforofflinereinforcementlearning. In McAllister,D.,Ge,S.,Yi,B.,Kim,C.M.,Weber,E.,Choi,
AdvancesinNeuralInformationProcessingSystems,vol- H.,Feng,H.,andKanazawa,A. Flowmatchingpolicy
| ume36,2023. |     |     |     |     |     |     |     |     | URLhttps://arxiv.org/abs/ |     |     |     |     |     |
| ----------- | --- | --- | --- | --- | --- | --- | --- | --- | ------------------------- | --- | --- | --- | --- | --- |
gradients,2025.
2507.21053.
| Kumar,A.,Fu,Z.,Pathak,D.,andMalik,J. |     |     |     |             |     | Rma: Rapid |     |     |     |     |     |     |     |     |
| ------------------------------------ | --- | --- | --- | ----------- | --- | ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
| motoradaptationforleggedrobots.      |     |     |     | InRobotics: |     | Science    |     |     |     |     |     |     |     |     |
Mittal,M.,Roth,P.,Tigue,J.,Richard,A.,Zhang,O.,Du,
andSystems,2021. P., Serrano-Mun˜oz, A., Yao, X., Zurbru¨gg, R., Rudin,
|                |     |          |     |          |     |           | N., Wawrzyniak, |     | L., | Rakhsha, | M., | Denzler, | A., | Hei- |
| -------------- | --- | -------- | --- | -------- | --- | --------- | --------------- | --- | --- | -------- | --- | -------- | --- | ---- |
| Le, H., Hoang, | T., | Gabriel, | M., | Neumann, | G., | and Vien, |                 |     |     |          |     |          |     |      |
den,E.,Borovicka,A.,Ahmed,O.,Akinola,I.,Anwar,
N.A. Enhancingexplorationwithdiffusionpoliciesin
|                     |                                     |                                |     |     |     |     | A., Carlson, | M.       | T., Feng, | J.       | Y., Garg, | A.,     | Gasoto, | R.,    |
| ------------------- | ----------------------------------- | ------------------------------ | --- | --- | --- | --- | ------------ | -------- | --------- | -------- | --------- | ------- | ------- | ------ |
| hybridoff-policyrl: |                                     | Applicationtonon-prehensilema- |     |     |     |     |              |          |           |          |           |         |         |        |
|                     |                                     |                                |     |     |     |     | Gulich,      | L., Guo, | Y.,       | Gussert, | M.,       | Hansen, | A.,     | Kulka- |
| nipulation.         | IEEERoboticsandAutomationLetters,10 |                                |     |     |     |     |              |          |           |          |           |         |         |        |
rni,M.,Li,C.,Liu,W.,Makoviychuk,V.,Malczyk,G.,
| (6):6143–6150,2025. |     |     | doi: 10.1109/LRA.2025.3564780. |     |     |     |     |     |     |     |     |     |     |     |
| ------------------- | --- | --- | ------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Mazhar,H.,Moghani,M.,Murali,A.,Noseworthy,M.,
Levine, S. Reinforcement learning and control as prob- Poddubny, A., Ratliff, N., Rehberg, W., Schwarke, C.,
abilistic inference: Tutorial and review. 2018. URL Singh, R., Smith, J. L., Tang, B., Thaker, R., Trepte,
https://arxiv.org/pdf/1805.00909.pdf,2018. M., Wyk, K. V., Yu, F., Millane, A., Ramasamy, V.,
Steiner,R.,Subramanian,S.,Volk,C.,Chen,C.,Jawale,
Li,G.,Zhou,H.,Roth,D.,Thilges,S.,Otto,F.,Lioutikov,
|                 |     |                           |                  |     |          |            | N., Kuruttukulam, |     | A.     | V., Lin,  | M.  | A., Mandlekar, |               | A., |
| --------------- | --- | ------------------------- | ---------------- | --- | -------- | ---------- | ----------------- | --- | ------ | --------- | --- | -------------- | ------------- | --- |
| R., andNeumann, |     | G.                        | Opentheblackbox: |     |          | Step-based |                   |     |        |           |     |                |               |     |
|                 |     |                           |                  |     |          |            | Patzwaldt,        | K., | Welsh, | J., Zhao, | H., | Anes,          | F., Lafleche, |     |
| policy updates  |     | for temporally-correlated |                  |     | episodic | rein-      |                   |     |        |           |     |                |               |     |
J.-F.,Moe¨nne-Loccoz,N.,Park,S.,Stepinski,R.,Gelder,
| forcementlearning.                   |     | InTheTwelfthInternationalConfer- |     |     |           |     |                |             |             |             |            |                 |       |        |
| ------------------------------------ | --- | -------------------------------- | --- | --- | --------- | --- | -------------- | ----------- | ----------- | ----------- | ---------- | --------------- | ----- | ------ |
|                                      |     |                                  |     |     |           |     | D. V., Amevor, |             | C., Carius, |             | J., Chang, | J.,             | Chen, | A. H., |
| enceonLearningRepresentations,2024a. |     |                                  |     |     | URLhttps: |     |                |             |             |             |            |                 |       |        |
|                                      |     |                                  |     |     |           |     | de Heras       | Ciechomski, |             | P., Daviet, |            | G., Mohajerani, |       | M.,    |
//openreview.net/forum?id=mnipav175N.
vonMuralt,J.,Reutskyy,V.,Sauter,M.,Schirm,S.,Shi,
Li,Z.,Chen,T.,Hong,Z.-W.,Ajay,A.,andAgrawal,P. Par- E.L.,Terdiman,P.,Vilella,K.,Widmer,T.,Yeoman,G.,
allelq-learning: Scalingoff-policyreinforcementlearn- Chen,T.,Grizan,S.,Li,C.,Li,L.,Smith,C.,Wiltz,R.,
ingundermassivelyparallelsimulation. InProceedings Alexis, K., Chang, Y., Chu, D., Fan, L. J., Farshidian,
of the International Conference on Machine Learning, F.,Handa,A.,Huang,S.,Hutter,M.,Narang,Y.,Pouya,
| 2023. |     |     |     |     |     |     | S., Sheng, | S., | Zhu, Y., | Macklin, | M., | Moravanszky, |     | A., |
| ----- | --- | --- | --- | --- | --- | --- | ---------- | --- | -------- | -------- | --- | ------------ | --- | --- |
11

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
Reist,P.,Guo,Y.,Hoeller,D.,andState,G. Isaaclab: A Rudin,N.,Hoeller,D.,Reist,P.,andHutter,M. Learning
gpu-acceleratedsimulationframeworkformulti-modal to walk in minutes using massively parallel deep rein-
robotlearning. arXivpreprintarXiv:2511.04831,2025. forcementlearning. InConferenceonRobotLearning,
| URLhttps://arxiv.org/abs/2511.04831. |     |     |     |     |     | pp.91–100.PMLR,2022. |     |     |     |     |     |
| ------------------------------------ | --- | --- | --- | --- | --- | -------------------- | --- | --- | --- | --- | --- |
Nusken,N.,Vargas,F.,Padhy,S.,andBlessing,D. Trans- Saharia,C.,Chan,W.,Saxena,S.,Li,L.,Whang,J.,Denton,
portmeetsvariationalinference: Controlledmontecarlo E.L.,Ghasemipour,K.,GontijoLopes,R.,KaragolAyan,
|             |                                       |     |     |     |     | B., Salimans, | T., Ho, | J., Fleet, | D. J., | and | Norouzi, M. |
| ----------- | ------------------------------------- | --- | --- | --- | --- | ------------- | ------- | ---------- | ------ | --- | ----------- |
| diffusions. | InTheTwelfthInternationalConferenceon |     |     |     |     |               |         |            |        |     |             |
LearningRepresentations: ICLR2024,2024. Photorealistictext-to-imagediffusionmodelswithdeep
|                   |                                        |               |     |          |            | language | understanding. | In  | Koyejo,  | S., Mohamed, | S.,       |
| ----------------- | -------------------------------------- | ------------- | --- | -------- | ---------- | -------- | -------------- | --- | -------- | ------------ | --------- |
| Otto, F., Becker, |                                        | P., Anh Vien, | N., | Ziesche, | H. C., and |          |                |     |          |              |           |
|                   |                                        |               |     |          |            | Agarwal, | A., Belgrave,  | D., | Cho, K., | andOh,       | A.(eds.), |
| Neumann,G.        | Differentiabletrustregionlayersfordeep |               |     |          |            |          |                |     |          |              |           |
AdvancesinNeuralInformationProcessingSystems,vol-
reinforcementlearning. InInternationalConferenceon ume35,pp.36479–36494.CurranAssociates,Inc.,2022.
LearningRepresentations,2021.
|     |     |     |     |     |     | Sa¨rkka¨, S. | and Solin, | A. Applied | stochastic |     | differential |
| --- | --- | --- | --- | --- | --- | ------------ | ---------- | ---------- | ---------- | --- | ------------ |
Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, equations,volume10. CambridgeUniversityPress,2019.
| J., Chanan, | G., | Killeen, | T., Lin, | Z., Gimelshein, | N., |     |     |     |     |     |     |
| ----------- | --- | -------- | -------- | --------------- | --- | --- | --- | --- | --- | --- | --- |
Schulman,J.,Levine,S.,Moritz,P.,Jordan,M.,andAbbeel,
| Antiga, | L., Desmaison, |     | A., Ko¨pf, | A., Yang, | E. Z., |     |     |     |     |     |     |
| ------- | -------------- | --- | ---------- | --------- | ------ | --- | --- | --- | --- | --- | --- |
DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, P. Trust region policy optimization. In Proceedings
S., Steiner, B., Fang, L., Bai, J., and Chintala, S. of the 32nd International Conference on International
ConferenceonMachineLearning-Volume37,ICML’15,
| Pytorch: | An imperative | style, | high-performance |     | deep |     |     |     |     |     |     |
| -------- | ------------- | ------ | ---------------- | --- | ---- | --- | --- | --- | --- | --- | --- |
learning library. In Wallach, H. M., Larochelle, H., pp.1889–1897.JMLR.org,2015.
Beygelzimer, A., d’Alche´-Buc, F., Fox, E. B., and Schulman, J., Wolski, F., Dhariwal, P., Radford, A.,
| Garnett,    | R. (eds.), | Advances   | in         | Neural Information |           |               |             |                        |        |              |       |
| ----------- | ---------- | ---------- | ---------- | ------------------ | --------- | ------------- | ----------- | ---------------------- | ------ | ------------ | ----- |
|             |            |            |            |                    |           | and Klimov,   | O. Proximal |                        | policy | optimization | algo- |
| Processing  | Systems    | 32: Annual | Conference |                    | on Neural |               |             |                        |        |              |       |
|             |            |            |            |                    |           | rithms, 2017. | URL         | https://arxiv.org/abs/ |        |              |       |
| Information | Processing | Systems    | 2019,      | NeurIPS            | 2019,     | 1707.06347.   |             |                        |        |              |       |
December8-14,2019,Vancouver,BC,Canada,pp.8024–
https://proceedings. Schwarke,C.,Mittal,M.,Rudin,N.,Hoeller,D.,andHutter,
| 8035, | 2019. | URL |     |     |     |     |     |     |     |     |     |
| ----- | ----- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
neurips.cc/paper/2019/hash/ M. Rsl-rl: Alearninglibraryforroboticsresearch. arXiv
bdbca288fee7f92f2bfa9f7012727740-Abstract.preprintarXiv:2509.10771,2025.
html.
|     |     |     |     |     |     | Seo, Y., Sferrazza, | C., | Chen, | J., Shi, | G., Duan, | R., and |
| --- | --- | --- | --- | --- | --- | ------------------- | --- | ----- | -------- | --------- | ------- |
Peters,J.,Mu¨lling,K.,andAltu¨n,Y.Relativeentropypolicy Abbeel, P. Learningsim-to-realhumanoidlocomotion
|     |     |     |     |     |     | in15minutes, | 2025a. | URLhttps://arxiv.org/ |     |     |     |
| --- | --- | --- | --- | --- | --- | ------------ | ------ | --------------------- | --- | --- | --- |
search.InProceedingsoftheTwenty-FourthAAAIConfer-
enceonArtificialIntelligence,AAAI’10,pp.1607–1612. abs/2512.01996.
AAAIPress,2010a.
Seo,Y.,Sferrazza,C.,Geng,H.,Nauman,M.,Yin,Z.-H.,
Peters, J., Mulling, K., and Altun, Y. Relative entropy andAbbeel,P. Fasttd3: Simple,fast,andcapablerein-
|               |                                    |     |     |     |     | forcementlearningforhumanoidcontrol. |     |     |     | arXivpreprint |     |
| ------------- | ---------------------------------- | --- | --- | --- | --- | ------------------------------------ | --- | --- | --- | ------------- | --- |
| policysearch. | InProceedingsoftheAAAIConferenceon |     |     |     |     |                                      |     |     |     |               |     |
ArtificialIntelligence,volume24,pp.1607–1612,2010b. arXiv:2505.22642,2025b.
Sferrazza,C.,Huang,D.-M.,Lin,X.,Lee,Y.,andAbbeel,
| Psenka,M.,Escontrela,A.,Abbeel,P.,andMa,Y. |     |     |     |     | Learn- |     |     |     |     |     |     |
| ------------------------------------------ | --- | --- | --- | --- | ------ | --- | --- | --- | --- | --- | --- |
ing a diffusion model policy from rewards via q-score P. Humanoidbench: Simulatedhumanoidbenchmarkfor
whole-bodylocomotionandmanipulation,2024.
| matching. | arXivpreprintarXiv:2312.11752,2024. |     |     |     |     |     |     |     |     |     |     |
| --------- | ----------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Sohl-Dickstein,J.,Weiss,E.A.,Maheswaranathan,N.,and
Ren,A.Z.,Lidard,J.,Ankile,L.L.,Simeonov,A.,Agrawal,
|     |     |     |     |     |     | Ganguli,S. | Deepunsupervisedlearningusingnonequi- |     |     |     |     |
| --- | --- | --- | --- | --- | --- | ---------- | ------------------------------------- | --- | --- | --- | --- |
P.,Majumdar,A.,Burchfiel,B.,Dai,H.,andSimchowitz,
M. Diffusion policy policy optimization, 2024. URL librium thermodynamics. In Proceedings of the 32nd
InternationalConferenceonInternationalConferenceon
https://arxiv.org/abs/2409.00588.
MachineLearning-Volume37,ICML’15,pp.2256–2265.
| Richter,L.andBerner,J. |                                         | Improvedsamplingvialearned |     |     |     | JMLR.org,2015.            |     |     |         |        |            |
| ---------------------- | --------------------------------------- | -------------------------- | --- | --- | --- | ------------------------- | --- | --- | ------- | ------ | ---------- |
| diffusions.            | InInternationalConferenceonLearningRep- |                            |     |     |     |                           |     |     |         |        |            |
|                        |                                         |                            |     |     |     | Song, Y., Sohl-Dickstein, |     | J., | Kingma, | D. P., | Kumar, A., |
resentations2024,2024.
|     |     |     |     |     |     | Ermon,S.,andPoole,B. |     | Score-basedgenerativemod- |     |     |     |
| --- | --- | --- | --- | --- | --- | -------------------- | --- | ------------------------- | --- | --- | --- |
Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and eling through stochastic differential equations. In In-
Ommer,B. High-resolutionimagesynthesiswithlatent ternational Conference on Learning Representations,
diffusionmodels,2022. URLhttps://arxiv.org/ 2021. URLhttps://openreview.net/forum?
| abs/2112.10752. |     |     |     |     |     | id=PxTIG12RRHS. |     |     |     |     |     |
| --------------- | --- | --- | --- | --- | --- | --------------- | --- | --- | --- | --- | --- |
12

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
Sutton, R. S. Learning to predict by the methods Yang,L.,Huang,Z.,Lei,F.,Zhong,Y.,Yang,Y.,Fang,C.,
of temporal differences. Mach. Learn., 3(1):9–44, Wen,S.,Zhou,B.,andLin,Z. Policyrepresentationvia
August 1988. ISSN 0885-6125. doi: 10.1023/ diffusionprobabilitymodelforreinforcementlearning.
A:1022633531479. URL https://doi.org/10. arXivpreprintarXiv:2305.13122,2023.
1023/A:1022633531479.
|     |     |     |     |     |     | Zakka, | K., Tabanpour, | B.,           | Liao, | Q., Haiderbhai, | M.,           |
| --- | --- | --- | --- | --- | --- | ------ | -------------- | ------------- | ----- | --------------- | ------------- |
|     |     |     |     |     |     | Holt,  | S., Luo, J.    | Y., Allshire, | A.,   | Frey,           | E., Sreenath, |
Tao,S.,Xiang,F.,Shukla,A.,Qin,Y.,Hinrichsen,X.,Yuan,
X.,Bao,C.,Lin,X.,Liu,Y.,Chan,T.-k.,etal.Maniskill3: K., Kahrs, L. A., Sferrazza, C., Tassa, Y., and
|                  |          |            |     |     |               | Abbeel,P. | Mujocoplayground: |     | Anopen-sourceframe- |     |     |
| ---------------- | -------- | ---------- | --- | --- | ------------- | --------- | ----------------- | --- | ------------------- | --- | --- |
| Gpu parallelized | robotics | simulation |     | and | rendering for |           |                   |     |                     |     |     |
generalizable embodied ai. In Robotics: Science and work for gpu-accelerated robot learning and sim-to-
|     |     |     |     |     |     | real transfer., | 2025. | URL | https://github.com/ |     |     |
| --- | --- | --- | --- | --- | --- | --------------- | ----- | --- | ------------------- | --- | --- |
Systems,2025.
google-deepmind/mujoco_playground.
| Toussaint,M.   | Robottrajectoryoptimizationusingapproxi- |     |     |     |     |            |             |         |       |              |       |
| -------------- | ---------------------------------------- | --- | --- | --- | --- | ---------- | ----------- | ------- | ----- | ------------ | ----- |
|                |                                          |     |     |     |     | Zhang, T., | Su, S., Yu, | C., and | Wang, | Y. Reinflow: | Fine- |
| mateinference. | InProceedingsofthe26thannualinter-       |     |     |     |     |            |             |         |       |              |       |
tuningflowmatchingpolicywithonlinereinforcement
nationalconferenceonmachinelearning,pp.1049–1056,
|     |     |     |     |     |     | learning. | arXivpreprintarXiv:2505.22094,2026. |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --------- | ----------------------------------- | --- | --- | --- | --- |
2009.
Zhou,H.,Blessing,D.,Li,G.,Celik,O.,Jia,X.,Neumann,
Vargas, F., Grathwohl, W. S., and Doucet, A. Denoising G.,andLioutikov,R. Variationaldistillationofdiffusion
| diffusionsamplers. |     | InTheEleventhInternationalCon- |     |     |     |          |              |             |     |          |           |
| ------------------ | --- | ------------------------------ | --- | --- | --- | -------- | ------------ | ----------- | --- | -------- | --------- |
|                    |     |                                |     |     |     | policies | into mixture | of experts. |     | Advances | in Neural |
ferenceonLearningRepresentations,2023. InformationProcessingSystems,37:12739–12766,2024.
Vaswani,A.,Shazeer,N.,Parmar,N.,Uszkoreit,J.,Jones, Ziebart,B.D.,Maas,A.L.,Bagnell,J.A.,Dey,A.K.,etal.
L.,Gomez,A.N.,Kaiser,L.,andPolosukhin,I.Attention Maximum entropy inverse reinforcement learning. In
isallyouneed. InProceedingsofthe31stInternational Aaai,volume8,pp.1433–1438.Chicago,IL,USA,2008.
ConferenceonNeuralInformationProcessingSystems,
| NIPS’17,             | pp. 6000–6010,  | Red                | Hook, | NY, | USA, 2017.  |     |     |     |     |     |     |
| -------------------- | --------------- | ------------------ | ----- | --- | ----------- | --- | --- | --- | --- | --- | --- |
| CurranAssociatesInc. |                 | ISBN9781510860964. |       |     |             |     |     |     |     |     |     |
| Voelcker,            | C., Brunnbauer, | A., Hussing,       |       | M., | Nauman, M., |     |     |     |     |     |     |
Abbeel,P.,Eaton,E.,Grosu,R.,massoudFarahmand,A.,
| andGilitschenski,I. |                           | Relativeentropypathwisepolicyop- |     |     |     |     |     |     |     |     |     |
| ------------------- | ------------------------- | -------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| timization,2025.    | URLhttps://arxiv.org/abs/ |                                  |     |     |     |     |     |     |     |     |     |
2507.11019.
| Wang, Y.,                             | Wang, L., Jiang, | Y.,         | Song, | X., Wang,     | W., Zou,      |     |     |     |     |     |     |
| ------------------------------------- | ---------------- | ----------- | ----- | ------------- | ------------- | --- | --- | --- | --- | --- | --- |
| W., Liu,                              | T., Xiao,        | L., Wu, J., | Duan, | J.,           | et al. Diffu- |     |     |     |     |     |     |
| sionactor-criticwithentropyregulator. |                  |             |       | arXivpreprint |               |     |     |     |     |     |     |
arXiv:2405.15177,2024.
| Wang,Z.,Hunt,J.J.,andZhou,M. |     |     | Diffusionpoliciesasan |     |     |     |     |     |     |     |     |
| ---------------------------- | --- | --- | --------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
expressivepolicyclassforofflinereinforcementlearning.
InInternationalConferenceonLearningRepresentations,
2023.
| Xiang, F., | Qin, Y., Mo, | K., Xia, | Y., Zhu, | H., | Liu, F., Liu, |     |     |     |     |     |     |
| ---------- | ------------ | -------- | -------- | --- | ------------- | --- | --- | --- | --- | --- | --- |
M.,Jiang,H.,Yuan,Y.,Wang,H.,Yi,L.,Chang,A.X.,
| Guibas,                      | L. J., and Su, | H. SAPIEN:  |                     | A simulated | part-   |     |     |     |     |     |     |
| ---------------------------- | -------------- | ----------- | ------------------- | ----------- | ------- | --- | --- | --- | --- | --- | --- |
| basedinteractiveenvironment. |                |             | InTheIEEEConference |             |         |     |     |     |     |     |     |
| on Computer                  | Vision         | and Pattern | Recognition         |             | (CVPR), |     |     |     |     |     |     |
June2020.
| Xie,Z.,Zhang,Q.,Yang,F.,Hutter,M.,andXu,R. |               |                             |     |           | Sim- |     |     |     |     |     |     |
| ------------------------------------------ | ------------- | --------------------------- | --- | --------- | ---- | --- | --- | --- | --- | --- | --- |
| plepolicy                                  | optimization. | InForty-secondInternational |     |           |      |     |     |     |     |     |     |
| ConferenceonMachineLearning,2025.          |               |                             |     | URLhttps: |      |     |     |     |     |     |     |
//openreview.net/forum?id=SG8Yx1FyeU.
13

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
A.DerivationofTrajectoryKLUpperBound
TheKLdivergencebetweenthemarginaldistributionsofthecurrentandoldpolicytoEq.14
|     | (cid:18) |          |             | (cid:19) |          |            |         |     |     |     |     |     |      |
| --- | -------- | -------- | ----------- | -------- | -------- | ---------- | ------- | --- | --- | --- | --- | --- | ---- |
|     |          |          |             |          | (cid:90) |            | π ⃗ (a0 | |s) |     |     |     |     |      |
|     | D π ⃗    | (a0 |s)| | π0(a0 ⃗ |s) | =        | π ⃗      | (a0 |s)log | old     | da0 |     |     |     |     | (26) |
|     | KL old   |          | θ           |          | old      |            |         |     |     |     |     |     |      |
|     |          |          |             |          |          |            | π ⃗ (a0 | |s) |     |     |     |     |      |
θ
|     |     |     |       |              | (cid:90)     |           | (cid:18)    |           |          |           |        | (cid:19)         |      |
| --- | --- | --- | ----- | ------------ | ------------ | --------- | ----------- | --------- | -------- | --------- | ------ | ---------------- | ---- |
|     |     |     |       |              |              |           |             | π ⃗ (a0:N | |s)      | π ⃗ (a1:N | |a0,s) |                  |      |
|     |     |     |       |              | = π          | ⃗ (a0:N   | |s)log      | old       |          | θ         |        | da0:N            | (27) |
|     |     |     |       |              |              | old       |             | (a0:N     |          | (a1:N     | |a0,s) |                  |      |
|     |     |     |       |              |              |           |             | π ⃗ θ     | |s)      | π ⃗ old   |        |                  |      |
|     |     |     |       |              |              | (cid:18)  |             |           |          | (cid:19)  |        |                  |      |
|     |     |     |       |              |              | π0:N(a0:N |             | (a0:N     |          |           |        |                  |      |
|     |     |     |       |              | =D           | ⃗         | |s)||       | π ⃗       | |s)      |           |        |                  | (28) |
|     |     |     |       |              | KL           | old       |             | θ         |          |           |        |                  |      |
|     |     |     |       |              |              | (cid:20)  | (cid:18)    |           |          |           |        | (cid:19)(cid:21) |      |
|     |     |     |       |              | −E           | D         | π1:N(a1:N ⃗ |           | |a0,s)|| | π ⃗ (a1:N | |a0,s) | ,                | (29) |
|     |     |     |       |              | πold(a0|s) ⃗ |           | KL old      |           |          | θ         |        |                  |      |
|     |     |     | πθ(a0 | πθ(a0:N|s) ⃗ |              |           |             |           |          |           |        |                  |      |
whereweusedtheidentity ⃗ | s) = inEq.27. BecausetheKLis≥ 0weobtainanupperbound. An
πθ(a1:N|a0,s) ⃗
alternativeapproachconsidersapplyingthedataprocessinginequality(Cover,1999).
Remark. Equation (29) shows that the gap between the true marginal KL (left-hand side) and our upper bound, i.e.,
thejointtrajectoryKL(firsttermontheright-handside),ispreciselygivenbytheconditionalKL(secondtermonthe
right-handside). Ifthistermiszero,theboundistight. However,forstochasticdiffusionpoliciesconsideredinourwork,
thistermisgenerallynonzero,sotightnessisdifficulttocharacterizeinfullgenerality. Nevertheless,weempiricallyshowed
inSection6,avalidupperboundonthemarginalKL(Equation(28))issufficient. ThisisreflectedinFig.4(Left),where
overlystrictbounds(ϵ=0.01)leadtoslowupdates,butmoderatevaluesofϵ∈[0.1,0.4]yieldstrongperformance. More
broadly,TruDiexhibitsrobustbehavioracrossawiderangeofϵvalues(Fig.4),suggestingthattheproposedtrajectoryKL
upperboundiseffectiveinpractice.
B.ExperimentDetails
|     |     |     |     |     |     | MuJoCo | Playground |     |     |     |     | HumanoidBench |     |
| --- | --- | --- | --- | --- | --- | ------ | ---------- | --- | --- | --- | --- | ------------- | --- |
We evaluate TruDi on four distinct environment suites: (Zakka et al., 2025),
(Sferrazzaetal.,2024),IsaacLab(Mittaletal.,2025),andManiSkill3(Taoetal.,2025). Thesebenchmarkswereselected
tocomprehensivelytestthealgorithm’scapabilityacrossstandardcontinuouscontrol,high-DoFhumanoidlocomotion,
rough-terrainnavigation,andcontact-richmanipulation.
B.1.MuJoCoPlayground
WeutilizetheMuJoCoXLA(MJX)implementationprovidedbyMuJoCoPlayground(Zakkaetal.,2025),whichallowsfor
massiveparallelizationonGPU.Weevaluateontwodistinctsubsets: theclassicDeepMindControl(DMC)Suiteandthe
modernHumanoidJoysticktasks.
DeepMindControlSuite. Weevaluateonacomprehensivesetof20taskscoveringawiderangeofdimensionalityand
difficulty. Theselectionincludesbothdenseandsparserewardvariantstoexplicitlytestexplorationcapabilities:
• Locomotion(7tasks): Cheetah Run,Fish Swim,Hopper Hop/Stand,andWalker Run/Stand/Walk.
• Classic Control & Manipulation (13 tasks): Acrobot Swingup, Ball In Cup, Cartpole
Balance/Swingup, Finger Spin, Finger Turn Easy/Hard, Pendulum Swingup, and Reacher
Easy/Hard.
AcrobotSwingupSparse,
| • Sparse | Variants |     | (included | above): |     | We  | explicitly |     | include |     |     |     |     |
| -------- | -------- | --- | --------- | ------- | --- | --- | ---------- | --- | ------- | --- | --- | --- | --- |
CartpoleBalanceSparse,andCartpoleSwingupSparsetotestexplorationinsparse-rewardsettings.
Observation&ActionSpaces: ThestatespaceS consistsofproprioceptivedata(jointpositions,velocities)andtask-specific
features(e.g., targetcoordinates). TheactionspaceArangesfrom|A| = 1(Pendulum)to|A| = 6 (Walker/Cheetah),
normalizedto[−1,1]. Reward: Weusethestandarddenserewardsdefinedinthesuite,whichgenerallycombineavelocity
| trackingtermR |     | withsmallcontrolregularizationpenalties|u|2. |     |     |     |     |     |     |     |     |     |     |     |
| ------------- | --- | -------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
track
14

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
HumanoidLocomotion(G1&T1). WeevaluatetheJoysticktasksonFlatandRoughterrainsusingtwomodern
humanoidrobots: theUnitreeG1(29DoF)andtheBoosterT1.
• Objective: Theagentmusttrackarandomizedcommandvectorc=(v ,v ,ω )specifyingtargetlinearandangular
x y z
velocities.
• Observation: TheobservationspaceS ∈R≈60−70includesjointpositionsandvelocities,baselinear/angularvelocity,
theprojectedgravityvector,andthecommandhistory.
• Reward:Therewardisdefinedasaproductr =r ·r . Ther termencouragesmatchingthecommand
t tracking penalty tracking
velocity,whiler minimizesenergyconsumptionandjointjerktopromotesmooth,transferablegaits.
penalty
B.2.HumanoidBench
WeevaluateonHumanoidBench(Sferrazzaetal.,2024),utilizingtheh1handvariantoftheUnitreeH1robot. Thissetup
presentsasignificantlyharderchallengethanstandardlocomotionbenchmarks,asitrequiresthepolicytosimultaneously
managewhole-bodybalance,locomotion,andfine-graineddexterousmanipulation.
Tasks. Weevaluateonacomprehensivesuiteof30tasksspanningthreedistinctbehavioralcategories. Thisdiverseset
teststheagent’sabilitytogeneralizeacrossvaryingdynamicrequirements:
• Locomotion & Agility (13 tasks): walk, run, stand, crawl, hurdle, stair, slide, maze, pole,
balance simple/hard,andsit simple/hard.
• Whole-Body Manipulation (12 tasks): push, reach, truck, package, cabinet, door, window, room,
kitchen,basketball,andbookshelf simple/hard.
• Dexterous Manipulation (5 tasks): Fine-motor tasks including cube, spoon, powerlift, and
insert normal/small.
Spaces. Thestatespaceishigh-dimensional(S ∈R≈60−90),consistingoftherootstate(orientation,velocity),full-body
jointstates,andtask-specificfeaturessuchasobjectposes. Crucially,theactionspaceisA∈R61,controllingboththe19
actuatedjointsofthehumanoidbodyandthe42degreesoffreedomofthedexteroushands. Thisvastactionspacemakes
theexplorationproblemparticularlyacute,validatingtheneedforthemaximumentropyformulationinTruDi.
Reward. Weutilizethestandardizedmultiplicativerewardfunctionprovidedbythebenchmark: r =r ·r ·r .
t track energy alive
Thisstructureactsasasoftconstraint,ensuringthattheagentmustmaintainstability(r )andenergyefficiencywhile
alive
maximizingtaskprogress(r ).
track
B.3.IsaacLab
WeevaluatetherobustnessanddexterityoflearnedpoliciesusingIsaacLab(Mittaletal.,2025), anOmniverse-based
simulationframework. Ourevaluationcoverstwodistinctdomains: rough-terrainhumanoidlocomotionandhigh-DoF
dexterousin-handmanipulation.
Humanoid Locomotion. We evaluate locomotion on four primary tasks utilizing the Unitree G1 and H1 robots:
Isaac-Velocity-Flat-G1-v0, Isaac-Velocity-Rough-G1-v0, Isaac-Velocity-Flat-H1-v0, and
Isaac-Velocity-Rough-H1-v0.
• Terrain: WhileFlattasksoperateonaplane,theRoughvariantsutilizeproceduralterraingeneration,presenting
slopes,stairs,anddiscreteobstaclesthatrequirerobustrecoverybehaviors.
• Spaces: The state space is S ∈ R48 for flat terrain. For rough terrain, this expands to S ∈ R235 by including a
187-dimensionalheight-scanforlocalpathplanning. TheactionspaceconsistsofcontinuousPDpositiontargets(23
DoFforG1,19DoFforH1).
• Reward:Weemployadenserewardfunctiontrackinglinear/angularvelocitycommandswhilepenalizingjointtorques,
accelerations,andunstablebaseorientations.
15

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
Dexterous Manipulation. We evaluate fine-grained contact control on two in-hand reorientation tasks:
Isaac-Repose-Cube-Allegro-Direct-v0andIsaac-Repose-Cube-Shadow-Direct-v0.
• Objective: Theagentcontrolsamulti-fingeredrobotichand(4-fingeredAllegroHandor5-fingeredShadowHand)to
rotateacubetoarandomlysampledtargetorientation.
• Spaces: Theobservationspaceincludesthehand’sjointpositionsandvelocities,theobject’scurrentpose(position
andquaternion),andthetargetorientation. Theactionspacecontrolsthehand’sactuatedjoints(16DoFforAllegro,24
DoFforShadowHand),presentingachallenginghigh-dimensionalcontinuouscontrolproblemwithfrequentcontact
discontinuities.
B.4.ManiSkill3
Weevaluatefine-grainedroboticmanipulationcapabilitiesusingManiSkill3(Taoetal.,2025),aGPU-parallelizedsimulator
builtontheSAPIENengine(Xiangetal.,2020). Unlikestandardrigid-bodybenchmarks,ManiSkill3emphasizescontact-
rich,physicalinteractionwithdiverseobjectgeometries. Weevaluateonacustomsuiteof13tasksutilizingtheFranka
EmikaPandaarm.
Tasks. Theselectedtaskscoveraspectrumofmanipulationchallenges,rangingfrombasicpick-and-placetohigh-precision
assemblyandmulti-agentcoordination:
• StandardManipulation: PickCube,StackCube,PokeCube,PullCube,PushCube,andRollBall.
• Precision&Assembly: LiftPegUpright,PlaceSphere,PlugCharger,andthetrajectory-centricPushT.
• ToolUse: PullCubeTool,wheretheagentmustgraspanintermediatetooltomanipulateatargetobjectoutof
reach.
• Multi-RobotCoordination:TwoRobotPickCubeandTwoRobotStackCube,requiringthecoordinationoftwo
independentrobotarms(16DoFtotal)tosolveasharedobjective.
Spaces. ThestatespaceS ∈R40+generallycomprisesrobotproprioception(jointpositions,velocities,gripperwidth)
andground-truthobjectstates(pose,linear/angularvelocities). TheactionspaceAutilizesdeltajointpositioncontrol
(normalized∆q ∈[−1,1]),whichhasbeenshowntominimizetheSim2Realgap(Taoetal.,2025):
• Single-Arm: A∈R8(7armjoints+1gripper).
• Dual-Arm: A∈R16(concatenatedcontrolsforbothrobots).
Reward. Weutilizethestandardizeddenserewardfunctionsprovidedbythebenchmark. Thesetypicallyconsistofa
reachingterm(distancetoobject),amanipulationterm(distancetotargetpose),andbinarysuccessindicatorstoguide
explorationinsparse-contactphases.
B.5.Baselines
WecompareTruDiagainstthefollowingstate-of-the-artbaselines,coveringstandardon-policymethods,anddiffusion/flow
basedpoliciesapproaches:
PPO(ProximalPolicyOptimization)(Schulmanetal.,2017): Asthestandardon-policyalgorithmforcontinuouscontrol,
PPOrefinesthepolicygradientobjectivebyclippingtheprobabilityratiotoatrustregion,ensuringmonotonicimprovement.
WeusethehighlyoptimizedimplementationfromRSLRL(Schwarkeetal.,2025),parameterizingthepolicyasadiagonal
Gaussiandistributionwherethemeanandstandarddeviationareoutputbytheactornetwork. Valuetargetsarecomputed
usingGeneralizedAdvantageEstimation(GAE),andthenetworkistrainedviatheAdamoptimizer.
SPO(SimplePolicyOptimization)(Xieetal.,2025): Thisnovelunconstrainedfirst-orderalgorithmisdesignedtoenforce
trustregionconstraintsmoreeffectivelythanPPO’shardclipping. SPOemploysaspecializedobjectivethatimposesasoft
constraintontheprobabilityratiodeviation,dynamicallyscaledbythemagnitudeoftheadvantageestimates. Specifically,
16

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
thepolicylossisformulatedasE[r (θ)Aˆ − |Aˆ t|(r (θ)−1)2],whichpenalizeslargedeviationsfromthebehaviorpolicy
t t 2ϵ t
withoutzeroingoutgradients(unlikeclipping). WeutilizetheofficialimplementationandadaptitontopoftheRSLRL
PPOframeworkwithGAEandAdam,usinganMLP-baseddiagonalGaussianparameterizationtoensureafaircomparison
withthePPObaseline.
FPO(FlowPolicyOptimization)(McAllisteretal.,2025): Anon-policyformulationthatintegratesflowmatchingintothe
policygradientframework. FPOcircumventstheintractabilityofexactlikelihoodcomputationinflow-basedmodelsby
castingpolicyoptimizationasmaximizinganadvantage-weightedratioderivedfromtheconditionalflowmatchingloss.
ThisobjectiveisoptimizedwithinaPPO-styleclippingframework. Weusetheofficialimplementation,parameterizingthe
vectorfieldwithanMLP.
DPPO (Diffusion Policy Policy Optimization) (Ren et al., 2024): A systematic framework for fine-tuning diffusion-
basedpoliciesusingon-policyRL.DPPOadaptsthePPOobjectivetodiffusionmodelsbyparameterizingthepolicyas
aconditionaldiffusionmodelateachdenoisingstep. Toenableefficientonlinetraining,weutilizetheofficialcodebase
andimplementittopoftheRSLRLPPOframework,parameterizingthediffusionbackboneasanMLPwithsinusoidal
timestepembeddings. ThepolicyisoptimizedusingAdamwithalearningratedecayschedule,whilethecriticremainsa
standardMLPtrainedtominimizetemporaldifferenceerror.
REPPO(RelativeEntropyPathwisePolicyOptimization)(Voelckeretal.,2025): Anon-policyalgorithmthatenables
theuseoflow-variancepathwisegradients(reparameterizationtrick)bytrainingacriticonon-policydata,stabilizedviaa
relativeentropy(KL)trust-regionconstraint. Thisservesasacriticalablation: bycomparingGaussian-REPPOagainstour
diffusion-basedmethod,weisolatetheperformancegainsattributabletotheexpressivityofthegenerativeparameterization
fromthosederivedfromtheunderlyingpathwiseoptimizationobjective.
DIME (Diffusion-Based Maximum Entropy RL) (Celik et al., 2025): The state-of-the-art off-policy algorithm for
diffusionpolicies. DIMEextendsthestandardMaxEntframeworktodiffusionmodelsbyderivingatractablelowerbound
onthepolicyentropy,allowingforprincipledexplorationwithoutad-hocregularizers. WeutilizeidenticalMLPbackbones
forDIMEasinourproposedmethodtoremoveconfoundingfactorsrelatedtonetworkarchitecture.
C.ImplementationandTrainingDetails
Weprovideacomprehensiveoverviewofthenetworkarchitectures,trainingprocedures,andhyperparametersusedfor
TruDi. OurimplementationleveragesboththeJAX(Bradburyetal.,2018)andPyTorch(Paszkeetal.,2019)frameworksto
maximizecompatibilityandtrainingthroughput.
Network Architectures. The diffusion policy π (a|s) is parameterized as a conditional noise prediction network
θ
ϵ (x ,t,s). Following the design principles in DIME (Celik et al., 2025), we utilize a Multi-Layer Perceptron (MLP)
θ t
adaptedforlow-dimensionalstate-actionspaces,departingfromtheU-Netarchitecturestypicallyusedinimagegeneration.
Thenetworkconditionsonthestatesandthediffusiontimestept. WeencodetusingsinusoidalFourierfeatureswhichis
thesameasin(Vaswanietal.,2017)followedbya2-layerMLPprojection. Thestates,noisyactionx ,andtimeembedding
t
areconcatenatedandpassedthrougharesidualbackboneconsistingof3hiddenlayerswith512unitseachandGeLU
activations. WeapplyLayerNormalization(Baetal.,2016)totheinputsofeachresidualblocktostabilizetrainingdeep
diffusionpriors.
For the value function, we adopt the specific architecture proposed in REPPO (Voelcker et al., 2025) to ensure stable
pathwisegradientpropagation. ThecriticQ (s,a)isparameterizedasa3-layerMLP(2hiddenlayers)with512hidden
ϕ
unitsandReLUactivations. Crucially,weapplyLayerNormalization(Baetal.,2016)tothefirsthiddenlayerofthecritic.
Thisnormalizationpreventsthescaleofthevaluegradientsfromdiverging,whichisessentialformaintainingthetrust
regionwithoutaggressivegradientclipping.
Forthevaluefunction,wefollowthedesignproposedinREPPO(Voelckeretal.,2025)toensurestablepathwisegradient
propagation. The critic Q (s,a) is parameterized as a 3-layer MLP with 512 hidden units and SiLU activations. To
ϕ
accuratelymodelthevalueuncertainty,weemployadistributionalheadwithasupportsizeof151bins. Crucially,consistent
withtheREPPOarchitecture,weapplyLayerNormalizationtothefirsthiddenlayerofthecritictopreventvaluegradient
scalingissues.
17

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
TrainingProcedure. Trainingproceedsinanon-policyfashion. Ineachiteration,wecollecttrajectoriesbyrollingoutthe
currentdiffusionpolicyinparallelenvironments. ActionsaregeneratedusingtheDIMEscheduler(Celiketal.,2025)with
K =8denoisingsteps. Wenormalizeenvironmentobservationsusingonlinerunningstatistics(meanandvariance),which
areupdatedduringrolloutsandfrozenduringgradientupdates.
FollowingthetrainingrecipeofREPPO(Voelckeretal.,2025),weutilizeTD(λ)(Sutton,1988)tocomputetargetsforthe
critic,ratherthanGeneralizedAdvantageEstimation(GAE).Specifically,wecalculatetheentropy-augmentedλ-returnGλ
t
toserveastheregressiontargetforthevaluefunction. Thisformulationeffectivelybalancesthebias-variancetradeoffinthe
targetestimateswithoutrequiringaseparateadvantagecomputation. Thepolicyisthenupdatedtomaximizethelearned
Q-valueviapathwisegradients,subjecttoatrust-regionconstraintwheretheintractableentropytermisapproximatedvia
thediffusiontrainingloss.
HyperparametersandResources. WeusetheAdamoptimizerforboththeactorandcriticnetworks. Table3summarizes
thecorehyperparametersusedacrosstheMuJoCoPlaygroundandHumanoidBenchexperiments. Allexperimentswere
conductedonahigh-performancecomputingclusterequippedwithNVIDIAA100(80GB)andH100GPUs.
Table3.HyperparametersforTruDi.
| Parameter | Value |     |     |
| --------- | ----- | --- | --- |
GeneralSettings
| TotalTimesteps(Locomotion)   | 5×107–3×108 |     |     |
| ---------------------------- | ----------- | --- | --- |
| TotalTimesteps(Manipulation) | 5×107–3×108 |     |     |
| NumEnvironments              | 2048–4096   |     |     |
| RolloutLength                | 128         |     |     |
| DiscountFactorγ              | 0.99        |     |     |
| GAEλ                         | 0.95        |     |     |
DiffusionPolicy(Actor)
| Architecture    | ResidualMLP+LayerNorm |         |          |
| --------------- | --------------------- | ------- | -------- |
| HiddenLayers    | 3                     |         |          |
| HiddenDimension | 512                   |         |          |
| TimeDimension   | 32                    |         |          |
| Activation      | GeLU                  |         |          |
| DiffusionStepsT | 8                     |         |          |
| NoiseSchedule   | Cosine(β              | =10−4,β | =2×10−2) |
|                 |                       | min     | max      |
ValueFunction(Critic)
| Architecture     | MLP+LayerNorm |     |     |
| ---------------- | ------------- | --- | --- |
| HiddenLayers     | 3             |     |     |
| HiddenDimension  | 512           |     |     |
| Activation       | GeLU          |     |     |
| Ensemble/BinSize | 256           |     |     |
Optimization
| Optimizer | Adam |     |     |
| --------- | ---- | --- | --- |
3×10−4
ActorLearningRate
3×10−4
CriticLearningRate
| Mini-batchSize | 2048 |     |     |
| -------------- | ---- | --- | --- |
| NumEpochs      | 8    |     |     |
| TrustRegionϵ   | 0.1  |     |     |
D.Multi-ModalValidationTasks
To highlight the multi-modal solution generation capabilities of TruDi, we design two illustrative tasks: Push-T and
StackCube. Thesetasksarespecificallyengineeredtopossesssymmetricsolutions,allowingustotestwhetherthepolicy
canlearnandrepresentmultipledistinctgeometricmodessimultaneously.
18

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
D.1.Push-TTask
InthePush-Ttask,therobotmustrotateaT-shapedblockπradians(180degrees)tomatchagoalorientation. Thetask
is designed with inherent geometric symmetry: from a neutral starting position, rotating the block either clockwise or
counter-clockwiseconstitutesavalidandoptimalsolution. Auni-modalpolicy(e.g.,Gaussian)oftenaveragesthesemodes,
resultinginfailure(e.g.,gettingstuckinthemiddle),whereasamulti-modalpolicyshouldbeabletocommittoonespecific
direction.
D.1.1.REWARDDESIGN
We implement these environments as modified versions of the standard Push-T task from the ManiSkill simulation
framework(Taoetal.,2025),specificallyadaptedtohighlightmulti-modalsolutioncapabilities.
PushT-Train(TrainingEnvironment). Toensurerobustpolicylearning,thetrainingenvironmentfeaturesfullrandomiza-
tion. BoththeT-shapedblockandthegoalpositionareinitializedrandomlywithintheworkspacebounds(x∈[−0.3,0.1]m,
y ∈[−0.3,0.2]m),withrandomZ-axisrotationsθ ∈[0,2π].
Weemployadense,shapedrewardfunctionr =r +r +r (maxvalue3.0),consistingofthreecomponents:
rot pos tcp
1. RotationAlignment:
1
(cid:18)
cos(θ −θ )+1
(cid:19)2
r = block goal (30)
rot 2 2
whereθdenotestheZ-axisrotationinradians. Thesquaringoperationamplifiesrewardsasthealignmentapproaches
perfection.
2. PositionAlignment:
1
r = (1−tanh(5∥p −p ∥ ))2 (31)
pos 2 block goal 2
wherep∈R2denotesthe2Dposition.
3. ManipulationGuidance:
1 (cid:113)
r = 1−tanh(5∥p −p ∥ ) (32)
tcp 20 tcp block 2
Thissmallshapingtermencouragesthetoolcenterpoint(TCP)toremainclosetotheblock.
SuccessCriterion: Successisdefinedas≥90%intersectionareabetweentheblockandgoalfootprints.
PushT-Test(Multi-ModalEvaluation). Wedesignadeterministictestenvironmenttoisolatemulti-modaldecision-
making. The goal is fixed at the workspace center with zero rotation, and the block is initialized at the same position
butrotatedexactlyπ radians. Crucially,therewardfunctionisrotation-symmetric: rotatingby+θ (clockwise)or−θ
(counter-clockwise)yieldsidenticalrewards. ThissymmetryenablesustoquantitativelyanalyzewhetherTruDicanmodel
thebimodaldistributionofvalidtrajectories.
D.2.StackCubeTask
Tofurtherevaluatemulti-modalityinacontact-richmanipulationsetting,weextendthestandardstackingtask. Inoursetup,
twocubes(RedandBlue)areplacedinthescene. Thegoalissimplytostackonecubeontopoftheother. Thiscreatestwo
validgeometricmodes: Red-on-BlueorBlue-on-Red.
D.2.1.REWARDDESIGN
WeimplementthistaskbyextendingtheManiSkill(Taoetal.,2025)stackingenvironment.
StackCube-Train(TrainingEnvironment). Duringtraining,theenvironmentisfullyrandomizedtopromotegeneral-
ization. TheRedcube(CubeA)andBluecube(CubeB)spawnatrandomXYpositions,andthespecificstackinggoal
(A-on-BorB-on-A)israndomlyselectedperepisode. Thedenserewardfunctionconsistsoffivestages(maxvalue8.0):
19

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
(a)InitialPosition (b)Mode1: Clockwise (c)Mode2: Counter-Clockwise
Figure7.Push-TMulti-ModalTask.TheagentmustrotatetheT-blockπradians.Thetaskadmitstwosymmetricsolutions(modes),
requiringthepolicytocommittoonedirectionratherthanaveragingthem.
| 1. Reaching(Stage1): | Guidestheend-effectortothenearestcube: |         |                |             |     |     |      |
| -------------------- | -------------------------------------- | ------- | -------------- | ----------- | --- | --- | ---- |
|                      |                                        |         | r =2(1−tanh(5d |             | ))  |     | (33) |
|                      |                                        |         | reach          | tcp-nearest |     |     |      |
| whered               | =min(∥p                                | −p ∥,∥p | −p ∥).         |             |     |     |      |
| tcp-nearest          |                                        | tcp A   | tcp B          |             |     |     |      |
2. Placing(Stage2): Usesasymmetricmaximumoperatortoavoidbiasingthepolicytowardaspecificcubeorder:
|        |                                       |     | r place =max(r | A-on-B ,r B-on-A | )   |     | (34) |
| ------ | ------------------------------------- | --- | -------------- | ---------------- | --- | --- | ---- |
| wherer | encouragesmovingcubeXtothetopofcubeY. |     |                |                  |     |     |      |
X-on-Y
3. Release&Stability(Stage3): Oncestacked,additionaltermsr andr encouragetherobottoreleasethe
|     |     |     |     | ungrasp | static |     |     |
| --- | --- | --- | --- | ------- | ------ | --- | --- |
objectandensurethestackisstable.
StackCube-Test (Multi-Modal Evaluation). The testing environment is deterministic and explicitly constructed to
challengethepolicy’smode-selectioncapability.
• Setup: CubeA(Red)isplacedatthefarleft(y =−0.35m)andCubeB(Blue)atthefarright(y =+0.35m).
• Challenge: The wide lateral separation (0.7m) creates two disjoint basins of attraction in joint space. A valid
policymustessentially”choose”betweenaleftwardtrajectory(stackRed-on-Blue)orarightwardtrajectory(stack
Blue-on-Red).
• Symmetry: Therewardfunctionremainsidenticaltothetrainingsetup. Theminoperatorinreachingandthemax
operatorinplacingensuretherewardlandscapeisperfectlysymmetric,allowingtheagenttodynamicallyselecteither
mode.
| D.3.EvaluationMetric: | BehaviorEntropy |     |     |     |     |     |     |
| --------------------- | --------------- | --- | --- | --- | --- | --- | --- |
Toquantitativelyevaluatethepolicy’sabilitytocoverbothsymmetricsolutions,weadopttheBehaviorEntropymetric
adaptedfromtheD3ILbenchmark(Jiaetal.,2024). Thismetricmeasuresthediversityofthebehaviorsbycomputingthe
entropyofthediscretemodedistributionachievedbythepolicy.
ForasetofN evaluationtrajectories,weclassifyeachtrajectoryτ intoabinarymodem∈{0,1}usingatask-specific
i
|     |     |     |     |     | (cid:80)N I(C(τ |     |     |
| --- | --- | --- | --- | --- | --------------- | --- | --- |
classifierC(τ ). Weestimatetheempiricalprobabilityofeachmodeaspˆ = 1 )=m).
| i   |     |     |     |     | m N i=1 | i   |     |
| --- | --- | --- | --- | --- | ------- | --- | --- |
Sinceourtaskscontainexactlytwodistinctmodes(|M|=2),wecalculatetheentropyusingthebase-2logarithm:
(cid:88)
|     |     |     | H =−     | pˆ log | (pˆ ) |     | (35) |
| --- | --- | --- | -------- | ------ | ----- | --- | ---- |
|     |     |     | behavior | m      | 2 m   |     |      |
m∈{0,1}
Thisformulationyieldsanentropyscoreintherange[0,1]. AscoreofH =1indicatesmaximumdiversity(aperfect
behavior
50/50splitbetweenmodes),whileH =0indicatesmodecollapse(thepolicyexecutesonlyonesolution).
behavior
20

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
| (a)InitialPosition |     | (b)Mode1: | RedonBlue | (c)Mode2: | BlueonRed |
| ------------------ | --- | --------- | --------- | --------- | --------- |
Figure8.StackCubeMulti-ModalTask.Twocubesareplacedfarapart.TheagentmustchoosetoeitherstackBlueonRed(Right-to-
Left)orRedonBlue(Left-to-Right).Gaussianpoliciesoftenfailbyaveragingthesedistincttrajectories.
ModeDefinitions. Weclassifythemodeofatrajectorybasedsolelyontheenvironmentstateatthefinaltimestep. The
specificcriteriaforourtasksare:
• Push-T(|M|=2): ModesaredistinguishedbythesignofthetotalZ-axisrotation∆θ(derivedfromtheblock’sfinal
quaternion):
| – Mode0(Counter-Clockwise): | ∆θ     | >0. |     |     |     |
| --------------------------- | ------ | --- | --- | --- | --- |
| – Mode1(Clockwise):         | ∆θ <0. |     |     |     |     |
• StackCube(|M|=2): Modesaredistinguishedbythefinalverticalarrangementofthecubes(whereh =0.04
cube
m):
| – Mode0(Blue-on-Red): | z >z          | +h .      |     |     |     |
| --------------------- | ------------- | --------- | --- | --- | --- |
|                       | blue red      | cube      |     |     |     |
| – Mode1(Red-on-Blue): | z red >z blue | +h cube . |     |     |     |
21

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
E.TruDiMainExperiments
E.1.Hyperparameters
Table4liststhe defaulthyperparametersused forthealgorithms. Wemaintain aconsistentarchitectureforgenerative
policieswhileadaptingsamplingbudgetstothespecificrequirementsofeachenvironment(Table5). Notethatforthe
Humanoid-Benchtasks,TruDiandREPPOuseareducedhiddendimensionof256,whileSPO,PPO,andDPPOusea
reducedhiddendimensionof128.
Table4.AlgorithmHyperparameters.Constantacrossallexperimentsunlessnoted.
| Parameter |     | TruDi(Ours) |     | REPPO | SPO |     | PPO | FPO | DPPO |
| --------- | --- | ----------- | --- | ----- | --- | --- | --- | --- | ---- |
ActorNetwork
| HiddenDim      |     | 512  |     | 512  | 256 |     | 256 | 32   | 256  |
| -------------- | --- | ---- | --- | ---- | --- | --- | --- | ---- | ---- |
| HiddenLayers   |     | 3    |     | 3    | 3   |     | 3   | 5    | 3    |
| Activation     |     | GeLU |     | GeLU | ELU |     | ELU | SiLU | Mish |
| Flow/DiffSteps |     | 8    |     | N/A  | N/A |     | N/A | 10   | 8    |
CriticNetwork
| CriticType   |     | Dist.(HL-Gauss) | Dist.(HL-Gauss) |         | MSE |     | MSE | MSE  | MSE  |
| ------------ | --- | --------------- | --------------- | ------- | --- | --- | --- | ---- | ---- |
| HiddenDim    |     | 512             |                 | 512     | 256 |     | 256 | 256  | 256  |
| HiddenLayers |     | 3               |                 | 3       | 3   |     | 3   | 5    | 3    |
| Ensemble/Bin |     | 151Bins         |                 | 151Bins | 1   |     | 1   | 1    | 1    |
| Activation   |     | GeLU            |                 | GeLU    | ELU |     | ELU | SiLU | Mish |
Optimization
| Optimizer   |     |        |     |        | Adam   |     |        |        |        |
| ----------- | --- | ------ | --- | ------ | ------ | --- | ------ | ------ | ------ |
| ActorLR     |     | 3×10−4 |     | 3×10−4 | 1×10−3 |     | 1×10−3 | 3×10−4 | 3×10−4 |
| CriticLR    |     | 3×10−4 |     | 3×10−4 | 1×10−3 |     | 1×10−3 | 3×10−4 | 3×10−4 |
| MaxGradNorm |     | 0.5    |     | 0.5    | 1.0    |     | 1.0    | 1.0    | 1.0    |
Constraints ϵ=0.1(KL) ϵ=0.1(KL) ϵ=0.2(Penalty) ϵ=0.2(Clip) 0.2(Clip) 0.2(Clip)
Table5.Task-SpecificConfigurations.Summaryofenvironmentsettings.Wealignthesamplingbudget(Envs×Horizon)anddiscount
factors(γ)tothespecificneedsofeachbenchmark.
|     | Benchmark        |     | TotalSteps | γ    | CriticRange | Sampling(Envs×Horizon) |          |     |     |
| --- | ---------------- | --- | ---------- | ---- | ----------- | ---------------------- | -------- | --- | --- |
|     | MuJoCo(DMC)      |     | 50M        | 0.99 | [0,150]     |                        | 1024×128 |     |     |
|     | MuJoCo(Humanoid) |     | 50M        | 0.97 | ±10         |                        | 1024×128 |     |     |
|     | IsaacLab         |     | 300M       | 0.97 | ±10         |                        | 4096×64  |     |     |
|     | ManiSkill3       |     | 50M        | 0.99 | ±15         |                        | 1024×128 |     |     |
|     | HumanoidBench    |     | 50M        | 0.99 | ±250        |                        | 128×128  |     |     |
F.Per-TaskLearningCurves
Inthissection,weprovidesampleefficiencycurvesperenvironment.
22

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
| TruDi(Ours) | REPPO | DIME(on-policydata) |     | FPO | SPO PPO DPPO |     |
| ----------- | ----- | ------------------- | --- | --- | ------------ | --- |
G1JoystickFlatTerrain T1JoystickFlatTerrain G1JoystickRoughTerrain T1JoystickRoughTerrain
nruteR edosipE ×101 nruteR edosipE ×101 nruteR edosipE ×101 nruteR edosipE ×101
3
3
| 3   | 3   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
|     |     |     | 2   |     | 2   |     |
| 2   | 2   |     |     |     |     |     |
| 1   |     |     | 1   |     | 1   |     |
1
| 0   |     |     | 0   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
|     | M 0 |     | M   |     | M 0 | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
Figure9.IQMEpisodeReturnofeachindividualMujocoPlaygroundHumanoidTasks.
| TruDi(Ours) | REPPO | DIME(on-policydata) |      | FPO | SPO PPO DPPO |     |
| ----------- | ----- | ------------------- | ---- | --- | ------------ | --- |
| ×102        | ×102  |                     | ×101 |     | ×102         |     |
nruteR edosipE nruteR edosipE nruteR edosipE nruteR edosipE 10
8
|     | 3   |     | 6   |     | 8   |     |
| --- | --- | --- | --- | --- | --- | --- |
6
6
|     | 2   |     | 4   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| 4   |     |     |     |     | 4   |     |
| 2   | 1   |     | 2   |     | 2   |     |
|     | M   |     | M   |     | M   | M   |
| 0   | 0   |     | 0   |     | 0   |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
| ×102 | ×102 |     | ×102 |     | ×102 |     |
| ---- | ---- | --- | ---- | --- | ---- | --- |
nruteR edosipE 10 nruteR edosipE 10 nruteR edosipE nruteR edosipE 8
8
| 8   | 8   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
|     |     |     | 6   |     | 6   |     |
| 6   | 6   |     |     |     |     |     |
|     |     |     | 4   |     | 4   |     |
| 4   | 4   |     |     |     |     |     |
| 2   | 2   |     | 2   |     | 2   |     |
| 0   | M 0 |     | M 0 |     | M 0 | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
| ×102 | ×102 |     | ×102 |     | ×102 |     |
| ---- | ---- | --- | ---- | --- | ---- | --- |
nruteR edosipE nruteR edosipE 10 nruteR edosipE 10 nruteR edosipE
| 8   | 8   |     | 8   |     | 8   |     |
| --- | --- | --- | --- | --- | --- | --- |
| 6   | 6   |     | 6   |     | 6   |     |
| 4   | 4   |     | 4   |     | 4   |     |
| 2   |     |     | 2   |     | 2   |     |
2
|     | M   |     | M   |     | M   | M   |
| --- | --- | --- | --- | --- | --- | --- |
| 0   | 0   |     | 0   |     | 0   |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
| ×102 | ×102 |     | ×102 |     | ×102 |     |
| ---- | ---- | --- | ---- | --- | ---- | --- |
nruteR edosipE nruteR edosipE nruteR edosipE nruteR edosipE 10
4
| 6   |     |     | 8   |     | 8   |     |
| --- | --- | --- | --- | --- | --- | --- |
3
|     |     |     | 6   |     | 6   |     |
| --- | --- | --- | --- | --- | --- | --- |
4
|     | 2   |     | 4   |     | 4   |     |
| --- | --- | --- | --- | --- | --- | --- |
| 2   | 1   |     | 2   |     | 2   |     |
|     | M   |     | M   |     | M   | M   |
| 0   | 0   |     | 0   |     | 0   |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
| ×102 | ×102 |     | ×102 |     | ×102 |     |
| ---- | ---- | --- | ---- | --- | ---- | --- |
nruteR edosipE 10 nruteR edosipE nruteR edosipE 10 nruteR edosipE 10
8
| 8   |     |     | 8   |     | 8   |     |
| --- | --- | --- | --- | --- | --- | --- |
| 6   | 6   |     | 6   |     | 6   |     |
| 4   | 4   |     | 4   |     | 4   |     |
| 2   | 2   |     | 2   |     | 2   |     |
| 0   | M 0 |     | M 0 |     | M 0 | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
Figure10.IQMEpisodeReturnofeachindividualMujocoPlaygroundDMCtasks.
23

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
|     |     | TruDi(Ours) |     |     | REPPO |     | DIME(on-policydata) |     |     |     | SPO | PPO |     |     |
| --- | --- | ----------- | --- | --- | ----- | --- | ------------------- | --- | --- | --- | --- | --- | --- | --- |
LiftPegUpright-v1 TwoRobotPickCube-v1 PickCube-v1 PlaceSphere-v1
|     | ×101 |     |     |     | ×101 |     |     |     | ×101 |     |     |     | ×101 |     |
| --- | ---- | --- | --- | --- | ---- | --- | --- | --- | ---- | --- | --- | --- | ---- | --- |
nruteR edosipE nruteR edosipE nruteR edosipE 4.0 nruteR edosipE
| 4.0 |     |     |     | 8.0 |     |     |     |     |     |     |     | 4.0 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.0 |     |     |     | 6.0 |     |     |     | 3.0 |     |     |     | 3.0 |     |     |
| 2.0 |     |     |     | 4.0 |     |     |     | 2.0 |     |     |     | 2.0 |     |     |
| 1.0 |     |     |     | 2.0 |     |     |     | 1.0 |     |     |     | 1.0 |     |     |
| 0   |     |     | M   | 0   |     |     |     | M 0 |     |     |     | M 0 |     | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
|                | PushT-v1 |     |     |                | PokeCube-v1 |     |     |                | PullCube-v1 |     |     |                | PullCubeTool-v1 |     |
| -------------- | -------- | --- | --- | -------------- | ----------- | --- | --- | -------------- | ----------- | --- | --- | -------------- | --------------- | --- |
|                | ×101     |     |     |                | ×101        |     |     |                | ×101        |     |     |                | ×102            |     |
| nruteR edosipE |          |     |     | nruteR edosipE |             |     |     | nruteR edosipE |             |     |     | nruteR edosipE |                 |     |
| 8.0            |          |     |     | 4.0            |             |     |     | 4.0            |             |     |     |                |                 |     |
1.5
| 6.0 |     |     |     | 3.0 |     |     |     | 3.0 |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
1.0
| 4.0 |     |     |     | 2.0 |     |     |     | 2.0 |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.0 |     |     |     | 1.0 |     |     |     | 1.0 |     |     |     | 0.5 |     |     |
|     |     |     | M   |     |     |     |     | M   |     |     |     | M   |     | M   |
| 0   |     |     |     | 0   |     |     |     | 0   |     |     |     | 0   |     |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
|     | PushCube-v1 |     |     |     | PushT-v1 |     |     |     | RollBall-v1 |     |     |     | StackCube-v1 |     |
| --- | ----------- | --- | --- | --- | -------- | --- | --- | --- | ----------- | --- | --- | --- | ------------ | --- |
|     | ×101        |     |     |     | ×101     |     |     |     | ×101        |     |     |     | ×101         |     |
nruteR edosipE nruteR edosipE nruteR edosipE 2.0 nruteR edosipE
| 4.0 |     |     |     | 8.0 |     |     |     |     |     |     |     | 4.0 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.0 |     |     |     | 6.0 |     |     |     | 1.5 |     |     |     | 3.0 |     |     |
| 2.0 |     |     |     | 4.0 |     |     |     | 1.0 |     |     |     | 2.0 |     |     |
| 1.0 |     |     |     | 2.0 |     |     |     | 0.5 |     |     |     | 1.0 |     |     |
|     |     |     | M   |     |     |     |     | M   |     |     |     | M   |     | M   |
| 0   |     |     |     | 0   |     |     |     | 0   |     |     |     | 0   |     |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
TwoRobotStackCube-v1
×101
nruteR edosipE
8.0
6.0
4.0
2.0
|     |     |     |     |     |     | 0   |      |       | M     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | ---- | ----- | ----- | --- | --- | --- | --- | --- |
|     |     |     |     |     |     |     | 0 10 | 20 30 | 40 50 |     |     |     |     |     |
Environment Steps
Figure11.IQMEpisodeReturnofeachindividualManiSkilltasks.
|     |     | TruDi(Ours)                         |     |     | REPPO |                  | DIME(on-policydata)       |     |     |                | SPO                       | PPO |     |     |
| --- | --- | ----------------------------------- | --- | --- | ----- | ---------------- | ------------------------- | --- | --- | -------------- | ------------------------- | --- | --- | --- |
|     |     | Isaac-Repose-Cube-Allegro-Direct-v0 |     |     |       |                  | Isaac-Velocity-Flat-H1-v0 |     |     |                | Isaac-Velocity-Flat-G1-v0 |     |     |     |
|     |     | ×103                                |     |     |       | ×101             |                           |     |     | ×101           |                           |     |     |     |
|     |     | nruteR edosipE                      |     |     |       | nruteR edosipE 4 |                           |     |     | nruteR edosipE |                           |     |     |     |
3
|     |     |     |     |     |     | 3   |     |     |     | 3   |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     | 2   |     |     |     |     |     |     |     | 2   |     |     |     |     |
2
|     |     | 1   |                   |     |     | 1   |                            |     |     | 1   |                            |     |     |     |
| --- | --- | --- | ----------------- | --- | --- | --- | -------------------------- | --- | --- | --- | -------------------------- | --- | --- | --- |
|     |     |     |                   |     |     | M   |                            |     |     | M 0 |                            |     | M   |     |
|     |     | 0   |                   |     |     | 0   |                            |     |     |     |                            |     |     |     |
|     |     | 0   | 100               | 200 | 300 | 0   | 100                        | 200 | 300 | 0   | 100                        | 200 | 300 |     |
|     |     |     | Environment Steps |     |     |     | Environment Steps          |     |     |     | Environment Steps          |     |     |     |
|     |     |     |                   |     |     |     | Isaac-Velocity-Rough-H1-v0 |     |     |     | Isaac-Velocity-Rough-G1-v0 |     |     |     |
Isaac-Repose-Cube-Shadow-Direct-v0
|     |     | ×103              |     |     |     | nruteR edosipE ×101 |     |     |     | nruteR edosipE ×101 |     |     |     |     |
| --- | --- | ----------------- | --- | --- | --- | ------------------- | --- | --- | --- | ------------------- | --- | --- | --- | --- |
|     |     | nruteR edosipE 10 |     |     |     |                     |     |     |     | 4                   |     |     |     |     |
|     |     | 8                 |     |     |     | 2                   |     |     |     |                     |     |     |     |     |
3
6
2
|     |     | 4   |     |     |     | 1   |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
1
2
|     |     | 0   |                   |     | M   | 0   |                   |     |     | M 0 |                   |     | M   |     |
| --- | --- | --- | ----------------- | --- | --- | --- | ----------------- | --- | --- | --- | ----------------- | --- | --- | --- |
|     |     | 0   | 100               | 200 | 300 | 0   | 100               | 200 | 300 | 0   | 100               | 200 | 300 |     |
|     |     |     | Environment Steps |     |     |     | Environment Steps |     |     |     | Environment Steps |     |     |     |
Figure12.IQMEpisodeReturnofeachindividualIsaacLabTasks.
24

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
|     |     | TruDi(Ours) |     | REPPO |     | DIME(on-policydata) |     | PPO |     |     |     |
| --- | --- | ----------- | --- | ----- | --- | ------------------- | --- | --- | --- | --- | --- |
h1hand-balance_hard-v0 h1hand-balance_simple-v0 h1hand-bookshelf_hard-v0
|                | ×102 |     |                     |     |     |                     |     |     | h1hand-bookshelf_simple-v0 |     |     |
| -------------- | ---- | --- | ------------------- | --- | --- | ------------------- | --- | --- | -------------------------- | --- | --- |
| nruteR edosipE |      |     | nruteR edosipE ×102 |     |     | nruteR edosipE ×102 |     |     | ×102                       |     |     |
|                | 6.0  |     | 8.0                 |     |     |                     |     |     | nruteR edosipE             |     |     |
|                |      |     |                     |     |     | 6.0                 |     |     | 8.0                        |     |     |
6.0
|     | 4.0 |     |     |     |     | 4.0 |     |     | 6.0 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
4.0
4.0
|     | 2.0           |     | 2.0  |       |       | 2.0     |       |     | 2.0     |       |     |
| --- | ------------- | --- | ---- | ----- | ----- | ------- | ----- | --- | ------- | ----- | --- |
|     | 0             | M   | 0    |       | M     | 0       |       | M   | 0       |       | M   |
|     | 0 10 20 30 40 | 50  |      |       |       |         |       |     |         |       |     |
|     |               |     | 0 10 | 20 30 | 40 50 | 0 10 20 | 30 40 | 50  | 0 10 20 | 30 40 | 50  |
Environment Steps Environment Steps Environment Steps Environment Steps
h1hand-cabinet-v0 h1hand-crawl-v0 h1hand-cube-v0 h1hand-door-v0
nruteR edosipE ×102 nruteR edosipE ×102 nruteR edosipE ×102 nruteR edosipE ×102
|     | 4.0 |     | 10.0 |     |     | 2.0 |     |     |     |     |     |
| --- | --- | --- | ---- | --- | --- | --- | --- | --- | --- | --- | --- |
3.0
|     | 3.0 |     | 8.0 |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     |     | 6.0 |     |     | 1.5 |     |     |     |     |     |
|     | 2.0 |     |     |     |     |     |     |     | 2.0 |     |     |
|     |     |     | 4.0 |     |     | 1.0 |     |     |     |     |     |
1.0
|     | 1.0 |     | 2.0 |     |     | 0.5 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | 0   | M   | 0   |     |     | M 0 |     | M   | 0   |     | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
|                | h1hand-hurdle-v0 |     |                         |     |     | h1hand-insert_small-v0 |     |     | h1hand-maze-v0 |     |     |
| -------------- | ---------------- | --- | ----------------------- | --- | --- | ---------------------- | --- | --- | -------------- | --- | --- |
|                | ×102             |     | h1hand-insert_normal-v0 |     |     |                        |     |     | ×102           |     |     |
| nruteR edosipE |                  |     | ×102                    |     |     | nruteR edosipE ×102    |     |     | nruteR edosipE |     |     |
|                | 8.0              |     | nruteR edosipE          |     |     | 2.0                    |     |     | 3.0            |     |     |
2.0
|     | 6.0 |     |     |     |     | 1.5 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     |     | 1.5 |     |     |     |     |     | 2.0 |     |     |
|     | 4.0 |     |     |     |     | 1.0 |     |     |     |     |     |
1.0
1.0
|     | 2.0 |     | 0.5 |     |     | 0.5 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     | M   |     |     |     |     |     | M   |     |     | M   |
|     | 0   |     | 0   |     | M   | 0   |     |     | 0   |     |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
h1hand-package-v0 h1hand-pole-v0 h1hand-powerlift-v0 h1hand-push-v0
|     | ×103 |     | ×102 |     |     | ×102 |     |     | ×102 |     |     |
| --- | ---- | --- | ---- | --- | --- | ---- | --- | --- | ---- | --- | --- |
nruteR edosipE 0 nruteR edosipE 10.0 nruteR edosipE nruteR edosipE 0
3.0
|     | -2.0 |     | 8.0 |     |     |     |     |     |     |     |     |
| --- | ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
-1.0
|     |      |     | 6.0 |     |     | 2.0 |     |     |     |     |     |
| --- | ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | -4.0 |     | 4.0 |     |     |     |     |     |     |     |     |
-2.0
|     | -6.0 |     | 2.0 |     |     | 1.0 |     |     |      |     |     |
| --- | ---- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | --- |
|     | -8.0 | M   | 0   |     |     | M 0 |     | M   | -3.0 |     | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
h1hand-reach-v0 h1hand-room-v0 h1hand-sit_hard-v0 h1hand-sit_simple-v0
nruteR edosipE ×103 nruteR edosipE ×102 nruteR edosipE ×102 nruteR edosipE 10.0 ×102
8.0
8.0
|     | 6.0 |     | 1.5 |     |     | 6.0 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
6.0
|     | 4.0 |     | 1.0 |     |     | 4.0 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
4.0
|     | 2.0 |     | 0.5 |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     |     |     |     |     | 2.0 |     |     | 2.0 |     |     |
|     | 0   | M   | 0   |     |     | M 0 |     | M   | 0   |     | M   |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
h1hand-spoon-v0 h1hand-stair-v0 h1hand-truck-v0 h1hand-window-v0
|     | ×102 |     | ×102 |     |     | ×103 |     |     | ×102 |     |     |
| --- | ---- | --- | ---- | --- | --- | ---- | --- | --- | ---- | --- | --- |
nruteR edosipE 4.0 nruteR edosipE 4.0 nruteR edosipE nruteR edosipE
|     |     |     |     |     |     | 1.5 |     |     | 6.0 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | 3.0 |     | 3.0 |     |     |     |     |     |     |     |     |
|     |     |     |     |     |     | 1.0 |     |     | 4.0 |     |     |
|     | 2.0 |     | 2.0 |     |     |     |     |     |     |     |     |
|     | 1.0 |     | 1.0 |     |     | 0.5 |     |     | 2.0 |     |     |
|     |     | M   |     |     |     | M   |     | M   |     |     | M   |
|     | 0   |     | 0   |     |     | 0   |     |     | 0   |     |     |
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps Environment Steps Environment Steps Environment Steps
Figure13.IQMEpisodeReturnofeachindividualHumanoid-BenchTasks(Part1).
25

Trust-RegionDiffusionPoliciesforMassivelyParallelOn-PolicyRL
TruDi(Ours) REPPO DIME(on-policydata) PPO
1.5
1.0
0.5
0
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-basketball-v0
×102
0.004
0.003
0.002
0.001
M 0.000
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-kitchen-v0
10.0
8.0
6.0
4.0
2.0
M 0
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-stand-v0
×102
M
10.0
8.0
6.0
4.0
2.0
0
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-walk-v0
×102
8.0
6.0
4.0
2.0
M 0
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-run-v0
×102
8.0
6.0
4.0
2.0
M 0
0 10 20 30 40 50
Environment Steps
nruteR
edosipE
h1hand-slide-v0
×102
M
Figure14.IQMEpisodeReturnofeachindividualHumanoid-BenchTasks(Part2).
26
