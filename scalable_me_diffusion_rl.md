| Scalable |     | Maximum   |     | Entropy  |     | Reinforcement |     |          | Learning |     |
| -------- | --- | --------- | --- | -------- | --- | ------------- | --- | -------- | -------- | --- |
|          | for | Diffusion |     | Policies |     | via Adjoint   |     | Matching |          |     |
SergeThilges OnurCelik DenisBlessing EmiliyanGospodinov GerhardNeumann
∗
AutonomousLearningRobots,KarlsruheInstituteofTechnology
6202 nuJ 12  ]GL.sc[  1v03622.6062:viXra
Abstract
Diffusionpolicieshaverecentlyemergedasapowerfulparadigmforrepresent-
ingcomplexactiondistributionsinreinforcementlearning(RL).However,their
applicationtoonlineRLremainslimitedbythechallengeofscalabletrainingin
theabsenceofground-truthdata,wherestandardoptimizationtechniquessuchas
|     | scorematchingarenotdirectlyapplicable. |     |     |     |     | Inthiswork, |     | weintroduceahighly |     |     |
| --- | -------------------------------------- | --- | --- | --- | --- | ----------- | --- | ------------------ | --- | --- |
efficientalgorithmforoptimizingdiffusionpoliciesbyleveragingrecentadvances
|     | instochasticoptimalcontrol. |     |     |     | Ourapproachisbasedonadjointmatching,which |     |     |     |     |     |
| --- | --------------------------- | --- | --- | --- | ----------------------------------------- | --- | --- | --- | --- | --- |
enablessimulation-freetrainingandcircumventstheneedforexplicitlikelihoodes-
|     | timationorcostlybackpropagationthroughthediffusionprocess. |     |     |     |     |     |     | Furthermore,we |     |     |
| --- | ---------------------------------------------------------- | --- | --- | --- | --- | --- | --- | -------------- | --- | --- |
proposeseveralextensionsthatimprovetherobustnessandstabilityofthemethod
|     | in practical | settings.   |     | Empirical | results       | demonstrate | that | our approach  | achieves  |     |
| --- | ------------ | ----------- | --- | --------- | ------------- | ----------- | ---- | ------------- | --------- | --- |
|     | competitive  | performance |     | while     | significantly | reducing    |      | computational | overhead, |     |
makingdiffusionpoliciesmoreviableforonlineRLscenarios.
1 Introduction
Diffusion-basedpolicyrepresentations[21,88]haverecentlygainedsignificantattentioninrein-
forcementlearning(RL)[14,24,32,70,85,109]duetotheirabilitytorepresenthighlycomplex,
multi-modalactiondistributions. Despitetheirexpressivepower,optimizingthesemodelsinonline
RLremainsanon-trivialchallenge. OnlineRLlacksastaticdatasetofground-truthsamples,which
prevents the direct application of celebrated training objectives such as score matching [100] or
bridge matching [66, 96]. Existing approaches for training diffusion policies generally fall into
three categories. First, several methods leverage the reverse Kullback-Leibler (KL) divergence
[14, 69, 110], which requires backpropagating through the entire diffusion process. While these
approachescanbeeffective,theyincuramassivememoryoverheadthatpreventsscalingtolarger
problemsandrequiresfullsimulationofthediffusionprocessforeverygradientstep, leadingto
significantcomputationalinefficiency. Second,importance-weightedmatchingapproachesattemptto
minimizetheerrorbetweenthepredictedactionsandthetargetactionsbyincorporatinglearning
signalsfromtheQ-functionviaimportancesampling[17,24,32,70]. However,itiswell-established
that importance sampling is notoriously difficult to scale to high-dimensional action spaces [97].
Third,methodsthatutilizethe"Q-score"[85],thatis, Q(s,a),arei)eithercenteredaroundthe
∇ a
overdampedLangevinequation[55]:
|     |     |     |     | =σ2(τ) |     | +√2σ(τ)dB |     |     |     |     |
| --- | --- | --- | --- | ------ | --- | --------- | --- | --- | --- | --- |
|     |     |     | da  |        | Q(a | ,s)dτ     |     | .   |     | (1) |
|     |     |     |     | τ      | ∇ a | τ         |     | τ   |     |     |
While the process in (1) converges to the correct stationary distribution π(as) expQ(s,a)
| ∝
asymptoticallyasτ ,inpractice,theseprocessesmustbetruncatedafterafinitenumberofsteps,
| therebyofferingfewtheoreticalguaranteesinthefinite-timeregimeorii)relyonheuristictechniques |     | →∞  |     |     |     |     |     |     |     |     |
| ------------------------------------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
designedtosamplefromregionswithhighQ-values. However,thesemethodsfundamentallylack
guaranteesofgeneratingsamplesfromthetruetargetactiondistribution.
∗Correspondencetoserge.thilges@kit.edu
Preprint.

τ=0 Rd τ=1 A =[ − 1,1]d
4.Samplereciprocalprocess
Πu 1(
·|
s) exp
α
1Qπ(
·
,s)
Xτ∼ Π0
τ|1
(
·|
X1) 1
1.SimulateSDE
dXτ=σ(τ)u(Xτ,s,τ)dτ+σ(τ)dBτ
a 3.ComputeQ-score
X0=0
Xτ X1
0
∇xα
1Qπ(erf(X1),s)
2.Actionsquashing
a=erf(X1)
5.MinimizeAMDPlossw.r.t.u
1 2∥ u(Xτ,s,τ) − σ(τ) ∇xα 1Qπ(erf(X1),s) ∥ 2 − 1
Figure1: OverviewoftheAdjointMatchingDiffusionPolicy(AMDP)trainingpipeline. Thepro-
cessbeginsby(1.) simulatingtheforwardstochasticdifferentialequation(SDE)fromadeterministic
initialstateX 0 =0toobtainaterminalsampleX 1 ∼ Πu 1 ( ·| s) ∈ R d foragivenstates. Toensure
validcontrolsignals,(2.) theterminalsampleismappedtotheboundedactionspace =[ 1,1]d
A −
usinganerrorfunctionsquashing.(3.)ThetargetlearningsignalisderivedbycomputingtheQ-score,
1Qπ,basedonthesquashedaction. Forefficient,simulation-freetraining,(4.) intermediatestates
∇
xα
X aresampleddirectlyfromtheterminalstateX usingtheconditionalreciprocalprocessΠ0 .
τ 1 τ 1
Finally,(5.) thepolicy’svectorfielduisoptimizedbyminimizingtheAMDPregressionlossatthes|e
intermediatestates,entirelyavoidingbackpropagationthroughthediffusionprocess.
Inthiswork,weproposeanovelalternativethatcounteractsthelimitationsofexistingmethods. By
framingdiffusionpolicyoptimizationformaximumentropyRL(MaxEnt-RL)[44,45,102,122]as
astochasticoptimalcontrol(SOC)problem,weadaptAdjointMatching(AM)[29,48],arecently
introducedframeworkforsolvingSOCproblemsinahighlyscalablemanner. AMutilizesafixed-
pointlosswhoseuniquefixed-pointensuresthatsamplesfromthetargetdensityaregeneratedin
finitetime. WecalltheresultingmethodAdjointMatchingDiffusionPolicy(AMDP).AMDPoffersthree
primaryadvantages:
• It utilizes a highly scalable regression objective involving the Q-score, similar to score-
matchingmethods,buttheoreticallygroundedforRL.
• Itcircumventstheneedforcostlybackpropagationthroughthediffusionprocess,signifi-
cantlyreducingmemoryrequirements.
• Byadoptingreciprocaladjointmatching,themodelcanbeoptimizedinasimulation-free
manner. Thisallowsustooptimizethediffusionmodelusingonlytheterminalactions,
whichcanbeconvenientlystoredinareplaybufferandreusedformultiplegradientupdates.
Beyondthecorealgorithm,weintroduceerrorfunctionactionsquashing. Thisprovidesanumerically
stablealternativetothecommonlyusedtanhsquashingandelegantlysimplifiestheAMDPtraining
objective. Finally,weimprovetheempiricalstabilityofAMDPbyproposingatrust-regionloss. This
extensionensuresstablepolicyupdateswithminimalcomputationaloverheadandwithoutaltering
thefundamentaltheoreticalguaranteesoftheadjointmatchingframework. WeshowAMDP’sbenefits
on63highlyparallelizedenvironmentsrangingfromMuJocoPlayground[115],Maniskill[43],and
theHumanoidBench[94]intheon-policysettinganddemonstrateitsflexibilitybycomparingits
performanceintheoff-policysettingon7high-dimensionaldogandhumanoidenvironmentson
theDMC’senvironmentsuite[103]. ThecomparisonsindicatethatAMDPmatchesorsurpassesthe
strongbaseline’sperformancewhilematchingthetrainingtimeofhighlyefficientGaussianon-policy
methods.
2

2 Preliminaries
Maximum entropy reinforcement learning. We consider a Markov Decision Process (MDP)
definedbythetuple = ( , ,p,r,γ),withcontinuousstatespace andactionspace . The
|     |     |     | M   | S A |     |     |     |     | S   |     | A   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
transition dynamics are p(s ′ s,a), the reward function is r(s,a), and γ [0,1) is the discount
|     |     |     |     | |   |     |     |     |     | ∈   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
factor.Thegoalistolearnapolicyπ(a s)thatmaximizestheexpectedreturn.Incontinuouscontrol,
|
topreventprematureconvergenceandencourageexploration,theobjectiveisoftenaugmentedwith
anentropyterm(MaximumEntropyRL)[44]:
|     |     |     |     |     | (cid:34) |     |     |     | (cid:35) |     |     |
| --- | --- | --- | --- | --- | -------- | --- | --- | --- | -------- | --- | --- |
(cid:88)∞
|     |     |     | J      | (π)=Eπ |     | γt(r(s ,a )+α | (π( | s   | ))) , |     | (2) |
| --- | --- | --- | ------ | ------ | --- | ------------- | --- | --- | ----- | --- | --- |
|     |     |     | MaxEnt |        |     | t t           |     | t   |       |     |     |
H ·|
t=0
where (π)= [logπ(a s)]isthedifferentialentropy. Thisobjectiveencouragestheagent
|     |     | Ea               | π   |     |     |     |     |     |     |     |     |
| --- | --- | ---------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | H   | − ards∼whilemain |     | |   |     |     |     |     |     |     |     |
tomax imizerew tainingacertaindegreeofrandomnessinitsactions,controlledby
thetemperatureparameterα>0. Foragivenpolicyπ,wedefinethecorrespondingsoftstate-action
valuefunction(orsoftQ-function)astheexpectedreturnstartingfromstatesandactiona,following
policyπthereafter:
|     |     |     |     |     |     | (cid:34) |     |     | (cid:35) |     |     |
| --- | --- | --- | --- | --- | --- | -------- | --- | --- | -------- | --- | --- |
(cid:88)∞
|     |     |     | Qπ(s,a)=r(s,a)+Eπ,p |     |     | γt(r(s | ,a )+α | (π( | s ))) | .   | (3) |
| --- | --- | --- | ------------------- | --- | --- | ------ | ------ | --- | ----- | --- | --- |
|     |     |     |                     |     |     |        | t t    |     | t     |     |     |
|     |     |     |                     |     |     |        |        | H   | ·|    |     |     |
t=1
Theoptimalpolicyπ maximizesJ (π). ItiswidelyknownthatforafixedQ-function,the
|     |     |     | ∗   |     | MaxEnt |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | ------ | --- | --- | --- | --- | --- | --- |
optimalpolicytakestheformofanenergy-baseddistribution:
|     |     |     |     | exp(Qπ(s,a)/α) |     |     | (cid:90) |     |     |     |     |
| --- | --- | --- | --- | -------------- | --- | --- | -------- | --- | --- | --- | --- |
exp(Qπ(s,a)/α)da.
|     |     | π   | ∗ (as)= |     |     | , (s)= |     |     |     |     | (4) |
| --- | --- | --- | ------- | --- | --- | ------ | --- | --- | --- | --- | --- |
|     |     |     | |       |     | (s) | Z      |     |     |     |     |     |
|     |     |     |         | Z   |     |        | A   |     |     |     |     |
Inthisframework,policyimprovementcanbeviewedasanapproximateinferenceproblem. Thisis
commonlytackledusingavariationalapproachbyminimizingthereverseKullback-Leibler(KL)
| divergencebetweentheparametricpolicyπandtheoptimalpolicyπ |     |     |     |     |     |     |     | :   |     |     |     |
| --------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
∗
|     |     | (π)=D | (π(as) | π   | (as))=Ea | [logπ(as) |     | Qπ(s,a)/α]+log |     | (s). | (5) |
| --- | --- | ----- | ------ | --- | -------- | --------- | --- | -------------- | --- | ---- | --- |
|     |     |       | KL     | ∗   |          | π         |     |                |     |      |     |
|     | L   |       |        | | | | |        | ∼         | | − |                |     | Z    |     |
Inpractice, oneoptimizesoverafamilyofpolicyclasses. Traditionalmethodstypicallyemploy
Gaussiandistributionsduetotheirtractablelikelihoodandeaseofreparameterization. However,
Gaussianpoliciesareofteninsufficientformodelingcomplex,multi-modalactiondistributions. Dif-
fusionmodelsofferapromisingalternativebyrepresentingthepolicythroughadynamicaltransport
process,enablingtherepresentationofhighlycomplexandnon-Gaussianactiondistributions.
Diffusionpoliciesandpathspacemeasures. Unlikeexplicitpolicies(e.g.,Gaussians)thatdirectly
outputactionsamples,diffusionpoliciesdefinethedistributionπ(a s)implicitlythroughatransport
|
process. Letτ [0,1]denotethecontinuousgenerationtime. Theactiongenerationismodeledas
thesolutiontoastate-conditionedstochasticdifferentialequation(SDE)(X ∈ [77]onR dwith
|     |     |     |     |     |     |     |     |     | τ ) τ [0,1] |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ----------- | --- | --- |
∈
|     |     |     | dX  | =σ(τ)u(X | ,s,τ)dτ | +σ(τ)dB | ,   | X   | µ , |     | (6) |
| --- | --- | --- | --- | -------- | ------- | ------- | --- | --- | --- | --- | --- |
|     |     |     | τ   |          | τ       |         | τ   | 0 ∼ | 0   |     |     |
whereµ denotesatractablepriorsuchasaGaussian,u: [0,1] d disadriftorcontrol
|     | 0   |     |     |     |     |     |     | R   | R   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
function and B is a standard Brownian motion. After S× simulating × (6), we → set a = X to be the
|     |     | τ   |     |     |     |     |     |     |     |     | 1   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
realizedaction.
Incontrasttoexplicitgenerativemodelswhichallowforcomputingthelikelihood,diffusionmodels
requiremarginalizingoverallpossiblepathstoobtainthemarginallikelihoodattimeτ =1,which
isintractable. Asaconsequence,directlyoptimizing(5)ischallenging. Instead,onecanconsider
optimizing over path space measures, which can be viewed as a distribution over the space of
wedenotebyΠu(X
continuouspathsX. Formally, s)thestate-conditionedpathspacemeasure
|
inducedbytheSDE(6)andbyΠu(X s)themargina ldistributionattimeτ. Ourgoalistherefore
τ |
tofindadriftusuchthatΠu =π ,i.e. ,themarginaldistributionofthediffusionprocess(6)atthe
|     |     |     | 1   | ∗   |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
terminaltimeτ =1correspondstotheoptimalpolicy.Inordertoobtainavariationalcharacterization
foroptimizingusimilarto(5),oneneedstoconstructatargetpathspacemeasureΠ whichsatisfies
∗
andΠ . Whilethereareinfinitelymanywaysofreachingπ fromµ andtherefore
| Π ∗0 =µ | 0   | ∗1 =π | ∗   |     |     |     |     |     | ∗   | 0   |     |
| ------- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
infinitely many Π ∗ , we are particularly interested in the solution that additionally minimizes the
|               |     |     | (cid:104)    |     |     | (cid:105) |     |     |     |     |     |
| ------------- | --- | --- | ------------ | --- | --- | --------- | --- | --- | --- | --- | --- |
| kinetic-costE |     |     | (cid:82) 1 1 |     | 2dτ |           |     |     |     |     |     |
X Πu u(X τ ,s,τ) . Thiscorrespondstotheso-calledSchrödingerbridge
|     |     | ∼   | 0 2∥ |     | ∥   |     |     |     |     |     |     |
| --- | --- | --- | ---- | --- | --- | --- | --- | --- | --- | --- | --- |
problem[19,36,58,91]whichisdiscussednext.
3

Schrödingerbridges. Foragivenstates ,theSchrödingerbridge(SB)problemisdefinedas
∈S
|     |     | (cid:20)(cid:90) |     |     | (cid:21) |     |     |     |     |     |
| --- | --- | ---------------- | --- | --- | -------- | --- | --- | --- | --- | --- |
1 1
|     | min | E    |     | u(X ,s,τ) | 2dτ | s.t. | X   | µ , X | π ( s). | (7) |
| --- | --- | ---- | --- | --------- | --- | ---- | --- | ----- | ------- | --- |
|     |     | X Πu |     | τ         |     |      | 0   | 0     | 1 ∗     |     |
|     | u   | ∼    | 2∥  |           | ∥   |      | ∼   |       | ∼ ·|    |     |
0
SolvingtheSBproblemisnotoriouslydifficultasitrequiressolvingacoupledsystemofequations,
knownastheSchrödingersystem,oftenapproachedbyalternatingoptimizationroutinessuchas
iterativeproportionalfitting[37,56,90]. However,incertainspecialcases,theSchrödingersystem
can be decoupled, which simplifies the problem significantly [23, 117]. To discuss these special
cases,letusintroducethepathspacemeasureoftheuncontrolledorreferenceprocessasΠ0,which
isinducedby(6)whensettingu=0. Then,ifthereferenceprocessismemoryless[29],meaningthat
andX areindependent,theSchrödingersystemdecouplesandsolvingtheSBproblembecomes
| X 0 | 1   |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
equivalenttominimizing
|     |     |     |     | (cid:20)(cid:90) | 1   |     |     |     |     | (cid:21) |
| --- | --- | --- | --- | ---------------- | --- | --- | --- | --- | --- | -------- |
1
| D (Πu( | s)  | Π ( s))≜E |      |     | u(X ,s,τ) | 2dτ | +logΠ0 | (X  | s) 1Qπ(X | ,s) , |
| ------ | --- | --------- | ---- | --- | --------- | --- | ------ | --- | -------- | ----- |
| KL     |     | ∗         | X Πu |     | τ         |     |        | 1   | 1 α      | 1     |
|        | ·|  | | ·|      | ∼    | 0   | 2∥        | ∥   |        |     | | −      |       |
(8)
where≜indicatesequalityuptoaconstantthatisindependentofu. Eq. (8)canalsobeinterpreted
intermsofthereverseKullback-Leiblerdivergencebetweenpathspacemeasuresandcanbeseen
as a variational characterization for optimizing diffusion models analogous to (5). We provide
furtherdetailsinAppendixE.2. Toenforcememorylessness,wefollow[48,106,117]andusea
deterministic initial condition X 0 = 0. In that case, the reference dynamic is given by a scaled
BrownianmotiondX =σ(τ)dB whichadmitsatractable(state-independent)marginaldistribution
|                                 |     | τ   | τ   |     |                           |     |                                 |     |     |     |
| ------------------------------- | --- | --- | --- | --- | ------------------------- | --- | ------------------------------- | --- | --- | --- |
| attheterminaltimegivenbyΠ0(xs)= |     |     |     |     | (cid:0) (cid:82)1 σ2(τ)dτ |     | (cid:1)                         |     |     |     |
|                                 |     |     |     |     | x0,                       |     | .Minimizing(8)cannowbeperformed |     |     |     |
|                                 |     |     | 1 | | N   | | 0                       |     |                                 |     |     |     |
byusingaparameterizedcontrolu withparametersθ,simulatingpathswithu anddifferentiating
|     |     |     |     | θ   |     |     |     |     | θ   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
backwards through these paths to update θ [6, 9, 10, 105, 107, 117]. While conceptually simple
andstraightforwardtoimplement,optimizingthroughthediffusionprocesscanleadtoasubstantial
memoryoverheadandrequiresfullpathsimulationsforeverygradientstep,makingitchallengingto
scaletocomplexproblems[29].
3 RelatedWork
GenerativeModelsinRL. Diffusion[49,54,98,99]andFlow[5,62]modelshaveseenadoption
inReinforcementLearningastrajectoryplanners[3,52],distributionalcriticmodels[2,31],synthetic
datagenerationinthemaximumentropyRLsettingforGaussianpolicies[50]orasexpressivepolicy
representations[7,14,17,24–26,32–34,34,38,40–42,51,53,59,65,67–73,85–87,111,112,118–
121]. A review of the different approaches is provided in Appendix D while we summarize the
most relevant work in online RL here. Lacking a fixed dataset, policies cannot rely on standard
score-matchingobjectivesandalsoneedtoconsiderentropytoexploretheenvironment.
ActionGradientsandWeightedRegression. Abranchofpriorworkadaptsthestandardscoreand
velocitymatchingobjectiveswithsmalladjustments. DIPO[114]andDDiffPG[61]refineprevious
actionsbygradientascentontheQ-functionandapplyingbehavioralcloning. QSM[85]directly
matchesthescorefunctiontotheQ-score,leadingtobias[39,55],andaddsGaussiannoisetothe
actionforexploration. Subsequentmethodsoptimizethepolicyviaweightedregressionobjectives,
withweightingdefinedthroughtheQ-valuesofthegeneratedactions[17,24,32,33,40,71]. In
contrasttoothermethodswhichweight(indirectly)byexpQ(s,a),QVPO[24]weightstheaction
samplebyQandthusneedstohandlenegativeQ-values. Additionally,QVPOregularizeswithscore
matching of uniform distribution samples and applies Best-of-N (BoN) sampling both in rollout
and objective computation. Ma et al. [71] introduce both DPMD and SDAC for mirror descent
andmaximumentropy,respectively,whichutilizeBoNsamplingandadditiveGaussiannoisefor
exploration. Both SDAC [71] and MaxEntDP [32] approximate the log-likelihoods for entropy
computation,SDACtreatstheBoNresultasdeterministicandusestheadditivenoiselikelihoodand
MaxEntDPappliesnumericalintegrationbutneedstocircumventsingularitiesandgenerates500
actionswithQ-functionevaluationperstate. MFPO[33]utilizesameanflowmodelandlearnsthe
divergenceforlikelihood,andthusentropy,estimationofthemax-entropypolicywhileBoNaction
selectionisappliedduringtesttime. Similarly,FMER[40]computestheentropythroughtheflow
divergenceandappliesBoNbutusesHutchinson’straceestimatordirectlywithoutalearnedmodel.
4

ChainBackpropagation. Toutilizefirst-orderinformationfromthecriticwithoutthebiascommon
inguidancemethods[39,55,118],anotherlineofworkdirectlyoptimizestheexpectedreturnby
backpropagating the critic gradient through the action diffusion chain. DACER [110] handles
explorationbyfittingaGaussianMixtureModeltoestimatetheentropywhichthentunesthescaleof
additiveGaussiannoiseduringtrainingrollout. FlowRL[68]lacksanexplicitentropymechanism
butconstrainstothebehavioralpolicywithafixedLagrangianmultiplier. GenPO[25]appliesPPO’s
[93]policygradientsandbackpropagatesthelikelihoodthroughthechainofchange-of-variables,
whileintegratinganentropy-maximizationterm,thusconsideringtheentropy-regularizedsetting. In
contrast,DIME[14]operatesintheMaxEnt-RLsettingandminimizesareverseKLobjectiveonthe
denoisingprocesswithaprincipledentropylowerbound. FLAC[69]alsosolvestheMaxEnt-RL
setting but formalizes the problem in continuous time using Schrödinger bridges. In contrast to
ourwork,FLACbackpropagatesthelossgradientthroughthefulldiffusionandapproximatesthe
referencemarginalasuniform. Whileexactanderror-correcting,chainbackpropagationrequires
storingtheintermediatestepsofthediffusionorflowprocess(explicitlyorimplicitly),whichheavily
bottlenecksscalabilityformodelswithmanyintegrationsteps.
Adjoint Matching Recently, QAM [60] was introduced as another method utilizing Adjoint
Matching[29]whichhoweveroperatesintheoffline-to-onlinesettingwithsupervisedpretrainingon
thebehaviouraldataset. IncontrasttoourworkusingReciprocalAdjointMatching[48],QAMneeds
tocomputemanyvector-Jacobianproducts(VJP)duringODEsolving,whichiscomputationally
equivalenttobackpropagating,andQAMaddsfurtherone-stepandresidualcomponents.
PolicyGradient. Tobypassthedifficultyofactionlikelihoodcomputation,DPPO[87]formulates
thediffusionprocessitselfasamulti-stepMDP,drawingparallelstoRLfine-tuningmethodsinimage
generationlikeDDPO[7]andFlow-GRPO[65]. Tothatend,DPPO[87]directlyappliesPPO[93]
tothehierarchy-awarereturnswhichhoweverstillrequiresstorageofallthenoisyintermediatestates.
Alternatively,FPO[73]estimatesthemarginallikelihoodratiothroughaMonte-Carloestimateover
multipleintermediatestatesofthecontinuousnormalizingflow,whichalsoneedtobestored.
4 Adjointmatchingformaximumentropyreinforcementlearning
4.1 Adjointmatchingfordiffusionpolicies
Stochastic optimal control and adjoint matching. To remedy the problems associated with
optimizingthereverseKL,Domingo-Enrichetal.[29]introducedadjointmatching(AM)forsolving
stochasticoptimalcontrol(SOC)problems. Indeed,(8)correspondstoaSOCproblemwithquadratic
runningcostsandterminalcostg(x,s)=logΠ0(xs) 1Qπ(x,s)givingtheadjointmatchingloss,
|     |     |     |     |     | 1   |     | α   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| −
|     |     | (cid:20)(cid:90) |     |     |     |     |     |     |     | (cid:21) |
| --- | --- | ---------------- | --- | --- | --- | --- | --- | --- | --- | -------- |
1 1
s (u)=E u(X ,s,τ) σ(τ) (cid:0) logΠ0 (X s)+ 1Qπ(X ,s) (cid:1) 2dτ , (9)
| AM  |     | X Πu¯ |     | τ   |     | x   | 1 1 | 1   |     |     |
| --- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- |
| L   |     | ∼     | 2 ∥ |     | −   | ∇   | |   | α   | ∥   |     |
0
foragivenstateswhichdoesnotrequiredifferentiationthroughthediffusionprocessasindicated
by the stop-gradient operator sg() with u¯ = sg(u). The adjoint matching loss can be seen as a
·
fixed-pointiterationwhoseuniquefixed-pointistheoptimalcontrolu ∗ thatminimizes(8). Formally,
definetheoperatorΦ(u):=argmin (u)thenu=Φ(u)ifandonlyifu=u [29]. Recently,
|     |     |     |     | uL  | AM  |     |     |     | ∗   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
[48]furtherimprovedadjointmatchingbytakingtheexpectationin(9)withrespecttothereciprocal
| projectionofΠu¯ |     | ontotheuncontrolledprocessΠ0whichisdefinedas |     |         |           |        |     |     |     |      |
| --------------- | --- | -------------------------------------------- | --- | ------- | --------- | ------ | --- | --- | --- | ---- |
|                 |     |                                              |     | (Πu¯)(X | s):=Πu¯(X | s)Π0(X |     |     |     |      |
|                 |     |                                              |     |         |           | 1      | s), |     |     | (10) |
|                 |     |                                              | R   |         | |         | 1 |    | 1 | |     |     |      |
|
whereΠ0
isthepathspacemeasureoftheuncontrolledprocessconditionedonX 1 leadingtothe
1
reciproca|ladjointmatchingloss
|        | (cid:90) |              |     | (cid:20) |           |      |         |           |     | (cid:21)  |
| ------ | -------- | ------------ | --- | -------- | --------- | ---- | ------- | --------- | --- | --------- |
|        |          | 1            |     | 1        |           |      | (cid:0) |           |     | (cid:1)   |
| s (u)= |          | E            |     |          | u(X ,s,τ) | σ(τ) | logΠ0(X | s)+ 1Qπ(X |     | ,s) 2 dτ. |
| LRAM   |          | X1∼ Π u¯,Xτ∼ | Π0  |          | τ         |      | x 1     | 1 α       |     | 1         |
|        |          | 1            |     | τ|1 2∥   |           | −    | ∇       | |         |     | ∥         |
0
(11)
Inthesettingconsideredinthiswork(X =0),theconditionaldistributionΠ0 becomesastate-
|     |     |     |     |     | 0   |     |     | τ 1 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|
independentGaussianthatallowsfortractablesamplingofintermediatediffusion statesX Π0
|     |     |     |     |     |     |     |     |     |     | τ ∼ τ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------- |
(seeAppendixE.3). Assuch,wecanstoreterminalsamplesfromthecurrentcontrol,i.e.,X |u¯,
|     |     |     |     |     |     |     |     |     |     | 1 Π 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ----- |
∼
5

andthenoptimizetheloss(11)inasimulation-freemannerakintoscore,bridge,orflowmatching
methods,makingtheapproachhighlyefficientandscalable. Furthermore,theRAMlosshasthe
sametheoreticalguaranteesasadjointmatching[48].
Actionspaceadaptation. Inpracticalcontroltasks,theactionspace istypicallynottheentire
space R d, but a bounded manifold, most commonly = [ 1,1]d [4 A 5]. Consequently, directly
A −
treatingtheterminalsampleofthediffusionprocessX 1 R dastheexecutableactionaisproblematic
∈
andcanleadtoinstabilityorinvalidcontrolsignals.Toaddressthis,wefollowtheestablishedpractice
inRLanduseadifferentiable,bijectivetransformationf :R d [ 1,1]dto‘squash’thediffusion
→ −
samplesintothevalidactionspace. Specifically,wedefinetheactionasa=f(X 1 ),whereX 1 R d
∈
isthesampleproducedbythediffusionprocessatτ =1.
Theoptimalpolicyinthesquashedspaceisdefinedasπ (as) exp(Qπ(f(X ),s)/α). However,
∗ 1
| ∝
sinceourdiffusionmodeloperatesandisoptimizedintheunsquashedlatentspaceR d, wemust
defineadensityπ˜ (X s)overthelatentsamplesX . Bythechangeofvariablesformula[11,80],
∗ 1 1
|
thisdensitymustsatisfy:
π˜
∗
(X
1
s)=π
∗
(as) (cid:12) (cid:12)detJ
f
(X
1
) (cid:12) (cid:12), where J
f
(X
1
)= df(X 1 ) . (12)
| | dX
1
To minimize the divergence between our diffusion marginal Πu and this transformed target, we
1
incorporatetheJacobiantermJ intothereciprocaladjointmatchingobjective. Thisleadstothe
f
modifiedloss:
(cid:34) (cid:32) (cid:33) (cid:35)
(cid:90) 1 1 Π0(X s)
L s R , A f M (u)= 0 E 2∥ u(X τ ,s,τ) − σ(τ) ∇ x log(cid:12) (cid:12)det 1 J f ( 1 X | 1 ) (cid:12) (cid:12) + α 1Qπ(f(X 1 ),s) ∥ 2 dτ,
(13)
withexpectationtakenoverX Πu¯,X Π0 . Whilepriorworkcommonlyutilizesanelement-
1 ∼ 1 τ ∼ τ 1
wisetanhtransformation[45],i.e.,f (x):=( | tanh(x ))d ,wefindthatthescalederrorfunction,
tanh i i=1
i.e.,
f (x):=(erf(kx ))d , erf(kx )=
2 (cid:90) kxi
e v2 dv, with k =(2
(cid:90) 1
σ2(τ)dτ) 1/2,
erf i i=1 i √π − −
0 0
(14)
exhibitssuperiornumericalstabilityinoursetting. Bychoosingthescalingfactorasin(14),the
determinantoftheJacobianexactlymatchestheGaussianmarginaldensityofthereferenceprocess
Π in 0 1 d ( e x p | e s n ) d = en N to ( f x X | 0, . (cid:82) C 0 1 o σ n 2 s ( e τ q ) u d e τ n ) t . ly T , h th is e s g p r e a c d i i fi e c nt c o ho f i t c h e is le r a a d ti s o t v o a l n o i g sh|e d Π s e , 0 1 t ( s J X i f g ( 1 n X | s i 1 ) fi ) c|a b n e t c ly om si i m ng pl a if c y o in n g st t a h n e t
1
regressionobjective. TheresultingfinallossfunctionforAMDPis:
(cid:90) 1 (cid:20) 1 (cid:21)
s (u)= E u(X ,s,τ) σ(τ) 1Qπ(f (X ),s) 2 dτ. (15)
LAMDP 0 X1∼ Π 1 u¯,Xτ∼ Π0 τ|1 2∥ τ − ∇ xα erf 1 ∥
Thisformulationisconceptuallysimple,highlyefficientandscalable.Weprovidefurtherexplanations,
visualizations,andexperimentsforerf-squashinginAppendixE.7. Forasketchofthealgorithm,see
Algorithm1,andforadetailedversionAlgorithm2.
4.2 Policyiterationforadjointmatchingdiffusionpolicies
Wenowintroducethepolicyevaluationandim-
Algorithm1:AMDPalgorithmsketch
provementstepsthatconstituteouralgorithmic
Input: InitialuandQ
framework. By leveraging the specific struc-
tureofadjointmatching,wecanensurethatour 1 foreachiterationdo
iterativeprocessconvergestowardtheoptimal 2 Collectandstore(s,a,s ′ ,r,X 1 )
maximumentropypolicy. Arigorousproofof 3 UpdateQvia(17)
convergenceisprovidedinAppendixE.5. 4 Computeandstore x Q(f erf (X 1 ),s)
∇
5 Updateuvia(15)
Policyevaluation. Toobtainpolicyiteration 6 end
guarantees, we define a modified ‘soft’ Bell-
manbackup.InstandardmaximumentropyRL,theBellmanbackupisaugmentedwiththedifferential
6

entropy (π(as))[45]. However,themarginalentropyfordiffusionmodelsisgenerallyintractable,
a Π s u it is re n q o u H t ir a e v s a c il o a | m bl p e u i t n in c g lo π s u ed (a f | o s r ) m = . T Π o u 1 c ( i X rc 1 u | m s) v (cid:12) (cid:12) e d n e t t t J hi f s ( , X w 1 e ) (cid:12) (cid:12) p − ro 1 p , o w s h e e a re tr t a h c e ta te b r l m ee in n a t l ro m p a y rg lo in w a e l r d b e o n u si n t d y
1
thatpreservestheconvergencepropertiesofthesoftBellmanoperator.
Proposition4.1(Entropylowerbound). Considerthediffusionmodeldefinedin(6)withdeterministic
initialconditionX =0. Themarginalentropyoftheresultingpolicysatisfies:
0
(cid:34) (cid:35)
(cid:90) 1 1 Π0(X s)
H (πu(a | s)) ≥L s ENT (u):= − E X ∼ Πu 0 2∥ u(X τ ,s,τ) ∥ 2dτ +log(cid:12) (cid:12)det 1 J f ( 1 X | 1 ) (cid:12) (cid:12) . (16)
ThislowerboundallowsustodefineapracticalsoftBellmanevaluationoperator π actingonthe
Q-functionQ: R. Forafixedcontroluinducingthepolicyπu,theopera T torisdefinedas:
S×A→
( T πu Q)(s,a):=r(s,a)+γEs′ ∼ p,a′ ∼ πu (cid:2) Q(s ′ ,a ′ )+α L s E ′ NT (u) (cid:3) , (17)
wheretheentropysurrogateα s′ (u)isusedinthediffusionsetting.
LENT
Policy improvement. Given the current Q-function at temperature α, we update the diffusion
policybyfindinganewdriftuthatinducesamarginalactiondistributionπu(as)thatmatchesthe
|
improvedtargetdistributionπ (as) exp(Q(s,a)/α). Inourframework,thisimprovementstepis
∗
| ∝
exactlytheadjointmatchingproblemdescribedinSection2. Specifically,weupdatethecontroluby
performingafixed-pointiterationontheloss s (u). Asshownin[29,48],theonlyfixed-point
istheoptimalcontrolu withpathmeasureΠ L u A ∗ M . D S P inceΠu∗ =Π itparticularlyholdsΠu∗ =Π .
∗ ∗ 1 ∗1
AfterachangeofvariablesfromX toa,wehavethatπu(as)=π (as)asdesired.
1 ∗
| |
4.3 Trust-regionupdates
Itiswellknownthatpolicyupdatescanbeunstableinpractice,particularlyinon-policyRLwhere
thetargetdistributionshiftsrapidly[92,93]. Inspiredbypriorworksontrustregionoptimization
[78,92],weproposethefollowingconstrainedoptimizationscheme:
(cid:90) 1 (cid:20) 1 (cid:21)
min s (u) s.t. E u(X ,s,τ) u (X ,s,τ) 2 dτ ε, (18)
u LAMDP 0 X1∼ Π 1 u¯,Xτ∼ Π0 τ|1 2∥ τ − old τ ∥ ≤
(cid:124) (cid:123)(cid:122) (cid:125)
s (u)
LTR
whereε 0denotesthetrust-regionboundandu isthecontrolfunctionfromapreviousiteration.
old
≥
Themotivationbehind(18)istopreventoverlyaggressiveupdatestou,whichcouldleadtoacollapse
oftheactiondistributionordivergenceintheQ-functionestimation. Byexplicitlypenalizingthe
deviationofthenewdriftufromthepreviousiterateu ,weensurethatthediffusionmodelremains
old
withinalocalneighborhoodwherethecurrentQ-functionestimateisreliable.
WeapproachthisconstrainedproblemusingarelaxedLagrangianformalism,consideringtheloss
functional:
s (u,λ)= s (u)+λ( s (u) ε), (19)
LLAG LAMDP LTR −
where λ 0 is a Lagrange multiplier. We then solve the saddle point problem
max min ≥ (u,λ). Sincetheobjective s andtheconstraint s arebothquadratic
andt λ h≥u 0 sconv u ex L i L n A u G ,andassumingthefeasible L re A g M io D n P isnon-empty(which L h T o R ldsforanyε 0as
≥
u = u isafeasiblepoint),strongdualityholds[12]. Inpractice,weupdateλviadualdescent,
old
which,therefore,convergestotheuniqueoptimalsolution.
Importantly,theinclusionofthetrust-regionconstraintdoesnotbiasthefinalsolutionofthepolicy
improvementstepasoutlinedbelow.
Proposition4.2(Fixed-pointpreservation). Foranyλ 0,theoptimizationof s (u,λ)preserves
theuniquefixedpointoftheunconstrainedreciprocal
≥
adjointmatchingloss
Ls LAG
(u)in(15).
LAMDP
7

|           | AMDP(Ours) |              | AMDPBoN(Ours) |     | DIME  | DPPO          |     |
| --------- | ---------- | ------------ | ------------- | --- | ----- | ------------- | --- |
|           | FPO        |              | PPO           |     | REPPO | SPO           |     |
| 1000      |            |              |               | 45  |       |               |     |
|           |            | erocS MQI 30 | erocS MQI     |     |       |               |     |
| erocS MQI |            |              |               |     |       | erocS MQI 600 |     |
750
|     |     | 20  |     | 30  |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- |
400
| 500 |     | 10  |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- |
15
| 250 |     | 0   |     |     |     | 200 |     |
| --- | --- | --- | --- | --- | --- | --- | --- |
|     | 1e7 |     | 1e7 | 0   | 1e7 | 0   | 1e7 |
0
| 0 1 2 3 | 4 5 | 0 1 | 2 3 4 5 | 0 1 2 | 3 4 5 | 0 1 2 3 | 4 5 |
| ------- | --- | --- | ------- | ----- | ----- | ------- | --- |
Environment Steps Environment Steps Environment Steps Environment Steps
| (a)MJXDMC |     | (b)MJXHumanoid |     | (c)ManiSkill3 |     | (d)HumanoidBench |     |
| --------- | --- | -------------- | --- | ------------- | --- | ---------------- | --- |
Figure2: On-policyperformancecomparison. AggregatedIQMlearningcurvesacross(a)Mu-
JoCo Playground DMC, (b) MuJoCo Playground humanoid locomotion, (c) ManiSkill3, and (d)
| HumanoidBench. | Shadedregionsshow95%bootstrapconfidenceintervals. |     |     |     |     |     |     |
| -------------- | ------------------------------------------------- | --- | --- | --- | --- | --- | --- |
5 Experiments
WeevaluateAMDP’sperformanceon63differentenvironmentsfromtheMuJocoplayground[115],
ManiSkill[43],andthehigh-dimensionalHumanoidBench[94]benchmarksuitesintheon-policy
setting. WecompareAMDPagainststrongGaussianpolicybaselinesREPPO[108],PPO[93],SPO
[113],andagainstthediffusionpolicyapproachesDPPO[87],FPO[73],DIME[14]. Here,DPPO
andFPOapproximateatrustregionusingaPPO-likeclippedobjective,framingthemparticularly
suitable for the on-policy RL setting, whereas DIME is a state-of-the-art maximum entropy RL
algorithmandoptimizesthereverseKL.
Furthermore,weshowAMDP’sflexibilitybyadditionallyanalyzingitsperformanceonDMC’s[103]
sevencomplexdogandhumanoidenvironmentsintheoff-policysetting,wheresampleefficiency
iscrucial. Here,wecompareagainstthestrongdiffusion-basedbaselinesDIME[14],QSM[85],
Diff-QL[112]andConsistency-AC[26].
Everyexperimentisrepeatedfortenseeds,andwereportaggregatedreturnsusingtheinterquartile
mean(IQM)with95%confidenceintervalsbasedonstratifiedbootstrapping,asrecommendedby
Agarwaletal.[1]. FurtherexperimentaldetailscanbefoundinAppendixFandperenvironment
resultscanbefoundinAppendixG.
On-policy RL results. Fig. 2a visualizes the learning curves of all methods in the MuJoCo
PlaygroundDMCbenchmark. AMDPmatchesDIME’s[14]performanceandconvergesslightlyfaster
thanREPPOintermsofsampleefficiency. Importantly,AMDPhasacomparablewallclockspeed
(Table1)comparedtothehighlyefficient,Gaussian-basedREPPOalgorithm,indicatingthatdiffusion
policiescanbeefficientlytrainedwithAMDP.Onthemoresophisticatedhumanoidlocomotiontasksin
MuJoCoplayground(Fig. 2b),AMDPstartslearningsignificantlyfasterthanallbaselines,converging
tohighreturns,althoughREPPOeventuallysurpassesAMDP’sfinalperformanceslightly. However,
followingpreviousworksintheliterature[15,33,34,38,47,53,72],wecanreducestochasticity
duringevaluationbyproposingN = 16samplestotheQfunctionandchoosingtheonewiththe
highestreturn(AMDP BoN).ThisstochasticityreductionsignificantlyimprovesAMDP’sperformance
above all baselines. Interestingly, DIME performs poorly, indicating the need for a trust region
constrainedupdatemechanismincomplexon-policymethods. Inthetabletoproboticmanipulation
benchmarksfromManiSkill(Fig. 2c)AMDP,DIME,andREPPOperformsimilarly,whereasPPOand
SPOperformworse. Contrarytothis,Fig. 2dshowsthatinthemorecomplexandhigh-dimensional
HumanoidBenchenvironmentsthatincludewhole-bodymanipulationtasks,AMDPoutperformsall
baselinesbyalargemarginevenwithoutbest-of-Nsampling,indicatingthatAMDPscaleswellto
morecomplextasks.
Off-policyRLresults. Inadditiontotheon-policybenchmarks,weevaluateAMDPonthehigh-
dimensionaldogandhumanoidtasks(Fig.3). AMDPmatchesDIME’sperformanceandconverges
slightlyfasteronthedogenvironments(seeAppendixG),showingthatAMDP’sadjointmatching
objectiveisacompetitivepolicyoptimizationlossagainstDIME’sreverseKLlossintheoff-policy
RLsetting.
8

|     | AMDP(Ours)    |     |     | DIME    |     | Consistency-AC |     |        |                |           |       |
| --- | ------------- | --- | --- | ------- | --- | -------------- | --- | ------ | -------------- | --------- | ----- |
|     | QSM           |     |     | Diff-QL |     |                |     |        |                |           |       |
|     |               |     |     |         |     |                |     | Method | Steps Cartpole |           | G1    |
|     |               |     |     |         |     |                |     |        | Env. Upd.      | Env.      | Upd.  |
|     | erocS MQI 750 |     |     |         |     |                |     |        |                |           |       |
|     |               |     |     |         |     |                |     | REPPO  | – 83           | 948 9605  | 1014  |
|     | 500           |     |     |         |     |                |     | AMDP   | 16 404         | 994 10031 | 1113  |
|     |               |     |     |         |     |                |     | rev.KL | 16 404 9944    | 10041     | 11421 |
|     |               |     |     |         |     |                |     | AMDP   | 128 2738       | 991 13097 | 1117  |
250
|     |     |     |     |     |     |     |     | rev.KL | 128 2751 71659 | 13129 | 82101 |
| --- | --- | --- | --- | --- | --- | --- | --- | ------ | -------------- | ----- | ----- |
1e6
|     |     | 0   |     |     |     |     |     | Table1: | RuntimeofCartpoleBalanceand |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | ------- | --------------------------- | --- | --- |
0.0 0.2 0.4 0.6 0.8 1.0 G1JoystickRoughTerraintrainingiteration
|     |     |     |     |     |     |     |     | in ms. Env. | is the rollout; | Upd. | denotes |
| --- | --- | --- | --- | --- | --- | --- | --- | ----------- | --------------- | ---- | ------- |
Environment Steps
thenetworktrainingtime;16and128dif-
| Figure | 3: Off-policy |     | performance |     | comparison. |     | Ag- |     |     |     |     |
| ------ | ------------- | --- | ----------- | --- | ----------- | --- | --- | --- | --- | --- | --- |
fusionstepsarecompared.
| gregated | IQM | learning |        | curves  | on the | DMC           | dog and |     |     |     |     |
| -------- | --- | -------- | ------ | ------- | ------ | ------------- | ------- | --- | --- | --- | --- |
| humanoid |     | tasks.   | Shaded | regions | show   | 95% bootstrap |         |     |     |     |     |
confidenceintervals.
Algorithmablations. Todemonstratetheeffectivenessofourmethod,wesystematicallyablateall
changesonboththeMuJoCoPlaygroundDMCandHumanoidtasks.
WestartbyanalyzingwhetherthespecificSDEdesignchoice(Diracpriorµ )isresponsiblefor
0
AMDP’sperformance. Forthis,weoptimizethediffusionpolicywithDIME’sreverseKLobjective
andsimilarlydonotleverageatrustregionconstraint. Thisprovidesadirectcomparisonagainst
DIME,whichusesadifferentSDEstructure[89],isolatingthedesignchoice. Fig.4cand4dshow
matching performance, although DIME shows reduced variance. Furthermore, we switch to an
Ornstein-Uhlenbeck(OU)process(seeAppendixE.4fordetails)withourloss(AMDP-OU)andsee
comparableperformance. ThisindicatesthatAMDP’sperformancebenefitisnotinherenttothechosen
SDE.Incontrast,itcouldpotentiallybeimprovedbyutilizinglessnoise-demandingSDEs.
Next,weanalyzetheeffectofdifferentsquashingfunctionsontheperformanceinFig.5cand5d.
Hyperbolictangentsquashingperformssimilarlyonthelow-dimensionalcontroltasks,indicating
goodperformanceforanyapproximatelybang-bangpolicy. However, foractionselectioninthe
high-dimensionalhumanoidenvironments,theerrorfunctionimprovesperformancesignificantly,
whichindicatesthatthenumericalproperties(seeFig. 6andAppendixE.7)benefitoptimization
withintheactionbounds.
Moreover,weanalyzetheneedforatrustregioncontrolduringthepolicyupdateindiffusion-based
on-policyRLbydisablingthetrustregionandbyvaryingthedifferenttrustregionconstraintsϵin
Fig.5aand5b. Inbothcases,theperformancedropssignificantlywithouttheKLbound(ϵ= ),
∞
whereassmallerbounds(ϵ=0.01)convergemoreslowly.
Lastly, we utilize the simulation-free nature of AMDP’s objective and evaluate inference diffusion
stepcountsupto128inFig.4aandinFig.4b. Additionally,wesamplemultipleintermediatetimes
within(19)(batchrepetition)foreachstoreddenoisedaction,whichisfeasibleduetotheexpectation
underthereciprocalprojection. Thiscreatesatrainingsignalforabroadrangeoftime,justasthe
chainbackpropagationofthereverseKL.NotethatthisdatagenerationdoesnotincurfurtherSDE
simulationorevaluationoftheQ-function,makingitextremelycheaptocompute.Usingsignificantly
fewerstepscanbebeneficialintermsofsampleefficiency,atthecostofasmallfinalperformance
degradationintheMuJocoPlayground’scontrolenvironments(Fig.4a),whilethecomplexhumanoid
tasksrequiremorediffusionstepsandimproveslightlywiththeaddedprecision(Fig.4b).
Actor model scaling capability and wallclock efficiency. AMDP’s important benefit is that the
gradientsdonotneedtobebackpropagatedthroughthediffusionprocess,allowingefficienttraining
andscalingthetrainingtobiggerandmorecomplexmodels. Weinvestigatethisfeaturebytraining
alargediffusionpolicymodel(106Mparameters,i.e. approximately300timeslarger)asaproof
ofconceptandshowtheresultsinAppendixG.Additionally,wereportthewall-clocktimeforthe
trainingofthedifferentalgorithmswithmatchedcriticandactorcapacitiesforAMDP,forthereverse
9

|           | AMDP(default)       |              | 4steps  |           | 32steps        |     |           | 128steps |     |
| --------- | ------------------- | ------------ | ------- | --------- | -------------- | --- | --------- | -------- | --- |
|           | 16steps,20batchreps |              | AMDP-OU |           | Reverse-KLloss |     |           | DIME     |     |
| 1000      |                     |              |         | 1000      |                |     |           |          |     |
|           |                     | erocS MQI 30 |         |           |                |     |           | 30       |     |
| erocS MQI |                     |              |         | erocS MQI |                |     | erocS MQI |          |     |
| 750       |                     | 20           |         | 750       |                |     |           |          |     |
15
| 500 | 960         |       |       | 500 |         |        |     |         |     |
| --- | ----------- | ----- | ----- | --- | ------- | ------ | --- | ------- | --- |
|     |             | 10    |       |     | 900     |        |     |         |     |
|     | 880         |       |       |     |         |        |     | 0       |     |
| 250 |             | 0     |       | 250 | 750     |        |     |         |     |
|     |             |       |       |     | 600     |        |     | 15      |     |
| 0   | 8003 4 51e7 |       | 1e7   |     | 0 3     | 4 51e7 |     |         | 1e7 |
| 0 1 | 2 3 4 5     | 0 1 2 | 3 4 5 |     | 0 1 2 3 | 4 5    |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
(a)Diff.steps,DMC (b)Diff.steps,humanoid (c)Objective,DMC (d)Objective,humanoid
Figure 4: Ablations on diffusion discretization and policy improvement objective. Left pair
variesdiffusionstepsandreciprocalbatchrepetitions(one,unlessnoted);rightpaircomparesthe
defaultadjoint-matchinglossagainstreverse-KLoptimizationandDIME.Resultsareaggregated
overMuJoCoPlaygroundDMCandhumanoidtasks.
|               | AMDP(default) |              | ϵ =0.01 |               | ϵ =0.03    |        |           | ϵ =0.3  |     |
| ------------- | ------------- | ------------ | ------- | ------------- | ---------- | ------ | --------- | ------- | --- |
|               |               |              | KL      |               | KL         |        |           | KL      |     |
|               | ϵ =1.0        |              | ϵ =∞    |               | tanhsquash |        |           |         |     |
|               | KL            |              | KL      |               |            |        |           |         |     |
| 1000          |               |              |         | 1000          |            |        |           |         |     |
|               |               | erocS MQI 30 |         |               |            |        | erocS MQI | 30      |     |
| erocS MQI 750 |               |              |         | erocS MQI 750 |            |        |           |         |     |
|               |               | 20           |         |               |            |        |           | 20      |     |
| 500           |               | 10           |         | 500           | 900        |        |           | 10      |     |
| 250           |               | 0            |         | 250           | 750        |        |           | 0       |     |
| 0             | 1e7           |              | 1e7     |               | 0 600 3    | 4 51e7 |           |         | 1e7 |
|               |               | 10           |         |               |            |        |           | 10      |     |
| 0 1           | 2 3 4 5       | 0 1          | 2 3 4 5 |               | 0 1 2 3    | 4 5    |           | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
(a)TRsize,DMC (b)TRsize,humanoid (c)Squashing,DMC (d)Squashing,humanoid
Figure5: Ablationsontrust-regionsizeandactionsquashing. Leftpairvariesthetrust-region
bound ϵ , including the no-trust-region setting ϵ = . Right pair compares error-function
| KL  |     |     |     | KL  |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
∞
squashing against tanh squashing. Results are aggregated over MuJoCo Playground DMC and
humanoidtasks.
KLobjectivewithoutatrustregionandthehighlyfastandperformantGaussianbaselineREPPOin
Table1. Ourmethodshowsonlyasmallconstantoverheadofroughly10%forallupdatescompared
toREPPO,independentlyofthenumberofdiffusionsteps. Thisequatestoabout100milliseconds
periteration,whichbecomesunnoticeableinrelationtotherollouttimeofabouttensecondsforthe
(stillveryfast)MJXG1JoystickRoughTerrainenvironment. Incontrast,thereverseKLobjectiveis
alreadytentimesslowerwith16diffusionstepsandapproximatelydoublestheruntime,while128
diffusionstepsincura72-80xslowerupdate.
6 Conclusion
Inthiswork,weintroducedAdjointMatchingDiffusionPolicy(AMDP),anovelandhighlyscalable
frameworkfortrainingdiffusion-basedpoliciesincontinuousreinforcementlearning. Byformulating
maximum entropy RL as a stochastic optimal control problem, we leveraged reciprocal adjoint
matchingtotrainexpressivediffusionpoliciesinasimulation-freemanner. Thisapproacheffectively
circumvents the prohibitively high memory costs associated with backpropagating through the
diffusionprocessandthetheoreticalshortcomingsoftruncatedLangevindynamics. Furthermore,we
proposederrorfunctionactionsquashing,whichelegantlysimplifiesthetrainingobjectiveandensures
numericalstability,alongsideatrust-regionupdatemechanismthatguaranteesstablepolicyiteration
inonlinesettings. OurempiricalresultsdemonstratethatAMDPachievescompetitiveperformance
across diverse and complex continuous control benchmarks—including locomotion and contact-
richobjectmanipulation—whilesignificantlyreducingcomputationaloverhead. Ultimately,AMDP
providesatheoreticallygrounded,computationallyefficient,androbustpathwayfordeployinghighly
expressivegenerativepoliciesinreal-worldRLapplications.
10

References
[1] Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C Courville, and Marc
Bellemare. Deepreinforcementlearningattheedgeofthestatisticalprecipice. Advancesin
neuralinformationprocessingsystems,34:29304–29320,2021.
[2] BhavyaKumarAgrawalla,MichalNauman,KhushAgrawal,andAviralKumar. floq:Training
criticsviaflow-matchingforscalingcomputeinvalue-basedRL. InTheFourteenthInterna-
tionalConferenceonLearningRepresentations,2026. URLhttps://openreview.net/
forum?id=m14YNdmPAh.
[3] AnuragAjay,YilunDu,AbhiGupta,JoshuaB.Tenenbaum,TommiS.Jaakkola,andPulkit
Agrawal.Isconditionalgenerativemodelingallyouneedfordecisionmaking? InTheEleventh
InternationalConferenceonLearningRepresentations,ICLR2023,Kigali,Rwanda,May1-5,
2023.OpenReview.net,2023. URLhttps://openreview.net/forum?id=sP1fo2K9DFG.
[4] TaraAkhound-Sadegh,JarridRector-Brooks,JoeyBose,SarthakMittal,PabloLemos,Cheng-
HaoLiu,MarcinSendera,SiamakRavanbakhsh,GauthierGidel,YoshuaBengio,Nikolay
Malkin,andAlexanderTong.Iterateddenoisingenergymatchingforsamplingfromboltzmann
densities. InForty-firstInternationalConferenceonMachineLearning,2024. URLhttps:
//openreview.net/forum?id=gVjMwLDFoQ.
[5] Michael S Albergo, Mark Goldstein, Nicholas M Boffi, Rajesh Ranganath, and Eric
Vanden-Eijnden. Stochastic interpolants with data-dependent couplings. arXiv preprint
arXiv:2310.03725,2023.
[6] JuliusBerner,LorenzRichter,andKarenUllrich. Anoptimalcontrolperspectiveondiffusion-
basedgenerativemodeling. TransactionsonMachineLearningResearch,2024.
[7] KevinBlack,MichaelJanner,YilunDu,IlyaKostrikov,andSergeyLevine. Trainingdiffusion
modelswithreinforcementlearning. InTheTwelfthInternationalConferenceonLearning
Representations,2024.
[8] DenisBlessing,JuliusBerner,LorenzRichter,CarlesDomingo-Enrich,YuanqiDu,Arash
Vahdat,andGerhardNeumann. Trustregionconstrainedmeasuretransportinpathspacefor
stochasticoptimalcontrolandinference. arXivpreprintarXiv:2508.12511,2025.
[9] DenisBlessing,JuliusBerner,LorenzRichter,andGerhardNeumann. Underdampeddiffusion
bridgeswithapplicationstosampling.InTheThirteenthInternationalConferenceonLearning
Representations,2025.
[10] Denis Blessing, Xiaogang Jia, and Gerhard Neumann. End-to-end learning of Gaussian
mixturepriorsfordiffusionsampler. arXivpreprintarXiv:2503.00524,2025.
[11] VladimirIgorevichBogachevandMariaAparecidaSoaresRuas. Measuretheory,volume1.
Springer,2007.
[12] StephenBoydandLievenVandenberghe. Convexoptimization. Cambridgeuniversitypress,
2004.
[13] JamesBradbury,RoyFrostig,PeterHawkins,MatthewJamesJohnson,ChrisLeary,Dougal
Maclaurin,GeorgeNecula,AdamPaszke,JakeVanderPlas,SkyeWanderman-Milne,etal.
Jax: Autogradandxla. AstrophysicsSourceCodeLibrary,pagesascl–2111,2021.
[14] OnurCelik, ZechuLi, DenisBlessing, GeLi, DanielPalanicek, JanPeters, GeorgiaChal-
vatzaki,andGerhardNeumann. DIME:Diffusion-basedmaximumentropyreinforcement
learning. arXivpreprintarXiv:2502.02316,2025.
[15] HuayuChen,ChengLu,ChengyangYing,HangSu,andJunZhu. Offlinereinforcementlearn-
ingviahigh-fidelitygenerativebehaviormodeling. InTheEleventhInternationalConference
onLearningRepresentations,ICLR2023,Kigali,Rwanda,May1-5,2023.OpenReview.net,
2023. URLhttps://openreview.net/forum?id=42zs3qa2kpy.
11

[16] HuayuChen, ChengLu, ZhengyiWang, HangSu, andJunZhu. Scoreregularizedpolicy
optimizationthroughdiffusionbehavior. InTheTwelfthInternationalConferenceonLearning
Representations,2024. URLhttps://openreview.net/forum?id=xCRr9DrolJ.
[17] TianyiChen,HaitongMa,NaLi,KaiWang,andBoDai. One-stepflowpolicymirrordescent,
2025. URLhttps://arxiv.org/abs/2507.23675.
[18] TianyuChen,ZhendongWang,andMingyuanZhou. Diffusionpoliciescreatingatrustregion
forofflinereinforcementlearning. InTheThirty-eighthAnnualConferenceonNeuralInforma-
tionProcessingSystems,2024. URLhttps://openreview.net/forum?id=74c9EOng9C.
[19] YongxinChen,TryphonTGeorgiou,andMichelePavon. Ontherelationbetweenoptimal
transportandSchrödingerbridges: Astochasticcontrolviewpoint. JournalofOptimization
TheoryandApplications,169(2):671–691,2016.
[20] YuhuiChen,HaoranLi,andDongbinZhao. Boostingcontinuouscontrolwithconsistency
policy. InMehdiDastani,JaimeSimãoSichman,NatashaAlechina,andVirginiaDignum,edi-
tors,Proceedingsofthe23rdInternationalConferenceonAutonomousAgentsandMultiagent
Systems,AAMAS2024,Auckland,NewZealand,May6-10,2024,pages335–344.International
FoundationforAutonomousAgentsandMultiagentSystems/ACM,2024. doi: 10.5555/
3635637.3662882. URLhttps://dl.acm.org/doi/10.5555/3635637.3662882.
[21] ChengChi,ZhenjiaXu,SiyuanFeng,EricCousineau,YilunDu,BenjaminBurchfiel,Russ
Tedrake,andShuranSong. Diffusionpolicy: Visuomotorpolicylearningviaactiondiffusion.
TheInternationalJournalofRoboticsResearch,44(10-11):1684–1704,2025.
[22] ThomasMCover. Elementsofinformationtheory. JohnWiley&Sons,1999.
[23] Paolo Dai Pra. A stochastic control approach to reciprocal diffusion processes. Applied
mathematicsandOptimization,23(1):313–329,1991.
[24] ShutongDing,KeHu,ZhenhaoZhang,KanRen,WeinanZhang,JingyiYu,JingyaWang,and
YeShi. Diffusion-basedreinforcementlearningviaq-weightedvariationalpolicyoptimization.
InTheThirty-eighthAnnualConferenceonNeuralInformationProcessingSystems,2024.
URLhttps://openreview.net/forum?id=UWUUVKtKeu.
[25] ShutongDing,KeHu,ShanZhong,HaoyangLuo,WeinanZhang,JingyaWang,JunWang,
andYeShi. GenPO:Generativediffusionmodelsmeeton-policyreinforcementlearning. In
TheThirty-ninthAnnualConferenceonNeuralInformationProcessingSystems,2026. URL
https://openreview.net/forum?id=BmRNz1TpCc.
[26] ZihanDingandChiJin. Consistencymodelsasarichandefficientpolicyclassforreinforce-
mentlearning. InTheTwelfthInternationalConferenceonLearningRepresentations,2024.
URLhttps://openreview.net/forum?id=v8jdwkUNXb.
[27] CarlesDomingo-Enrich,JiequnHan,BrandonAmos,JoanBruna,andRickyTChen. Stochas-
tic optimal control matching. Advances in Neural Information Processing Systems, 37:
112459–112504,2024.
[28] Carles Domingo-Enrich, Michal Drozdzal, Brian Karrer, and Ricky T. Q. Chen. Adjoint
matching: Fine-tuning flow and diffusion generative models with memoryless stochastic
optimal control. In International Conference on Learning Representations (ICLR), 2025.
arXiv:2409.08861.
[29] Carles Domingo-Enrich, Michal Drozdzal, Brian Karrer, and Ricky T. Q. Chen. Adjoint
matching: Fine-tuning flow and diffusion generative models with memoryless stochastic
optimalcontrol. InTheThirteenthInternationalConferenceonLearningRepresentations,
2025.
[30] Perry Dong, Qiyang Li, Dorsa Sadigh, and Chelsea Finn. EXPO: Stable reinforcement
learningwithexpressivepolicies. InTheFourteenthInternationalConferenceonLearning
Representations,2026. URLhttps://openreview.net/forum?id=aFjSjkB6CV.
12

[31] PerryDong,ChongyiZheng,ChelseaFinn,DorsaSadigh,andBenjaminEysenbach. Value
flows. InTheFourteenthInternationalConferenceonLearningRepresentations,2026. URL
https://openreview.net/forum?id=2VyNYUVF2k.
[32] XiaoyiDong,JianCheng,andXiSherylZhang. Maximumentropyreinforcementlearning
withdiffusionpolicy. InForty-secondInternationalConferenceonMachineLearning,2025.
URLhttps://openreview.net/forum?id=CpjKXe9rY7.
[33] XiaoyiDong,XiSherylZhang,andJianCheng. Meanflowpolicyoptimization,2026. URL
https://arxiv.org/abs/2604.14698.
[34] LinjiajieFang,RuoxueLiu,JingZhang,WenjiaWang,andBingyiJing. Diffusionactor-critic:
Formulatingconstrainedpolicyiterationasdiffusionnoiseregressionforofflinereinforcement
learning. In The Thirteenth International Conference on Learning Representations, ICLR
2025,Singapore,April24-28,2025.OpenReview.net,2025. URLhttps://openreview.
net/forum?id=ldVkAO09Km.
[35] JesseFarebrother,JordiOrbay,QuanVuong,AdrienAliTaiga,YevgenChebotar,TedXiao,
Alex Irpan, Sergey Levine, Pablo Samuel Castro, Aleksandra Faust, Aviral Kumar, and
RishabhAgarwal. Stopregressing: Trainingvaluefunctionsviaclassificationforscalable
deepRL. InForty-firstInternationalConferenceonMachineLearning,2024. URLhttps:
//openreview.net/forum?id=dVpFKfqF3R.
[36] Hans Föllmer. Random fields and diffusion processes. In École d’Été de Probabilités de
Saint-FlourXV–XVII,1985–87,pages101–203.Springer,1988.
[37] RobertFortet. Résolutiond’unsystèmed’équationsdem.schrödinger. Journaldemathéma-
tiquespuresetappliquées,19(1-4):83–105,1940.
[38] Chen-XiaoGao,ChenyangWu,MingjunCao,ChenjunXiao,YangYu,andZongzhangZhang.
Behavior-regularizeddiffusionpolicyoptimizationforofflinereinforcementlearning. InForty-
secondInternationalConferenceonMachineLearning,2025. URLhttps://openreview.
net/forum?id=pUCYJ9JJuZ.
[39] ChenxiaoGao,EdwardChen,TianyiChen,andBoDai. Flowrl: Ataxonomyandmodular
frameworkforreinforcementlearningwithdiffusionpolicies,2026. URLhttps://arxiv.
org/abs/2603.27450.
[40] TingGao,StavrosOrfanoudakis,NanLin,ElvinIsufi,WinnieDaamen,andSergeHoogen-
doorn. Flowmatchingpolicywithentropyregularization,2026. URLhttps://arxiv.org/
abs/2603.17685.
[41] YuehuGong,ZeyuanWang,YulinChen,andYanweiFu. Proximalpolicyoptimizationin
pathspace: Aschrödingerbridgeperspective,2026. URLhttps://arxiv.org/abs/2603.
21621.
[42] WonjoonGooandScottNiekum. Knowyourboundaries: Thenecessityofexplicitbehavioral
cloninginofflinerl,2022. URLhttps://arxiv.org/abs/2206.00695.
[43] JiayuanGu,FanboXiang,XuanlinLi,ZhanLing,XiqiangLiu,TongzhouMu,YiheTang,
StoneTao,XinyueWei,YunchaoYao,XiaodiYuan,PengweiXie,ZhiaoHuang,RuiChen,
and Hao Su. Maniskill2: A unified benchmark for generalizable manipulation skills. In
InternationalConferenceonLearningRepresentations,2023.
[44] TuomasHaarnoja,HaoranTang,PieterAbbeel,andSergeyLevine. Reinforcementlearning
with deep energy-based policies. In International conference on machine learning, pages
1352–1361.PMLR,2017.
[45] TuomasHaarnoja, AurickZhou, Pieter Abbeel, and Sergey Levine. Softactor-critic: Off-
policymaximumentropydeepreinforcementlearningwithastochasticactor. InInternational
conferenceonmachinelearning,pages1861–1870.Pmlr,2018.
13

[46] TuomasHaarnoja,AurickZhou,KristianHartikainen,GeorgeTucker,SehoonHa,JieTan,
VikashKumar,HenryZhu,AbhishekGupta,PieterAbbeel,andSergeyLevine.Softactor-critic
algorithmsandapplications,2019. URLhttps://arxiv.org/abs/1812.05905.
[47] PhilippeHansen-Estruch,IlyaKostrikov,MichaelJanner,JakubGrudzienKuba,andSergey
Levine. IDQL:implicitq-learningasanactor-criticmethodwithdiffusionpolicies. CoRR,
abs/2304.10573, 2023. doi: 10.48550/ARXIV.2304.10573. URL https://doi.org/10.
48550/arXiv.2304.10573.
[48] AaronHavens,BenjaminKurtMiller,BingYan,CarlesDomingo-Enrich,AnuroopSriram,
BrandonWood,DanielLevine,BinHu,BrandonAmos,BrianKarrer,etal. Adjointsampling:
Highlyscalablediffusionsamplersviaadjointmatching. arXivpreprintarXiv:2504.11713,
2025.
[49] JonathanHo,AjayJain,andPieterAbbeel.Denoisingdiffusionprobabilisticmodels.Advances
inneuralinformationprocessingsystems,33:6840–6851,2020.
[50] HaqueIshfaq,GuangyuanWang,SamiNurIslam,andDoinaPrecup. Langevinsoftactor-
critic: Efficient exploration through uncertainty-driven critic learning. In The Thirteenth
InternationalConferenceonLearningRepresentations,2025. URLhttps://openreview.
net/forum?id=FvQsk3la17.
[51] VineetJain,TaraAkhound-Sadegh,andSiamakRavanbakhsh. Samplingfromenergy-based
policies using diffusion. In Reinforcement Learning Conference, 2025. URL https://
openreview.net/forum?id=LEBzhd3TQ9.
[52] MichaelJanner,YilunDu,JoshuaB.Tenenbaum,andSergeyLevine. Planningwithdiffusion
forflexiblebehaviorsynthesis. InKamalikaChaudhuri,StefanieJegelka,LeSong,Csaba
Szepesvári, Gang Niu, and Sivan Sabato, editors, International Conference on Machine
Learning,ICML2022,17-23July2022,Baltimore,Maryland,USA,ProceedingsofMachine
Learning Research, pages 9902–9915. PMLR, 2022. URL https://proceedings.mlr.
press/v162/janner22a.html.
[53] Bingyi Kang, Xiao Ma, Chao Du, Tianyu Pang, and Shuicheng Yan. Efficient dif-
fusion policies for offline reinforcement learning. In Alice Oh, Tristan Naumann,
Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine, editors, Advances
in Neural Information Processing Systems 36: Annual Conference on Neural Informa-
tion Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10
- 16, 2023, 2023. URL http://papers.nips.cc/paper_files/paper/2023/hash/
d45e0bfb5a39477d56b55c0824200008-Abstract-Conference.html.
[54] TeroKarras,MiikaAittala,TimoAila,andSamuliLaine. Elucidatingthedesignspaceof
diffusion-basedgenerativemodels. Advancesinneuralinformationprocessingsystems,35:
26565–26577,2022.
[55] Donghyeon Ki, Hee-Jun Ahn, Kyungyoon Kim, and Byung-Jun Lee. Direct soft-policy
samplingvialangevindynamics,2026. URLhttps://arxiv.org/abs/2602.07873.
[56] SolomonKullback. Probabilitydensitieswithgivenmarginals. TheAnnalsofMathematical
Statistics,39(4):1236–1243,1968.
[57] Hojoon Lee, Youngdo Lee, Takuma Seno, Donghu Kim, Peter Stone, and Jaegul Choo.
Hypersphericalnormalizationforscalabledeepreinforcementlearning. In42ndInternational
ConferenceonMachineLearning,ICML2025.MLResearchPress,2025.
[58] ChristianLéonard. AsurveyoftheSchrödingerproblemandsomeofitsconnectionswith
optimaltransport. arXivpreprintarXiv:1308.0215,2013.
[59] QiyangLiandSergeyLevine. Q-learningwithadjointmatching. InTheFourteenthInterna-
tionalConferenceonLearningRepresentations,2026. URLhttps://openreview.net/
forum?id=vd4eNAdtO6.
14

[60] QiyangLi,ZhiyuanZhou,andSergeyLevine. Reinforcementlearningwithactionchunking.
InTheThirty-ninthAnnualConferenceonNeuralInformationProcessingSystems,2026. URL
https://openreview.net/forum?id=XUks1Y96NR.
[61] Zechu Li, Rickmer Krohn, Tao Chen, Anurag Ajay, Pulkit Agrawal, and Georgia Chal-
vatzaki. Learningmultimodalbehaviorsfromscratchwithdiffusionpolicygradient. CoRR,
abs/2406.00681, 2024. doi: 10.48550/ARXIV.2406.00681. URL https://doi.org/10.
48550/arXiv.2406.00681.
[62] YaronLipman,RickyT.Q.Chen,HeliBen-Hamu,MaximilianNickel,andMatthewLe. Flow
matchingforgenerativemodeling. InTheEleventhInternationalConferenceonLearning
Representations,2023. URLhttps://openreview.net/forum?id=PqvMRDCJT9t.
[63] Guan-HorngLiu,JaemooChoi,YongxinChen,BenjaminKurtMiller,andRickyTQChen.
AdjointSchrödingerBridgeSampler. arXivpreprintarXiv:2506.22565,2025.
[64] JieLiu,GongyeLiu,JiajunLiang,YangguangLi,JiahengLiu,XintaoWang,PengfeiWan,
DiZhang,andWanliOuyang. Flow-grpo: Trainingflowmatchingmodelsviaonlinerl,2025.
URLhttps://arxiv.org/abs/2505.05470.
[65] JieLiu,GongyeLiu,JiajunLiang,YangguangLi,JiahengLiu,XintaoWang,PengfeiWan,
DiZHANG,andWanliOuyang. Flow-GRPO:TrainingflowmatchingmodelsviaonlineRL.
InTheThirty-ninthAnnualConferenceonNeuralInformationProcessingSystems,2026. URL
https://openreview.net/forum?id=oCBKGw5HNf.
[66] XingchaoLiu,LemengWu,MaoYe,andQiangLiu. Letusbuildbridges: Understandingand
extendingdiffusiongenerativemodels. arXivpreprintarXiv:2208.14699,2022.
[67] ChengLu,HuayuChen,JianfeiChen,HangSu,ChongxuanLi,andJunZhu. Contrastive
energypredictionforexactenergy-guideddiffusionsamplinginofflinereinforcementlearning.
InAndreasKrause,EmmaBrunskill,KyunghyunCho,BarbaraEngelhardt,SivanSabato,and
JonathanScarlett,editors,InternationalConferenceonMachineLearning,ICML2023,23-29
July2023,Honolulu,Hawaii,USA,ProceedingsofMachineLearningResearch,pages22825–
22855.PMLR,2023. URLhttps://proceedings.mlr.press/v202/lu23d.html.
[68] LeiLv,YunfeiLi,YuLuo,FuchunSun,TaoKong,JiafengXu,andXiaoMa.Flow-basedpolicy
foronlinereinforcementlearning. InTheThirty-ninthAnnualConferenceonNeuralInforma-
tionProcessingSystems,2026. URLhttps://openreview.net/forum?id=CANUXhPoyn.
[69] LeiLv,YunfeiLi,YuLuo,FuchunSun,andXiaoMa. Flac: Maximumentropyrlviakinetic
energyregularizedbridgematching,2026. URLhttps://arxiv.org/abs/2602.12829.
[70] Haitong Ma, Tianyi Chen, Kai Wang, Na Li, and Bo Dai. Efficient online reinforcement
learningfordiffusionpolicy. InForty-secondInternationalConferenceonMachineLearning,
2025. URLhttps://openreview.net/forum?id=6Anv3KB9lz.
[71] HaitongMa,OfirNabati,AvivRosenberg,BoDai,OranLang,IdanSzpektor,CraigBoutilier,
NaLi,ShieMannor,LiorShani,etal. Reinforcementlearningwithdiscretediffusionpolicies
forcombinatorialactionspaces. arXivpreprintarXiv:2509.22963,2025.
[72] LiyuanMao,HaoranXu,XianyuanZhan,WeinanZhang,andAmyZhang. Diffusion-dice:
In-samplediffusionguidanceforofflinereinforcementlearning. InAmirGlobersons,Lester
Mackey,DanielleBelgrave,AngelaFan,UlrichPaquet,JakubM.Tomczak,andChengZhang,
editors,AdvancesinNeuralInformationProcessingSystems38:AnnualConferenceonNeural
InformationProcessingSystems2024, NeurIPS2024, Vancouver, BC,Canada, December
10-15,2024,2024. URLhttp://papers.nips.cc/paper_files/paper/2024/hash/
b2fea79b1137d917e8b7cce9434ab5fa-Abstract-Conference.html.
[73] David McAllister, Songwei Ge, Brent Yi, Chung Min Kim, Ethan Weber, Hongsuk Choi,
HaiwenFeng,andAngjooKanazawa. Flowmatchingpolicygradients. InTheFourteenth
InternationalConferenceonLearningRepresentations,2026. URLhttps://openreview.
net/forum?id=eoEmoKoQpJ.
15

[74] MichalNauman,MateuszOstaszewski,KrzysztofJankowski,PiotrMiłos´,andMarekCygan.
Bigger,regularized,optimistic: scalingforcomputeandsampleefficientcontinuouscontrol.
Advancesinneuralinformationprocessingsystems,37:113038–113071,2024.
[75] NikolasNüskenandLorenzRichter. Solvinghigh-dimensionalHamilton–Jacobi–Bellman
PDEsusingneuralnetworks: perspectivesfromthetheoryofcontrolleddiffusionsandmea-
suresonpathspace. Partialdifferentialequationsandapplications,2:1–48,2021.
[76] NikolasNüskenandLorenzRichter. Solvinghigh-dimensionalhamilton–jacobi–bellmanpdes
usingneuralnetworks: perspectivesfromthetheoryofcontrolleddiffusionsandmeasureson
pathspace. Partialdifferentialequationsandapplications,2(4):48,2021.
[77] BerntØksendal. Stochasticdifferentialequations. InStochasticdifferentialequations: an
introductionwithapplications,pages38–50.Springer,2003.
[78] Fabian Otto, Philipp Becker, Ngo Anh Vien, Hanna Carolin Ziesche, and Gerhard Neu-
mann. Differentiable trust region layers for deep reinforcement learning. arXiv preprint
arXiv:2101.09207,2021.
[79] Daniel Palenicek, Florian Vogt, Joe Watson, Ingmar Posner, and Jan Peters. XQC: Well-
conditionedoptimizationacceleratesdeepreinforcementlearning. InTheFourteenthInter-
nationalConferenceonLearningRepresentations,2026. URLhttps://openreview.net/
forum?id=tx1ZvypKqS.
[80] GeorgePapamakarios,EricNalisnick,DaniloJimenezRezende,ShakirMohamed,andBalaji
Lakshminarayanan. Normalizingflowsforprobabilisticmodelingandinference. Journalof
MachineLearningResearch,22(57):1–64,2021.
[81] SeohongPark,QiyangLi,andSergeyLevine. Flowq-learning. InForty-secondInternational
Conference on Machine Learning, 2025. URL https://openreview.net/forum?id=
KVf2SFL1pi.
[82] WilliamPeeblesandSainingXie. Scalablediffusionmodelswithtransformers. arXivpreprint
arXiv:2212.09748,2022.
[83] EthanPerez,FlorianStrub,HarmdeVries,VincentDumoulin,andAaronCourville. Film:
Visualreasoningwithageneralconditioninglayer,2017. URLhttps://arxiv.org/abs/
1709.07871.
[84] Jan Peters, Katharina Mulling, and Yasemin Altun. Relative entropy policy search. In
ProceedingsoftheAAAIConferenceonArtificialIntelligence,volume24,pages1607–1612,
2010.
[85] MichaelPsenka,AlejandroEscontrela,PieterAbbeel,andYiMa. Learningadiffusionmodel
policyfromrewardsviaq-scorematching. InRuslanSalakhutdinov,ZicoKolter,KatherineA.
Heller,AdrianWeller,NuriaOliver,JonathanScarlett,andFelixBerkenkamp,editors,Forty-
firstInternationalConferenceonMachineLearning,ICML2024,Vienna,Austria,July21-27,
2024, ProceedingsofMachineLearningResearch, pages41163–41182.PMLR/OpenRe-
view.net,2024. URLhttps://proceedings.mlr.press/v235/psenka24a.html.
[86] Xiaotian Qiu, LukaiChen, Jinhao Li, Qi Sun, Cheng Zhuo, and Guohao Dai. Score-flow:
Complete distributional control via score-based reinforcement learning for flow matching,
2026. URLhttps://arxiv.org/abs/2604.10962.
[87] AllenZ.Ren,JustinLidard,LarsLienAnkile,AnthonySimeonov,PulkitAgrawal,Anirudha
Majumdar,BenjaminBurchfiel,HongkaiDai,andMaxSimchowitz. Diffusionpolicypolicy
optimization. InTheThirteenthInternationalConferenceonLearningRepresentations,ICLR
2025,Singapore,April24-28,2025.OpenReview.net,2025. URLhttps://openreview.
net/forum?id=mEpqHvbD2h.
[88] MoritzReuss,MaximilianLi,XiaogangJia,andRudolfLioutikov. Goalconditionedimitation
learningusingscore-baseddiffusionpolicies. InRobotics: ScienceandSystems,2023.
16

[89] LorenzRichterandJuliusBerner. Improvedsamplingvialearneddiffusions. InInternational
ConferenceonLearningRepresentations,2024.
[90] Ludger Rüschendorf and Wolfgang Thomsen. Note on the schrödinger equation and i-
projections. Statistics&probabilityletters,17(5):369–375,1993.
[91] ErwinSchrödinger. Überdieumkehrungdernaturgesetze. VerlagderAkademiederWis-
senschafteninKommissionbeiWalterDeGruyteru...,1931.
[92] JohnSchulman, SergeyLevine, PieterAbbeel, MichaelJordan, andPhilippMoritz. Trust
regionpolicyoptimization.InInternationalconferenceonmachinelearning,pages1889–1897.
PMLR,2015.
[93] JohnSchulman,FilipWolski,PrafullaDhariwal,AlecRadford,andOlegKlimov. Proximal
policyoptimizationalgorithms. arXivpreprintarXiv:1707.06347,2017.
[94] CarmeloSferrazza,Dun-MingHuang,XingyuLin,YoungwoonLee,andPieterAbbeel. Hu-
manoidbench: Simulatedhumanoidbenchmarkforwhole-bodylocomotionandmanipulation,
2024.
[95] NoamShazeer. GLUvariantsimprovetransformer. arXivpreprintarXiv:2002.05202,2020.
[96] Yuyang Shi, Valentin De Bortoli, Andrew Campbell, and Arnaud Doucet. Diffusion
Schrödinger bridge matching. Advances in Neural Information Processing Systems, 36:
62183–62223,2023.
[97] Chris Snyder, Thomas Bengtsson, Peter Bickel, and Jeff Anderson. Obstacles to high-
dimensionalparticlefiltering. MonthlyWeatherReview,136(12):4629–4640,2008.
[98] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep un-
supervisedlearningusingnonequilibriumthermodynamics. InInternationalConferenceon
MachineLearning,pages2256–2265.PMLR,2015.
[99] JiamingSong,ChenlinMeng,andStefanoErmon. Denoisingdiffusionimplicitmodels. arXiv
preprintarXiv:2010.02502,2020.
[100] YangSong,JaschaSohl-Dickstein,DiederikPKingma,AbhishekKumar,StefanoErmon,and
BenPoole. Score-basedgenerativemodelingthroughstochasticdifferentialequations. arXiv
preprintarXiv:2011.13456,2020.
[101] StoneTao,FanboXiang,ArthShukla,YuzheQin,XanderHinrichsen,XiaodiYuan,Chen
Bao,XinsongLin,YulinLiu,Tse-KaiChan,YuanGao,XuanlinLi,TongzhouMu,NanXiao,
ArnavGurha,VisweshN,YongWooChoi,Yen-RuChen,ZhiaoHuang,RobertoCalandra,Rui
Chen,ShanLuo,andHaoSu. Maniskill3: GPUparallelizedrobotsimulationandrendering
for generalizable embodied AI. In 7th Robot Learning Workshop: Towards Robots with
Human-LevelAbilities,2025. URLhttps://openreview.net/forum?id=GgTxudXaU8.
[102] MarcToussaint. Robottrajectoryoptimizationusingapproximateinference. InProceedings
ofthe26thannualinternationalconferenceonmachinelearning,pages1049–1056,2009.
[103] SaranTunyasuvunakool,AlistairMuldal,YotamDoron,SiqiLiu,StevenBohez,JoshMerel,
TomErez,TimothyLillicrap,NicolasHeess,andYuvalTassa. dm_control: Softwareandtasks
forcontinuouscontrol. SoftwareImpacts,6:100022,2020.
[104] SaranTunyasuvunakool,AlistairMuldal,YotamDoron,SiqiLiu,StevenBohez,JoshMerel,
TomErez,TimothyLillicrap,NicolasHeess,andYuvalTassa. dm_control: Softwareandtasks
forcontinuouscontrol. SoftwareImpacts,6:100022,2020. ISSN2665-9638. doi: 10.1016/j.
simpa.2020.100022. URLhttps://www.sciencedirect.com/science/article/pii/
S2665963820300099.
[105] FranciscoVargas,WillGrathwohl,andArnaudDoucet. Denoisingdiffusionsamplers. arXiv
preprintarXiv:2302.13834,2023.
17

[106] Francisco Vargas, Andrius Ovsianas, David Fernandes, Mark Girolami, Neil D Lawrence,
andNikolasNüsken. BayesianlearningvianeuralSchrödinger–Föllmerflows. Statisticsand
Computing,33(1):3,2023.
[107] FranciscoVargas,ShreyasPadhy,DenisBlessing,andNikolasNüsken. Transportmeetsvaria-
tionalinference: ControlledMonteCarlodiffusions. InTheTwelfthInternationalConference
onLearningRepresentations,2024.
[108] ClaasAVoelcker,AxelBrunnbauer,MarcelHussing,MichalNauman,PieterAbbeel,Radu
Grosu, Eric Eaton, Amir massoud Farahmand, and Igor Gilitschenski. Relative entropy
pathwise policy optimization. In The Fourteenth International Conference on Learning
Representations,2026. URLhttps://openreview.net/forum?id=4vmm8mlHkS.
[109] GefeiWang,YulingJiao,QianXu,YangWang,andCanYang. Deepgenerativelearningvia
Schrödingerbridge. InInternationalconferenceonmachinelearning,pages10794–10804.
PMLR,2021.
[110] YinuoWang,LikunWang,YuxuanJiang,WenjunZou,TongLiu,XujieSong,WenxuanWang,
LimingXiao,JiangWu,JingliangDuan,andShengboEbenLi. Diffusionactor-criticwith
entropyregulator. InProceedingsofthe38thInternationalConferenceonNeuralInformation
Processing Systems, NIPS ’24, Red Hook, NY, USA, 2024. Curran Associates Inc. ISBN
9798331314385.
[111] Yinuo Wang, Likun Wang, Mining Tan, Wenjun Zou, Xujie Song, Wenxuan Wang, Tong
Liu, GuojianZhan, TianzeZhu, ShiqiLiu, ZeyuHe, FeihongZhang, JingliangDuan, and
Shengbo Eben Li. Enhanced dacer algorithm with high diffusion efficiency, 2025. URL
https://arxiv.org/abs/2505.23426.
[112] ZhendongWang,JonathanJ.Hunt,andMingyuanZhou. Diffusionpoliciesasanexpressive
policyclassforofflinereinforcementlearning. InTheEleventhInternationalConferenceon
LearningRepresentations,ICLR2023,Kigali,Rwanda,May1-5,2023.OpenReview.net,2023.
URLhttps://openreview.net/forum?id=AHvFDPi-FA.
[113] Zhengpeng Xie, Qiang Zhang, Fan Yang, Marco Hutter, and Renjing Xu. Simple policy
optimization. InInternationalConferenceonMachineLearning,pages68813–68824.PMLR,
2025.
[114] LongYang,ZhixiongHuang,FenghaoLei,YucunZhong,YimingYang,CongFang,Shiting
Wen,BinbinZhou,andZhouchenLin. Policyrepresentationviadiffusionprobabilitymodel
forreinforcementlearning. CoRR,abs/2305.13122,2023. doi: 10.48550/ARXIV.2305.13122.
URLhttps://doi.org/10.48550/arXiv.2305.13122.
[115] KevinZakka,BaruchTabanpour,QiayuanLiao,MustafaHaiderbhai,SamuelHolt,JingYuan
Luo, Arthur Allshire, Erik Frey, Koushil Sreenath, Lueder A. Kahrs, Carlo Sferrazza, Yu-
val Tassa, and Pieter Abbeel. Mujoco playground: An open-source framework for gpu-
accelerated robot learning and sim-to-real transfer., 2025. URL https://github.com/
google-deepmind/mujoco_playground.
[116] GuojianZhan,LetianTao,PengchengWang,YixiaoWang,YuxinChen,YihengLi,Hongyang
Li,MasayoshiTomizuka,andShengboEbenLi. Meanflowpolicywithinstantaneousvelocity
constraintforone-stepactiongeneration.InTheFourteenthInternationalConferenceonLearn-
ingRepresentations,2026. URLhttps://openreview.net/forum?id=mIeKe74W43.
[117] QinshengZhangandYongxinChen. PathIntegralSampler: astochasticcontrolapproachfor
sampling. InInternationalConferenceonLearningRepresentations,2022.
[118] Shiyuan Zhang, Weitong Zhang, and Quanquan Gu. Energy-weighted flow matching for
offline reinforcement learning. In The Thirteenth International Conference on Learning
Representations, ICLR 2025, Singapore, April 24-28, 2025. OpenReview.net, 2025. URL
https://openreview.net/forum?id=HA0oLUvuGI.
18

[119] TongheZhang,ChaoYu,SichangSu,andYuWang. Reinflow: Fine-tuningflowmatching
policywithonlinereinforcementlearning. InTheThirty-ninthAnnualConferenceonNeu-
ralInformationProcessingSystems,2026. URLhttps://openreview.net/forum?id=
ACagRwCCqu.
[120] YixianZhang,Shu’angYu,TongheZhang,MoGuang,HaojiaHui,KaiwenLong,YuWang,
ChaoYu,andWenboDing. SACflow: Sample-efficientreinforcementlearningofflow-based
policiesviavelocity-reparameterizedsequentialmodeling. InTheFourteenthInternational
ConferenceonLearningRepresentations,2026. URLhttps://openreview.net/forum?
id=zZvWj4JrYj.
[121] Hai Zhong, Zhuoran Li, Xun Wang, and Longbo Huang. Reparameterization flow policy
optimization,2026. URLhttps://arxiv.org/abs/2602.03501.
[122] BrianDZiebart,AndrewLMaas,JAndrewBagnell,AnindKDey,etal. Maximumentropy
inversereinforcementlearning. InAaai,volume8,pages1433–1438.Chicago,IL,USA,2008.
19

Appendix
A Technicaldetails 21
A.1 Additionalnotation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
A.2 Technicalassumptions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
A.3 Usefulidentities . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
B Proofs 21
C Broaderimpactandlimitations 23
D Relatedworks 23
D.1 DiffusionPoliciesinOnlineReinforcementLearning. . . . . . . . . . . . . . . . . 23
D.2 DiffusionPoliciesinOfflineReinforcementLearning. . . . . . . . . . . . . . . . 24
E Furtheralgorithmicdetails 24
E.1 Abriefintroductiontostochasticoptimalcontrol . . . . . . . . . . . . . . . . . . 24
E.2 Schrödingerbridgesandtheirconnectiontostochasticoptimalcontrol . . . . . . . 25
E.3 Referenceprocessandconditionalmarginals. . . . . . . . . . . . . . . . . . . . . 26
E.4 ExtensiontoOrnstein-Uhlenbeckprocesses . . . . . . . . . . . . . . . . . . . . . 26
E.5 Policyiterationforadjointmatchingdiffusionpolicy . . . . . . . . . . . . . . . . 28
E.6 Temperatureauto-tuning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
E.7 Furtherdetailsonactionsquashing . . . . . . . . . . . . . . . . . . . . . . . . . . 29
E.8 Implementationdetails . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 32
E.9 Detailedalgorithmicdescription . . . . . . . . . . . . . . . . . . . . . . . . . . . 34
F Experimentalsetup 34
F.1 Benchmarks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 36
F.2 PerformanceBenchmarkingDetails . . . . . . . . . . . . . . . . . . . . . . . . . 42
F.3 VRAMRequirements . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 42
F.4 Computeresources . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 42
G Furtherexperimentalresults 43
G.1 LargeActorModelScalingProof-of-Concept . . . . . . . . . . . . . . . . . . . . 43
G.2 MuJoCoPlaygroundPer-TaskResults . . . . . . . . . . . . . . . . . . . . . . . . 44
G.3 ManiSkill3Per-TaskResults . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 45
G.4 HumanoidBenchPer-TaskResults . . . . . . . . . . . . . . . . . . . . . . . . . . 46
G.5 Off-PolicyDMCPer-TaskResults . . . . . . . . . . . . . . . . . . . . . . . . . . 48
20

A Technicaldetails
A.1 Additionalnotation
We denote by C(R d [0,1];R d) the set of admissible controls and by the set of
U ⊂ × S × P
all probability measures on C([0,1],R d). We define the state-conditioned path space measure
Π( s) asthelawofanR d-valuedstochasticprocessX =(X
τ
)
τ [0,1]
andwedenotebyΠ
τ
( s)
the ·| mar ∈ gi P naldistributionattimeτ. Forvectorsv 1 ,v 2 R d,wedeno ∈ teby v theEuclideanno · r | m
∈ ∥ ∥
andbyv 1 v 2 theEuclideaninnerproduct. Forasufficientlysmoothfunctionf: R d [0,1] R,we
· × →
denoteby x f itsgradientw.r.t.thespatialvariablesx R d. Wedenoteby (µ,Σ)amultivariate
∇ ∈ N
normaldistributionwithmeanµ R dandcovariancematrixΣ R d × d. ForrandomvariablesX 1 ,
X , we denote by E[X ] and Va ∈ r[X ] the expectation and vari ∈ ance of X and by E[X X ] the
2 1 1 1 1 2
|
conditionalexpectationofX givenX .
1 2
A.2 Technicalassumptions
Throughoutourwork,weadaptstandardassumptionsfromstochasticoptimalcontroltoensureall
objectsconsideredarewell-defined[8,27,75]. Namely,weassumethat:
1. Theset ofadmissiblecontrolsisgivenby
U
= u C1(R d [0,1];R d) C >0, (x,s,τ), u(x,s,τ) C(1+ x ) .
U { ∈ ×S× |∃ ∀ ∥ ∥≤ ∥ ∥ }
(20)
2. Thedriftbanddiffusioncoefficientσ arecontinuous. Inourprimarysetting,weassume
a zero base drift (b = 0) and a time-dependent, state-independent diffusion coefficient
σ(τ)>0forallτ [0,1],whichtriviallysatisfiesthestandardlineargrowthandellipticity
∈
conditions.
A.3 Usefulidentities
DefinitionA.1(ControlledSDEs). Letu beacontrolfunction. ConditionedonanMDPstate
∈U
s ,weconsiderthecontrolledanduncontrolled(reference)stochasticprocessesdefinedviathe
∈S
SDEs:
dX =σ(τ)u(Xu,s,τ)dτ +σ(τ)dB , X =0, (21)
τ τ τ 0
dX =σ(τ)dB , X =0, (22)
τ τ 0
whereX Πu( s)andX Π0( s),withΠuandΠ0denotingtherespectivepathspacemeasures,
∼ ·| ∼ ·|
andB isastandardBrownianmotion.
τ
TheoremA.2(Girsanov’stheoremforpathmeasures). Letu andassumeσ(τ)isinvertible. The
Radon-NikodymderivativeofthecontrolledmeasureΠu( s) ∈ w U ithrespecttothereferencemeasure
Π0( s),evaluatedalongapathX,isgivenby: ·|
·|
dΠu (cid:90) 1 1 (cid:90) 1
log (Xu s)= u(X ,s,τ) dB + u(X ,s,τ) 2dτ. (23)
dΠ0 | τ · τ 2 ∥ τ ∥
0 0
Proof. See[76,77].
Takingtheexpectationof(23)overΠudirectlyyieldstheKullback-Leiblerdivergencebetweenthe
pathmeasures,whichformsthebasisfortheentropylowerboundandadjointmatchingobjectives:
(cid:20)(cid:90) 1 1 (cid:21)
D KL (Πu( s) Π0( s))=E X Πu u(X τ ,s,τ) 2dτ . (24)
·| | ·| ∼ 0 2∥ ∥
B Proofs
ProofforProposition4.1 Theproofreliesontherelationshipbetweenpath-spacemeasuresand
theirterminalmarginals. First,byGirsanov’stheorem(seeTheoremA.2),theKullback-Leibler(KL)
21

divergencebetweenthepath-spacemeasureofthecontrolledprocessΠu( s)andtheuncontrolled
· |
referenceprocessΠ0( s)overtheinterval[0,1]isgivenbytheexpectedkin e ticenergyofthecontrol
·|
drift:
|     |     |        |     |       |     |      | (cid:20)(cid:90) 1 |           |     | (cid:21) |      |
| --- | --- | ------ | --- | ----- | --- | ---- | ------------------ | --------- | --- | -------- | ---- |
|     |     |        |     | s))=E |     |      | 1                  |           |     |          |      |
|     |     | D (Πu( | s)  | Π0(   |     |      |                    | u(X ,s,τ) | 2dτ | .        | (25) |
|     |     | KL     | ·|  | | ·|  |     | X Πu | 2∥                 | τ         | ∥   |          |      |
|     |     |        |     |       |     | ∼    | 0                  |           |     |          |      |
By the data processing inequality (or the chain rule for KL divergence) [22], the KL divergence
between the full path measures strictly upper bounds the KL divergence between their terminal
| marginaldistributionsatτ |     |     | =1:  |      |      |      |      |     |      |     |      |
| ------------------------ | --- | --- | ---- | ---- | ---- | ---- | ---- | --- | ---- | --- | ---- |
|                          |     |     | (Πu( | Π0(  |      |      | (Πu( | Π0( |      |     |      |
|                          |     | D   | KL   | s)   | s))  | D KL |      | s)  | s)). |     | (26) |
|                          |     |     | 1    | ·| | | 1 ·| | ≤    | ·|   | |   | ·|   |     |      |
Expandingtheleft-handsideof(26),wehave:
|     |     |       |       |         |     | (cid:2)   |     |         |          | (cid:3)      |      |
| --- | --- | ----- | ----- | ------- | --- | --------- | --- | ------- | -------- | ------------ | ---- |
|     | D   | (Πu ( | s) Π0 | ( s))=E |     | logΠu     | (X  | s)      | logΠ0 (X | s)           |      |
|     |     | KL 1  |       | 1       | X1∼ | Πu        | 1   | 1       | 1        | 1            |      |
|     |     | ·|    | |     | ·|      |     | 1         |     | | −     |          | |            |      |
|     |     |       |       | =       |     | (Πu ( s)) | E   | (cid:2) | logΠ0 (X | s) (cid:3) , | (27) |
|     |     |       |       |         |     | 1         | X1∼ | Πu      | 1        | 1            |      |
|     |     |       |       |         | −H  | ·|        | −   | 1       |          | |            |      |
where (Πu( s))isthedifferentialentropyoftheterminallatentstate. Substitutingthisexpansion
1
| H   | ·|  |     |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
into(26)andrearrangingthetermsyieldsalowerboundonthelatententropy:
|     |     |     |     |     | (cid:20)(cid:90) 1 |     |     |     |     | (cid:21) |     |
| --- | --- | --- | --- | --- | ------------------ | --- | --- | --- | --- | -------- | --- |
1
|     |     | (Πu ( s)) |     | E    |     | u(X  | ,s,τ) | 2dτ +logΠ0 | (X  | s) . | (28) |
| --- | --- | --------- | --- | ---- | --- | ---- | ----- | ---------- | --- | ---- | ---- |
|     | H   | 1 ·|      | ≥−  | X Πu |     | 2∥ τ | ∥     |            | 1   | 1 |  |      |
|     |     |           |     | ∼    | 0   |      |       |            |     |      |      |
Next,werelatethislatententropytotheentropyoftheexecutedpolicy. Theactionaisobtainedvia
thebijectivesquashingtransformationa=f(X ).Bythechangeofvariablesformulafordifferential
1
entropy,theentropyofthesquashedpolicyπu(as)isgivenby:
|
|     |     |      |      |     |         |     |             | (cid:12)     | (cid:12)     |     |      |
| --- | --- | ---- | ---- | --- | ------- | --- | ----------- | ------------ | ------------ | --- | ---- |
|     |     | (πu( | s))= | (Πu | ( s))+E |     | (cid:2) log | (cid:12)detJ | (X ) (cid:3) | .   | (29) |
|     |     |      |      |     | 1       | X1∼ | Πu          |              | f 1 (cid:12) |     |      |
|     |     | H    | ·|   | H   | ·|      |     | 1           |              |              |     |      |
Addingtheexpectedlog-determinantoftheJacobiantobothsidesoftheinequality(28)yields:
|      |     |     | (cid:20)(cid:90) |     |     |            |     | (cid:21) |     |                  |                  |
| ---- | --- | --- | ---------------- | --- | --- | ---------- | --- | -------- | --- | ---------------- | ---------------- |
|      |     |     | 1 1              |     |     |            |     |          |     |                  |                  |
| (πu( |     | E   |                  |     |     | 2dτ +logΠ0 |     | +E       |     | (cid:2) (cid:12) | (cid:12) (cid:3) |
s)) X Πu u(X τ ,s,τ) (X 1 s) X1∼ Πu log (cid:12)detJ f (X 1 ) (cid:12)
| H ·| | ≥−  | ∼   | 2∥  |     | ∥   |     | 1   | |   |     | 1   |     |
| ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
0
|     |     |      | (cid:34)     |             |     |              |             |       | (cid:35)     |      |      |
| --- | --- | ---- | ------------ | ----------- | --- | ------------ | ----------- | ----- | ------------ | ---- | ---- |
|     |     |      | (cid:90) 1 1 |             |     |              | Π0(X        | s)    |              |      |      |
|     |     | E    |              |             |     | 2dτ          | 1           | 1     |              | s    |      |
|     | =   | X Πu |              | u(X τ ,s,τ) |     | +log(cid:12) |             | |     | (cid:12) :=  | (u). | (30) |
|     | −   | ∼    | 2∥           |             | ∥   |              | (cid:12)det | J ( X | ) (cid:12) L | ENT  |      |
|     |     |      | 0            |             |     |              |             | f 1   |              |      |      |
Thiscompletestheproof.
RemarkB.1(Tightnessofthebound). Thelowerboundistight(i.e.,holdswithstrictequality)if
|     |     | (Πu Π0)=D |     | (Πu | Π0). |     |     |     |     |     |     |
| --- | --- | --------- | --- | --- | ---- | --- | --- | --- | --- | --- | --- |
andonlyifD KL K L FromthechainruleofKLdivergence,thisequality
|     |     | 1 | 1 |     |     | |   |     |     |     |     |     |     |
| --- | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
occursexactly whe n the conditi on alpat hdistributionsmatch: Πu(X X ,s) = Π0(X X ,s). In
|     |     |     |     |     |     |     |     | 1   | | 1 | 1 | | 1   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
thisregime,thecontrolledprocessΠufactorsintotheterminalmar|ginalandtheunc|ontrolledbridge
process,meaningtheoptimalcontrolsolutionformsareciprocalclasswiththereferenceprocess.
Remark B.2 (Relation of Kinetic Energy and Entropy). Depending on the squashing func-
tion f, a policy with higher kinetic energy can sample X with such distribution that the term
1
logΠ0 (X1| s)/ detJf(X1) decreasesonaverageandtheentropyincreases. However, forthescaled
| 1   | |   | |   |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
errorfunctionsquashing,asdefinedin(14),thekineticenergydirectlyupperboundstheentropyloss
comparedtotheuniformdistributionentropyatzero-controlinitialization(seeRemarkE.4).
ProofofProposition4.2. LetΦ(u )betheuniqueminimizeroftheunconstrainedloss s (u)
|     |     |     |     | old |     |     |     |     |     | LAMDP |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ----- | --- |
evaluatedatu . DuetothequadraticnatureoftheAMDPandtrust-regionlosses,theminimizerof
old
s
(u,λ)isaconvexcombination:
LLAG
|     |     |     |     |       | 1   |        | λ   |         |     |     |      |
| --- | --- | --- | --- | ----- | --- | ------ | --- | ------- | --- | --- | ---- |
|     |     |     |     | u ∗ = | Φ(u | old )+ |     | u old . |     |     | (31) |
|     |     |     |     | 1+λ   |     |        | 1+λ |         |     |     |      |
1
Settingc= (0,1),weobtaintheupdateruleu i+1 =cΦ(u i )+(1 c)u i . Thiscorresponds
|     | 1+λ | ∈   |     |     |     |     |     |     | −   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
toadampedfixed-pointiteration. SinceΦisanoperatorwhoseuniquefixed-pointisu ,and
∗AMDP
theiterationisaconvexcombinationofthecurrentiterateandthetargetmapping,itfollowsthat
|          | ifandonlyifu |     |        | ),whichoccursexactlyattheoptimalcontrol. |     |     |     |     |     |     |     |
| -------- | ------------ | --- | ------ | ---------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
| u i+1 =u | i            |     | i =Φ(u | i                                        |     |     |     |     |     |     |     |
22

C Broaderimpactandlimitations
Broaderimpact. Ourworkadvancesthefundamentalcapabilitiesofreinforcementlearningby
makinghighlyexpressivediffusionpoliciescomputationallyaccessibleandstabletotrain. Ona
positivenote,theseimprovementscansignificantlybenefitthedevelopmentofadvancedroboticsys-
tems,enablingthemtosolvecomplex,high-dimensional,andcontact-richtasks—suchasthosefound
inmanufacturing,healthcareassistance,andhouseholdautomation—morereliably. Furthermore,
transitioningfromsimulation-heavytrainingpipelinestooursimulation-freereciprocaladjointmatch-
ingreducestheenergeticandcomputationalfootprintassociatedwithtrainingdeepreinforcement
learningmodels.
However, as with any general-purpose advancement in autonomous control, there are potential
negativesocietalimpacts. Highlycapableautonomoussystemscouldacceleratethedisplacement
of human labor in certain industrial or logistical sectors. Furthermore, the ability to efficiently
traincomplex,multi-modalcontrolpoliciesisadual-usetechnology,potentiallybeingintegrated
intoautonomousweapons,drones,orsurveillancesystemswithoutadequatehumanoversight. We
encouragethemachinelearningandroboticscommunitiestocontinuedevelopingrigoroussafety,
alignment, and ethical deployment frameworks to ensure these powerful control algorithms are
utilizedresponsibly.
Limitations Aprimarylimitationofourcurrentframeworkliesinitsinitializationstrategy. To
ensurethememorylesspropertyrequiredfortractableadjointmatching,AMDPrestrictsthereference
processtoadeterministicinitialcondition,X =0. Incontrast,existingdiffusionpoliciespre-trained
0
onofflinebehavioraldatatypicallyemployastochasticGaussianprior,µ = (0,I)[21,88]. This
0
N
architecturaldiscrepancycomplicatestheintegrationofourmethodintooffline-to-onlineRLpipelines,
whereonemightwishtopre-trainadiffusionpolicyonstaticdatasetsbeforefine-tuningitviaAMDP
inanonlineenvironment. Apromisingdirectiontobridgethisgapistheadoptionofmemoryless
noiseschedules[29],whichwouldseamlesslyextendourapproach’scompatibilitytostandardflow-
matchingordenoisingdiffusionmodels. Weleavetheexplorationofthisoffline-to-onlineintegration
forfuturework.
D Relatedworks
Diffusionmodels[49,54,98,99]havebeengenerallyusedinthecontextofReinforcementLearning
astrajectoryplanners[3,52],distributionalcriticmodels[2,31],syntheticdatagenerationinthe
maximum entropy RL setting for Gaussian policies [50] or as expressive policy representations
[7,14,17,24–26,32–34,34,38,40–42,51,53,59,65,67–73,85–87,111,112,118–121]. Here,
weprovideanoverviewofexistingdiffusion-basedmethodscategorizedintoofflineandonlineRL
methods.
D.1 DiffusionPoliciesinOnlineReinforcementLearning.
Recently, severalapproacheshavebeenproposedfortrainingdiffusionmodelswithintheonline
reinforcementlearningparadigm. Inthefollowing,wecategorizetheseexistingmethodsintodistinct
groupsbasedontheirunderlyingoptimizationalgorithms.
ReverseKullback-Leiblerdivergence. MinimizingthereverseKLdivergencebetweenthediffusion
policyandthetargetdistributionnaturallyleadstothemaximumentropy(orentropy-regularized)RL
formulation[44,45]. Earlyapproachesoptimizethisobjectivebydirectlydifferentiatingtheexpected
state-actionvalue,whichinherentlyrequirescomputationallyexpensivebackpropagationthrough
theentirediffusionprocess[14,26,68,69,110–112,120]. Alternatively,toavoidbackpropagating
throughtime,policygradient(REINFORCE)methodsemployadifferentgradientestimatorforthe
reverseKLthatreliesonadvantageestimationratherthanpath-wisederivatives[7,41,64,73,87].
Particularlyintheon-policydomain[25,119],thesegradientestimatorsnecessitatetrustregions
tostabilizeupdatesandpreventprematureconvergence[78,84,92],oftenrelyingonaPPO-style
clippedloss[93]. WhileAMDPissimilarlygroundedinthemaximumentropyRLformulation,it
substantiallydiffersfrombothparadigms. Unliketheformer, AMDP’spolicyimprovementstep
completelybypassesbackpropagationthroughthediffusionchain,makingithighlymemory-efficient
and scalable. Unlike the latter, AMDP operates directly on a learned state-action value function
23

[108]ratherthanadvantageestimators,andstabilizespolicyupdatesviaaconstrainedtrust-region
optimizationschemethatisrigorouslytailoredtotheunderlyingadjointmatchingobjective.
Importanceweighting. Analternativetoavoidbackpropagatingthroughthediffusionprocessisthe
supervisedmatchingobjectivethat,givenanactiontarget,updatestheparametersbasedontheerror
betweenthepredictedactionandthetargetaction. Becausegroundtruthtargetactionsareunavailable
inonlineRL,existingmethodsleveragepreviouslygeneratedactionsamplesastargetsandweightthe
matchinglosswiththestate-actionvalue[24]ortheexponentialofthevalue[17,32,40,70].Because
theseobjectivesarebasedonimportanceweights,theyusuallysufferfromhighvarianceforcomplex
orhigh-dimensionalproblems[97]. AMDP’spolicyimprovementobjectiveconceptuallydiffersfrom
thesepriorobjectivesinthatwematchthescoreofthestate-actionvaluefunction,circumventingan
importance-weightedloss.
Q-scoremethods. MethodsutilizingtheQ-score, Q(s,a),typicallyfallintotwosub-categories.
a
∇
ThefirstleveragesLangevindynamicstosamplefromtheBoltzmanndistribution[55]oraugment
existingobjectives[111]. LangevindynamicswasalsousedtogenerateposteriorsamplesfromtheQ-
functionforadistributionalRLapproachfortrainingaGaussianpolicy[50]. However,aspreviously
noted,theseapproachesonlyconvergeasymptotically,offeringlimitedtheoreticalguaranteesunder
practical,finite-timetruncation. Thesecondcategoryemploys‘matching’-basedregressionobjectives
totheQ-score,whichareoftenmotivatedtosamplehighQ-functionvalues[85],butdonotguarantee
samplingfromthecorrectactiondistribution. Moreover,[4,51]usebiasedregressiontargetstoguide
generationtowardhigh-valueregions. Thesemethodsoftendisregarddiffusiontime-dependenciesor
sufferfrombiasedscoreestimation,lackingstrictguaranteesofsamplingfromthetruetargetaction
distribution. Closesttoourwork,[59]alsoappliesanAdjointMatchingobjectiveforoffline-to-online
RL.However,theirformulationrequirescostlynumericalcalculationoftheadjointstateateachstep,
preventingsimulation-freeoptimization. Incontrast,AMDPleveragesthereciprocaladjointloss[48],
enablingatheoreticallygrounded,highlyefficient,andcompletelysimulation-freepolicylearning
process.
D.2 DiffusionPoliciesinOfflineReinforcementLearning.
In the Offline and Offline to Online Reinforcement Learning setting, a ground truth and reward-
labeleddataisgenerallyavailabletopretrainthediffusionmodelusingsupervisedlearningtechniques.
Here,manyapproaches[3,15,16,18,30,38,42,47,52,59–61,67,72,81,87,114,116,119,120]
trainanimitationlearningpolicywithbehavioralcloningtoregularizeandstabilizetheofflineRL
optimization. Another line of work extends the dataset with new transitions [60, 81, 116] or use
rejectionsampling[15,30,33,40,42,47,53,60,70,72,81,116].
In the offline and offline-to-online setting, where a dataset of demonstrations is available, many
approaches [3, 15, 16, 18, 30, 38, 42, 47, 52, 59–61, 67, 72, 81, 87, 114, 116, 119, 120] utilize
generativemodelingtotrainanimitationlearningpolicywithbehavioralcloning. Furthermethods
combinethebehaviourpolicywithatrainedGaussian[30,50,59]oraone-steppolicy[18,20,53,
59,60,81]thatoptimizesthestate-actionvaluefunction. Asubsetofmethods[87,120]usebehavior
cloningforinitializationandthenadjustthatexpressivepolicy,whileothermethods[86,119]finetune
pretrainedmodelspurelyonline,whichentirelyskipstheofflineRLphaseandthereforeskipsthe
criticlearning.
ExplorationControlinDiffusion-Basedpolicyrepresentations. Variousmethodsexistforcontrol-
lingthepolicy’sstochasticity,includingprincipledMaximumEntropyRL[14,20,32,33,69,70]
andEntropyRegularizedRL[30,40,51,110]. Otherworksrelyadditivenoise[70,110,119,120]
andotherregularization[24]toincentivizeexploration. Formaximizingthereturn,however,the
stochasticityisideallyreducedwhichleadtoarejectionandBest-of-Nsamplingfromabatchof
proposalactionsonlyduringeval[15,33,34,38,47,53,72],orevenduringtrainingforexploration
orexploitation[24,30,42,60,70].
E Furtheralgorithmicdetails
E.1 Abriefintroductiontostochasticoptimalcontrol
Inthissection,weprovideabriefoverviewofthestochasticoptimalcontrol(SOC)frameworkasit
appliestoourformulationwhichisbasedon[6,27,76]. SOCconsiderstheproblemofcontrollinga
24

stochasticprocess(X ) governedbytheSDEdX = σ(τ)u(X ,s,τ)dτ +σ(τ)dB . The
τ τ [0,1] τ τ τ
goalistofindanadmissib∈lecontrolu thatminimizestheexpectedcumulativecost:
∈U
(cid:20)(cid:90) 1 1 (cid:21)
(u)=E X Πu u(X τ ,s,τ) 2dτ +g(X 1 ,s) . (32)
J ∼ 0 2∥ ∥
Here,theintegralof 1 u 2representsthekineticenergyorcontroleffortrequiredtosteerthesystem,
2∥ ∥
andg(x,s)actsasastate-conditionedterminalcostevaluatedatτ =1.
EqualitywithreverseKLminimization. TheSOCobjectivecanbeelegantlyre-framedasan
approximateinferenceproblem[27,29]. FromGirsanov’stheorem(TheoremA.2),theexpected
controleffortcorrespondsexactlytotheKullback-Leibler(KL)divergencebetweenthecontrolled
pathmeasureΠuandthereferencemeasureΠ0. Consequently,thetotalcostcanbewrittenas:
(u)=D
KL
(Πu( s) Π0( s))+E
X
Πu[g(X
1
,s)]. (33)
J ·| | ·| ∼
IfweconstructatargetpathmeasureΠ ( s)suchthatitsRadon-Nikodymderivativewithrespect
∗
tothereferenceprocesssatisfies
dΠ∗
(X s
·
)
|
exp( g(X ,s)),minimizingtheexpectedcost (u)
dΠ0 | ∝ − 1 J
becomesmathematicallyequivalenttominimizingthereverseKLdivergencebetweenthecontrolled
measureandthetargetmeasure:
min (u) minD (Πu( s) Π ( s)). (34)
KL ∗
u J ⇐⇒ u ·| | ·|
Thisdirectlyfollowsfromthefactthat
(cid:20) dΠu(X s) (cid:21)
D KL (Πu( s) Π ∗ ( s))=E X Πu log | (35)
·| | ·| ∼ dΠ ∗ (X | s)
(cid:20) dΠu(X s) dΠ0(X s) (cid:21)
=E X ∼ Πu log dΠ0(X | | s) +log dΠ ∗ (X | | s) , (36)
whenevaluatingthefirsttermontherightusingGirsanov’stheorem(TheoremA.2)andusingthat
dΠ∗
(X s) exp( g(X ,s))byconstruction.
dΠ0 | ∝ − 1
Optimalchangeofmeasureandreciprocalclasses. BecausethetargetmeasureΠ isdefined
∗
byre-weightingtheuncontrolledprocessΠ0 purelybasedontheterminalboundaryconditionat
τ =1[23,117],theinternaltransitiondynamicsremainunchanged. Therefore,theoptimalchange
ofmeasurepreservesthebridgedistributions. ThismeanstheoptimalpathspacemeasureΠu∗ ( s)
formsareciprocalclass[58]oftheuncontrolledprocessΠ0( s). Formally,itfactorsexactlyinto · t | he
·|
optimalterminalmarginalandtheuncontrolledbackwardtransitions:
Πu∗ (X s)=Πu∗ (X s)Π0(X X ,s). (37)
| 1 1 | | 1 | 1
Thispropertyisfoundationaltoourapproach,asittheoreticallyjustifiesthesimulation-freereciprocal
adjointmatchingloss[48]utilizedinAMDP,allowingustogenerateintermediatestatesdirectly
fromΠ0 ratherthansimulatingthefullSDE.
τ 1
|
E.2 Schrödingerbridgesandtheirconnectiontostochasticoptimalcontrol
TheSchrödingerBridge(SB)problem[58,63,91,96]seekstofindthemostprobablepathdistribution
thattransportsagivensourcedistributionµ toatargetdistributionoverthetimeintervalτ [0,1].
0
∈
Formally,thisiscastasadistributionallyconstrainedoptimizationproblemasdescribedin(7)and
restatedhereforcompleteness:
(cid:20)(cid:90) 1 1 (cid:21)
min E X Πu u(X τ ,s,τ) 2dτ s.t. X 0 µ 0 , X 1 π ∗ ( s). (38)
u ∼ 0 2∥ ∥ ∼ ∼ ·|
The Schrödinger system. The optimal control u that solves the SB problem is uniquely
∗
characterized by the Schrödinger system [58] The optimal drift takes the form u (x,s,τ) =
∗
σ(τ) logφ (x,s) [63], where the forward and backward SB potentials φ and φˆ satisfy the
x τ τ τ
∇
integralequations:
(cid:90) (cid:90)
φ (x,s)= Π0 (y x,s)φ (y,s)dy, φˆ (x,s)= Π0 (x y,s)φˆ (y,s)dy, (39)
τ 1 | τ | 1 τ τ | 0 | 0
which are coupled by the boundary conditions φ (x,s)φˆ (x,s) = µ(x) and φ (x,s)φˆ (x,s) =
0 0 1 1
Π (xs). Becauseofthesetightlycoupledboundaries,solvingtheSchrödingersystemdirectlyis
∗
|
generallychallenging.
25

SOCformulationandmemorylessness. AkeytheoreticalobservationisthattheSBproblemcan
beequivalentlyformulatedasanunconstrainedStochasticOptimalControl(SOC)problem[19,63].
Specifically,thekinetic-optimaldriftu alsominimizestheSOCobjectivewithaspecificallychosen
∗
terminalcost:
(cid:20)(cid:90) 1 1 φˆ (X ,s) (cid:21)
minE X Πu u(X τ ,s,τ) 2dτ +log 1 1 . (40)
u ∼ 0 2∥ ∥ Π ∗1 (X 1 | s)
Todecouplethisobjectivefromtheintractablebackwardpotentialφˆ ,wecanenforceamemoryless
1
conditiononthereferenceprocess. Thememorylessconditionfundamentallyassumesstatistical
independencebetweenX andX inthereferenceprocess,i.e.,Π0 (X ,X ) = Π0(X )Π0(X )
0 1 0,1 0 1 0 0 1 1
whereΠ0 isthejointdistributionbetweenX andX . Inoursetting,thisisachievedbychoosing
0,1 0 T
a deterministic initial state X = 0 (i.e., µ (x) = δ (x)). Under this condition, the initial value
0 0 0
functionbias[29]iseliminatedandthebackwardpotentialsimplifiesexactlytotheterminalmarginal
oftheuncontrolledprocess[63],i.e.,φˆ (X ,s)=Π0(X ,s).
1 1 1 1
Substitutingthissimplification,theterminalcostelegantlybecomeslog Π0 1 (X1,s). Whendefiningour
Π∗
1
(X1| s)
targetdistributionΠ (X s)basedonthesquashedBoltzmanndistributionoftheQ-function,the
∗1 1
|
SOCobjectiveperfectlyreducestotheoneemployedin(8):
(cid:20)(cid:90) 1 1 (cid:21)
m u inE X ∼ Πu 0 2∥ u(X τ ,s,τ) ∥ 2dτ − logΠ ∗1 (X 1 | s)+logΠ0 1 (X 1 ,s) . (41)
Thus,thememorylessreductioncleanlysidestepstheneedtosolvethecoupledSchrödingersystem.
E.3 Referenceprocessandconditionalmarginals.
Inoursetting,thereference(uncontrolled)processisdefinedbysettingthedrifttozero,i.e.,u=0,
andtheinitialconditiontoadeterministicX =0. TheresultingSDEisascaledBrownianmotion
0
dX =σ(τ)dB . BecausetheincrementsofBrownianmotionareindependentandGaussian,the
τ τ
marginaldistributionatanytimeτ (0,1]isgivenby:
∈
(cid:90) τ
Π0(x)= (x 0,σ¯2), where σ¯2 = σ2(t)dt. (42)
τ N | τ τ
0
Specifically,theterminalmarginaldistributionisΠ0(x)= (x 0,σ¯2). Toperformsimulation-free
trainingviathereciprocaladjointmatchingloss,we 1 require N theco | nditio 1 naldistributionΠ0 (X X ).
τ 1 τ | 1
Thiscanbederivedusingthepropertythatthejointdistributionof(X ,X )isGaussian|:
τ 1
(cid:18) (cid:19) (cid:18)(cid:18) (cid:19) (cid:18) (cid:19)(cid:19)
X 0 σ¯2 σ¯2
τ , τ τ , (43)
X 1 ∼N 0 σ¯ τ 2 σ¯ 1 2
wherethecovarianceCov(X ,X )=E[X (X + (cid:82)1 σ(t)dB )]=σ¯2 duetotheindependenceof
τ 1 τ τ τ t τ
increments. ApplyingthestandardformulaforGaussianconditioning,weobtain:
(cid:18) σ¯2 (σ¯2)2(cid:19)
Π0 (X X )= X τX ,σ¯2 τ . (44)
τ | 1 τ | 1 N τ | σ¯ 1 2 1 τ − σ¯ 1 2
This allows us to sample intermediate states X directly from the terminal action X without
τ 1
simulatingtheSDE,whichisthefoundationfortheefficiencyoftheAMDPobjective.
E.4 ExtensiontoOrnstein-Uhlenbeckprocesses
Denoisingdiffusionsampler. ConsiderthecontrolledOrnstein-Uhlenbeckprocess
1
dX = σ(τ)2X dt+ησ(τ)u(X ,s,τ)dτ +ησ(τ)dB , X (0,ηI), (45)
τ τ τ τ 0
−2 ∼N
withpathspacemeasureΠu. TheuncontrolledprocesswithΠ0isgivenby
1
dX = σ(τ)2X dt+ησ(τ)dB , X (0,ηI), (46)
τ τ τ 0
−2 ∼N
26

whichsatisfiesΠ0 = (0,ηI)forallt [0,1]andthereforeΠ0(X s)= (0,ηI). Theadjoint
|     |     | t   | N   |     | ∈   |     |     | 1   | 1 | N |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ----- | --- | --- |
statesatisfies
|           |     |     |                  |         |     | (cid:32) |             |           |            | (cid:33) |      |
| --------- | --- | --- | ---------------- | ------- | --- | -------- | ----------- | --------- | ---------- | -------- | ---- |
|           |     |     | (cid:18)(cid:90) | 1       |     | (cid:19) | Π0(X        |           |            |          |      |
|           |     |     |                  | 1       |     |          |             | 1 s)      |            |          |      |
| a(X,s,τ)= |     | exp |                  | σ(v)2dv |     |          | log(cid:12) | 1 |       | + 1Qπ(f(X  | ),s)     | (47) |
|           |     | −   |                  | −2      |     | ∇ x      |             |           | (cid:12) α | 1        |      |
|           |     |     | τ                |         |     |          | (cid:12)det | J f ( X 1 | ) (cid:12) |          |      |
resultingin
|     |     |     |     | (cid:90) 1 | (cid:20) |     |     |     | (cid:21) |     |     |
| --- | --- | --- | --- | ---------- | -------- | --- | --- | --- | -------- | --- | --- |
1
|     |     | s,f   | (u)= |     | E   | u(X ,s,τ)+ησ(τ)a(X,s,τ) |     |     | 2   | dτ, | (48) |
| --- | --- | ----- | ---- | --- | --- | ----------------------- | --- | --- | --- | --- | ---- |
|     |     | LAMDP |      |     | 2∥  | τ                       |     |     |     |     |      |
|     |     |       |      | 0   |     |                         |     |     | ∥   |     |      |
ExtensiontoGaussianpriorsviamemorylessnoiseschedules. Thereciprocaladjointmatching
lossemployedinAMDPrequiresthatthereferencepathmeasureΠ0ismemoryless,i.e.theendpoints
satisfy
|     |     |     |     | Π0  |         | )=Π0(X | )Π0(X |        |     |     | (49) |
| --- | --- | --- | --- | --- | ------- | ------ | ----- | ------ | --- | --- | ---- |
|     |     |     |     | 0,1 | (X 0 ,X | 1      | 0 0   | 1 1 ). |     |     |      |
Throughout the main paper we ensured this property by choosing a deterministic (Dirac) prior
µ 0 (x)=δ 0 (x),sothatX 0 =0isindependentofX 1 trivially. Aspointedoutinthelimitations,this
choiceisincompatiblewiththestandardpracticeofpretrainingdiffusionpoliciesfromaGaussian
priorµ = (0,I). WenowexplainindetailhowtheframeworkcanbeextendedtoaGaussian
0 N
priorbyadoptingthememorylessnoisescheduleconstructionofDomingo-Enrichetal.[28],which
| preserves(49)whileallowingX |     |     |     |     | (0,I). |     |     |     |     |     |     |
| --------------------------- | --- | --- | --- | --- | ------ | --- | --- | --- | --- | --- | --- |
0
∼N
ConstructionofthememorylessreferenceSDE. Consideramoregeneralreferenceprocessof
theform
|     |     |     |     | 1β(τ)X |      |         |     |     |        |     | (50) |
| --- | --- | --- | --- | ------ | ---- | ------- | --- | --- | ------ | --- | ---- |
|     |     | dX  | τ = |        | τ dτ | +σ(τ)dB | τ , | X 0 | (0,I), |     |      |
|     |     |     |     | −2     |      |         |     | ∼N  |        |     |      |
whichisatime-inhomogeneousOrnstein–Uhlenbeck(OU)processwithdriftcoefficientβ(τ) 0
≥
anddiffusioncoefficientσ(τ) > 0. Themarginalof(50)attimeτ isGaussian,Π0 = (0,Σ I)
|      |     |       |       |            |       |               |     |        |            | τ       | τ    |
| ---- | --- | ----- | ----- | ---------- | ----- | ------------- | --- | ------ | ---------- | ------- | ---- |
| with |     |       |       |            |       |               |     |        |            | N       |      |
|      |     |       |       | (cid:90) τ |       |               |     |        | (cid:90) τ |         |      |
|      |     |       | B(τ)+ |            | (B(τ) | B(s))σ2(s)ds, |     |        |            |         |      |
|      | Σ   | τ = e | −     | e          | −     | −             |     | B(τ):= |            | β(s)ds. | (51) |
|      |     |       |       | 0          |       |               |     |        | 0          |         |      |
Thecrucialcovariancebetweentheendpointsis
1
B(1)I,
|     |     |     |     | Cov(X | 0   | ,X 1 ) | = e−2 |     |     |     | (52) |
| --- | --- | --- | --- | ----- | --- | ------ | ----- | --- | --- | --- | ---- |
(cid:82)1
so the reference is memoryless if and only if Cov(X ,X ) = 0, i.e. B(1) = β(τ)dτ = .
|     |     |     |     |     |     |     | 0   | 1   |     | 0   | ∞   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Following [28], this is most conveniently obtained by choosing a schedule with an integrable
| singularityatτ |     | =1,e.g. |     |     |     |     |     |     |     |     |     |
| -------------- | --- | ------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
c
|     |     |     |     | β(τ) | =   |     | , c>0, |     |     |     | (53) |
| --- | --- | --- | --- | ---- | --- | --- | ------ | --- | --- | --- | ---- |
1 τ
−
oranyscheduleforwhichB(1)= . Underanysuchmemorylessnoiseschedule,thejoint(X ,X )
|     |     |     |     | ∞   |     |     |     |     |     |     | 0 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
factorises,
|     |     |     | Π0  | (X ,X | )=  | (X  | 0,I) | (X 0,Σ | I), |     | (54) |
| --- | --- | --- | --- | ----- | --- | --- | ---- | ------ | --- | --- | ---- |
|     |     |     | 0,1 | 0     | 1   | 0   |      | 1      | 1   |     |      |
|     |     |     |     |       |     | N   | | N  | |      |     |     |      |
eventhoughX (0,I)isgenuinelyrandom. Memorylessnessisthereforedecoupledfromthe
0
| choiceofpriorandabsorbedentirelyintothenoiseschedule. |     | ∼N  |     |     |     |     |     |     |     |     |     |
| ----------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ReciprocaladjointmatchingwithaGaussianprior. ReplacingthereferenceSDEusedinthe
mainpaperby(50)withamemorylessschedule,thecontrolledprocessbecomes
|     | (cid:104) |        |           |     |     | (cid:105) |             |     |     |        |      |
| --- | --------- | ------ | --------- | --- | --- | --------- | ----------- | --- | --- | ------ | ---- |
| dX  | =         | 1β(τ)X | +ησ(τ)u(X |     |     | ,s,τ)     | dτ +ησ(τ)dB |     | , X | (0,I), | (55) |
|     | τ         | 2      | τ         |     |     | τ         |             |     | τ 0 |        |      |
|     |           | −      |           |     |     |           |             |     |     | ∼N     |      |
andallderivationsinthemainpaperaswellastheappendixcarryoververbatimwiththefollowing
twomodifications.
(i)Reciprocalclassandbridgesampling. Theoptimaltargetmeasurestillfactorisesas
|     |     |     |     | Πu∗ | s)=Πu∗ |     | s)Π0(X |          |     |     |      |
| --- | --- | --- | --- | --- | ------ | --- | ------ | -------- | --- | --- | ---- |
|     |     |     |     | (X  |        | (X  | 1      | X 1 ,s), |     |     | (56) |
|     |     |     |     |     | |      | 1   | | 1    | |        |     |     |      |
|
27

becausethememorylessreferencestillbelongstoareciprocalclass. TheconditionalbridgeΠ0 for
τ 1
theOUprocess(50)isagainGaussianandcanbederivedinclosedformbyGaussianconditio|ning
onthejoint(X ,X ). LettingC :=Cov(X ,X ),oneobtains
τ 1 τ τ 1
(cid:18) (cid:12)C C2(cid:19)
Π0 (X X )= X (cid:12) τ X , Σ τ . (57)
τ | 1 τ | 1 N τ(cid:12) Σ 1 1 τ − Σ 1
ForschedulessatisfyingB(1)= ,C remainsfiniteforτ <1,sointermediatestatescanstillbe
τ
∞
sampledsimulation-freegivenaterminalsampleX .
1
(ii)Adjointstateandloss. Thereciprocaladjointstateof(55)satisfiesthebackwardODE
(cid:18) Π0(X s) (cid:19)
da(X,s,τ)= 1β(τ)a(X,s,τ)dτ, a(X,s,1)= log 1 1 | + 1Qπ(f(X ),s) ,
2 ∇ x detJ (X ) α 1
f 1
| |
(58)
1
whichintegratestoa(X,s,τ) = e−2 (B(1) − B(τ))a(X,s,1). Thereciprocaladjointmatchingloss
thusbecomes
L s A , M f DP (u)= (cid:90) 1 E (cid:104) 1 2 (cid:13) (cid:13)u(X τ ,s,τ)+ησ(τ)a(X,s,τ) (cid:13) (cid:13) 2 (cid:105) dτ, (59)
0
whichhasthesameformasEq.(13),withtheonlychangesbeing(a)samplingX (0,I)instead
0
∼N
ofX =0,and(b)usingtheOUbridge(51)forsimulation-freetraining. Inparticular,noneofthe
0
proofsofpolicyiteration,trust-regionupdates,ortheentropylowerboundneedtoberevisited,as
theyonlyrelyonthememorylessproperty(49)ofthereference,whichispreservedbyconstruction.
Practicalconsiderations. Thesingularityofβ(τ)atτ =1isintegrableandthebridgedensities
Π0 used during training are bounded for τ < 1, so training is numerically stable. In practice,
τ 1
one| truncatesthetimeintervalto[0,1 ϵ]forasmallϵ > 0duringinference,whichisthesame
−
prescriptionusedinstandardflowmatchingandscore-baseddiffusionmodels. Thebenefitofthis
extension is that AMDP can now be initialised from any pretrained Gaussian-prior diffusion or
flow-matching policy, fully bridging offline-to-online reinforcement learning while retaining the
simulation-freetrainingofthereciprocaladjointmatchingobjective.
AblationExperiment ToablatetheinfluenceoftheSDEchoice(Fig.4cand4d),weimplementand
evaluatetheOU-processforAMDPasdescribedabovebutdonotswitchtoadifferentlyshapednoise
schedulewithasingularity. Inparticular,weincreasethediffusionstrengthofthesamegeometric
noiseschedule,seeAppendixE.8,suchthattheendpointcovarianceof(52)isapproximatelyzero.
E.5 Policyiterationforadjointmatchingdiffusionpolicy
RecallthesoftBellmanoperatorforafixedpolicyπu
( T πu Q)(s,a):=r(s,a)+γEs′ ∼ p,a′ ∼ πu (cid:2) Q(s ′ ,a ′ )+α L s E ′ NT (u) (cid:3) (60)
andtheentropylowerboundonthemarginalentropy
(cid:34) (cid:35)
(cid:90) 1 1 Π0(X s)
H (πu(a | s)) ≥L s ENT (u):= − E X ∼ Πu 0 2∥ u(X τ ,s,τ) ∥ 2dτ +log(cid:12) (cid:12)det 1 J f ( 1 X | 1 ) (cid:12) (cid:12) . (61)
Iterativelyapplyingthe’soft’BellmanoperatorconvergestothetrueQ-function,
(cid:34) (cid:35)
Qπu (s,a)=r(s,a)+Eπ (cid:88)∞ γt(r(s
t
,a
t
)+α
L
s
E
t
NT
(u) , (62)
t=1
usingtheentropylowerboundunderthecurrentpolicyπu.
ForanysandaandboundedQ-functionsQ andQ theirabsolutedifferenceis
1 2
(
πu
Q 1 )(s,a) (
πu
Q 2 )(s,a) =γ Es′ p,a′ πu[Q 1 (s ′ ,a ′ ) Q 2 (s ′ ,a ′ )] , (63)
| T − T | | ∼ ∼ − |
28

whichcanbeeasilyseenbyinsertingtheOperatorinEq. 60intotheleft-handside. Further,wecan
writeusingthetriangleinequality
γ Es′ p,a′ πu[Q 1 (s ′ ,a ′ ) Q 2 (s ′ ,a ′ )] γEs′ p,a′ πu[Q 1 (s ′ ,a ′ ) Q 2 (s ′ ,a ′ )]. (64)
| ∼ ∼ − |≤ ∼ ∼ | − |
Next,wecanfindthesupremumovertheabsolutedifference
sup sup Q (s,a) Q (s,a) = Q Q , (65)
1 ′ ′ 2 ′ ′ 1 2
(s′,a′)
| − | || − ||∞
whichistheworst-casescenariowiththehighestdifferencebetweenthetwoboundedQ-values. As
thisisthehighest possiblevalue, therandomvariablesontheright-handside ofEq. 64arealso
smallerthanorequaltothe norm. Usingthisrelation,wecanwrite
∥·∥∞
γEs′ p,a′ πu[Q 1 (s ′ ,a ′ ) Q 2 (s ′ ,a ′ )] γ Q 1 Q 2 , (66)
∼ ∼ | − | ≤ || − ||∞
wheretheexpectationreducestotheconstantitself,since Q Q doesnotdependons,a.
1 2 ′ ′
Hence,the normontheBellmanoperatordifference | i | sbo − unded || b∞ytheinfinitynormoftheQ
valuesas
||·||∞
(
πu
Q )(s,a) (
πu
Q )(s,a) γ Q Q , (67)
1 2 1 2
|| T − T ||∞ ≤ || − ||∞
whichconvergestoauniquefixedpointdespiteusingtheentropylowerbound s (u)asintroduced
LENT
inSection4.2. Thisproofforsoftpolicyupdatescanalsobefound,forexample,in[45,69].
E.6 Temperatureauto-tuning
Thetemperatureparameterαinthetargetdistribution(4)iscriticalasitcontrolstheexploration-
exploitation trade-off during training. Utilizing a fixed temperature can be problematic because
thescaleofQ-functionvaluesoftenchangessignificantlyasthepolicyimproves. Toaddressthis,
wefollowtheapproachofpriorwork[46]byformulatingaconstrainedoptimizationproblemto
automatically determine α based on a desired target entropy ¯. Since the marginal entropy is
intractablefordiffusionpolicies,weutilizetheentropylowerb H ound s (u)definedin(16)asa
LENT
drop-insurrogate,
(cid:34) (cid:35)
m
u
axEπu
(cid:88)∞
γt(r(s
t
,a
t
) s.t.
L
s
E
t
NT
(u)
≥H
¯
∀
t. (68)
t=1
Thisleadstothefollowingdualobjectiveforlearningthetemperatureα:
J(α)=Es (cid:2) α (cid:0)
L
s
ENT
(u)
−H
¯(cid:1)(cid:3) . (69)
Inpractice,wetreatαasalearnableLagrangianmultiplierandoptimizeitviagradientdescent. By
minimizingJ(α),thetemperatureisautomaticallyincreasediftheentropysurrogatefallsbelowthe
target ¯ anddecreasedotherwise,ensuringstableexplorationthroughoutthelearningprocess.
H
E.7 Furtherdetailsonactionsquashing
Squashingtheactionsintothevalidactionboundsiscommonlydoneusingthebijectiveelementwise
tanhtransformationintheliterature[45]. Asaresult,thetransformationyieldsamodifieddensity
functionπ (as)thatcanbedescribedintermsofthebasedistributionπ˜ (X s)usingthechangeof
∗ ∗ 1
| |
variablesformula,whichisalreadydetailedinSection4as
π˜
∗
(X
1
s)=π
∗
(as) (cid:12) (cid:12)detJ
f
(X
1
) (cid:12) (cid:12), where J
f
(X
1
)= df(X 1 ) . (70)
| | dX
1
Here,thedeterminantoftheJacobiandetJ (X )describesthescalingofchangesinthevariable
f 1
givenbytheactiontransformingfunctiona = f(X 1 ),withX 1 R d. Intuitively,whentheslope
∈
off islow,thenabroadrangeofinputsissquashedintoanarrowrangeofoutputssuchthatthe
squashedspacedensityπ (as)mustbehigher.
∗
|
Sincethetargetdistributionisonlydefinedexplicitlyinthesquashedspace,theshapeofthesquashing
functiondetermineshowthisdistributionwillbeunsquashedintoπ˜ (X s). Atypicalsquashing
∗ 1
|
functionismonotoneandhasvanishinggradientforinputstowards ,butthedifferencebetween,
±∞
e.g.,tanhanderfliesinhowtheJacobiandeterminantdecays.Therelevanttrade-offforouruse-case
29

isbetweenstretchingtheextremitiesoftheactionspacestronglyorstretching“medium”actionsmore.
TheusualtanhtransformdecaystheJacobianratherslowly,thuscausinglessextremestretchingof
thelimits,butalreadydistortsforfairlymoderateactions. Asaresult,thetanh-unsquashedtarget
densityhascomparativelybroadsupportwithheaviertails. Whilethedifferenceinfunctionand
derivativeshape,showninFig. 6,mayseemarbitraryorsubjective,wehighlightthreereasonsto
favorerrorfunctionsquashing,twoofwhichalsoapplytonon-expressiveGaussianpolicies:
1. Theerrorfunctionperfectlysquashesazero-meanGaussianwithσ2 = 1 intotheuniform
2
distributionover[ 1,1],asshowninFig.6. Thisprovesbeneficialforinitializationand
−
maximum-entropyconsiderations.
2. Undermildassumptionsonπ (as)(seeProp.E.2),theunsquashedπ˜ hassub-gaussian
∗ ∗
|
tailscomparedtotheheaviersub-exponentialtailsoftanh-squashing.
3. Rescalinginputstoemulate1. bothsimplifiesourentropylower-bound(30)intoEq.(81)
andensuresamonotoniccouplingofkineticenergyandmarginalentropy(seeRemarkB.2).
RemarkE.1(SquashingofGaussianisUniform). ThedeterminantoftheerrorfunctionJacobianis
inversetothedensityoftheGaussianp˜(X) = (X 0,1)uptotheconstantfactor 1. Thusthe
N | 2 2
densityp(a)ofa=erf(X),X p˜isuniformp(a)= ( 1,1),as
∼ U −
p(a)=p˜(X) ·| detJ erf (X) | − 1 = √2 1 πσ2 exp (cid:18) −2 x σ 2 2 (cid:19) · (cid:12) (cid:12) (cid:12) (cid:12)√ 2 π exp( − x2) (cid:12) (cid:12) (cid:12) (cid:12) − 1 = 2 1 . (71)
Given that the squashed target density is defined by the Q-function, that is modeled by a neural
network,withboundedrewards,wecaninferthefollowingabouttheunsquasheddistribution.
PropositionE.2(ScoreandTailBehaviorofUnsquashedPolicies). Assumethetargetsquashed
densityπ (as)iscontinuouslydifferentiableon( 1,1)withaboundedderivative π (as) L
∗ a ∗
| − |∇ | |≤
(Lipschitzcontinuity),andisboundedawayfromzeroneartheactionbounds,meaningπ (as)
∗
| ≥
c>0as a 1. Then,theunsquasheddensityscorefunction, logπ˜ (X s),isasymptotically
| |→ ∇
X1 ∗ 1
|
entirelydominatedbythesquashingfunction’sJacobian,yielding:
1. Alinearscoreforerrorfunctionsquashing(f =erf):
lim logπ˜ (X s)= 2X .
X1→±∞∇ X1 ∗ 1
| −
1
2. Aconstantscoreforhyperbolictangentsquashing(f =tanh):
lim logπ˜ (X s)= 2.
X1→±∞∇ X1 ∗ 1
| ∓
Consequently,erf-squashingyieldssub-Gaussiantails,whereastanh-squashingyieldsstrictlysub-
exponentialtails.
Proof. Applying the change of variables formula to the score of π˜ for f erf,tanh , where
∈ { }
detJ (X ) =f (X ),andthelog-derivativetrickyields
f 1 ′ 1
| |
logπ˜ (X s)= logπ (f(X )s)+ logf (X )
∇
X1 ∗ 1
| ∇
X1 ∗ 1
| ∇
X1 ′ 1
π (as) f (X )
= ∇ a ∗ | f ′ (X 1 )+ ′′ 1 . (72)
π (as) · f (X )
∗ | ′ 1
Underourassumptions,theterm ∇ π a ∗ π ( ∗ a (a s | ) s) isstrictlyboundedinmagnitudebyL/c. Becauseboth
squashingfunctionshavevanishinggra|dientsattheextremities,lim f (X ) = 0,thefirst
termofEq. 72vanishesinthelimit:
X1→±∞ ′ 1
(cid:12) (cid:12)
lim (cid:12) (cid:12)∇ a π ∗ (a | s) f ′ (X 1 ) (cid:12) (cid:12) lim L f ′ (X 1 )=0. (73)
X1→±∞ (cid:12) π ∗ (a | s) · (cid:12)≤X1→±∞ c
Theasymptoticbehaviorofthescoreisthuscompletelydeterminedbythesecondterm,
f′′(X1),
f′(X1)
whichisthescoreoftheJacobiandeterminant.
Forerrorfunctionsquashing,f(X )=erf(X ),thederivativeisf (X )= 2 exp( X2)andthus
1 1 ′ 1 √π − 1
(cid:18) (cid:19)
f (X ) d 2
′′ 1 = log X2 = 2X . (74)
f (X ) dX √π − 1 − 1
′ 1 1
30

|     |     |     |     |     | tanh | erf |     | Gaussianscore |     |     |     |     |
| --- | --- | --- | --- | --- | ---- | --- | --- | ------------- | --- | --- | --- | --- |
(a)Squashingtransformationsandtheirderivatives
|     |     | Squashingtransformations |     |     |     |     |     | Squashingtransformationderivatives |     |     |     |     |
| --- | --- | ------------------------ | --- | --- | --- | --- | --- | ---------------------------------- | --- | --- | --- | --- |
1
1
| )x(f |     |     |     |     |     | )x(′f |     |     |     |     |     |     |
| ---- | --- | --- | --- | --- | --- | ----- | --- | --- | --- | --- | --- | --- |
0
0.5
1
|     | −   |     |     |     |     |     | 0   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     |     | 2   | 0   |     | 2   |     |     | 2   |     | 0   | 2   |     |
|     |     | −   |     |     |     |     |     | −   |     |     |     |     |
|     |     |     | x   |     |     |     |     |     |     | x   |     |     |
(b)Probabilitydensitiesinducedbydifferentsquashingtransformations
|     |     | σ2 =1/4 |     |     |     | σ2 =1/2 |     |     |     | σ2  | =1  |     |
| --- | --- | ------- | --- | --- | --- | ------- | --- | --- | --- | --- | --- | --- |
|     | 1.5 |         |     |     | 1.5 |         |     |     | 1.5 |     |     |     |
))x(f(
|     | 1   |     |     |     | 1   |     |     |     | 1   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a   | 0.5 |     |     |     | 0.5 |     |     |     | 0.5 |     |     |     |
p
|     | 0   |        |       |     | 0   |        |       |     | 0   |        |       |     |
| --- | --- | ------ | ----- | --- | --- | ------ | ----- | --- | --- | ------ | ----- | --- |
|     | 1   | 0.5    | 0 0.5 | 1   |     | 1 0.5  | 0 0.5 | 1   | 1   | 0.5    | 0 0.5 | 1   |
|     | −   | −      |       |     | −   | −      |       |     | −   | −      |       |     |
|     |     | a=f(x) |       |     |     | a=f(x) |       |     |     | a=f(x) |       |     |
(c)ComparisonbetweentheGaussianscoreandthelog-Jacobian-determinantgradients
|     |     | σ2  | =1/4 |     |     | σ2 =1/2 |     |     |     | σ2  |     |     |
| --- | --- | --- | ---- | --- | --- | ------- | --- | --- | --- | --- | --- | --- |
=1
|        | 4   |     |     |     | 4   |     |     |     | 4   |     |     |     |
| ------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| )·(gol | 2   |     |     |     | 2   |     |     |     | 2   |     |     |     |
|        | 0   |     |     |     | 0   |     |     |     | 0   |     |     |     |
∇ x
|     | 2   |     |     |     | 2   |     |     |     | 2   |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | −   |     |     |     | −   |     |     |     | −   |     |     |     |
|     | 4   |     |     |     | 4   |     |     |     | 4   |     |     |     |
|     | −   |     |     |     | −   |     |     |     | −   |     |     |     |
|     |     | 2 1 | 0 1 | 2   |     | 2 1 | 0 1 | 2   |     | 2 1 | 0 1 | 2   |
|     | −   | −   |     |     |     | − − |     |     | −   | −   |     |     |
|     |     |     | x   |     |     |     | x   |     |     |     | x   |     |
Figure6: One-dimensionalillustrationofactionsquashingfunctionproperties. Thediffusionprocess
producesanunconstrainedsampleX R,whichismappedtoavalidactiona=f(X ) [ 1,1]
|     |     |     |     |     | 1   |     |     |     |     |     | 1   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
byadifferentiablesquashingfunction. ∈ (a)Comparingthefunctionandderivativeofstandardhyper- ∈ −
bolictangentandunscalederrorfunctionsquashingshowsamarginallymoreagressivesquashing.
The peak derivative is higher and drops off quicker for the error function. (b) Squashing zero-
meanGaussiansofdifferentvarianceandinspectingtheresultingprobabilitydensityrevealstwo
properties. Forthespecificvarianceσ2 =1/2,theerrorfunctionsquashestheGaussianperfectly
into the uniform distribution ( 1,1). Furthermore, the tanh-squashed density drops to zero at
the extremes, even for large variance. U − This can be shown for any Gaussian and tanh squashing,
lim x p a (tanh(x)) = 0, while the error function squashing has lim x p a (erf(x)) =
|     | forσ→2±>∞0.5andlim |     |     |     |          |          |     | (c)Comparison→o±f∞theGaussiansco |     |     |     | ∞   |
| --- | ------------------ | --- | --- | --- | -------- | -------- | --- | -------------------------------- | --- | --- | --- | --- |
|     |                    |     |     | p   | (erf(x)) | = 0forσ2 | <   | 0.5.                             |     |     |     | re  |
|     |                    |     | x   | a   |          |          |     |                                  |     |     |     |     |
logp (x)= x/σ→2±w∞iththelog-Jacobian-determinantgradients log f (x) thatarisefrom
|     | x   | X 1 |     |     |     |     |     |     | x   | ′   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
∇ the chang e -of-vari − ablecorrectioninobjective(13). Forσ2 =1/2,the ∇ e rror-f | un ctio | nlog-Jacobian-
determinantgradientsatisfies log erf′(x) = 2x,exactlymatchingtheGaussianscore. This
x
|     |     |     |     | ∇   | |   | |   | −   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
illustrateswhyanappropriatelyscalederror-functionsquashingtransformationleadstothesimplified
AMDPobjective15.
31

Sincethescoreisasymptoticallylinear,thedensitydecaysasexp( X2),provingsub-Gaussiantails.
− 1
Forhyperbolictangentsquashing,f(X )=tanh(X ),thederivativeisf (X )=1 tanh2(X )
1 1 ′ 1 1
−
andthus
f (X ) 2tanh(X )(1 tanh2(X ))
′′ 1 = − 1 − 1 = 2tanh(X ). (75)
f ′ (X 1 ) 1 tanh2(X 1 ) − 1
−
TakingthelimitasX ,thescoreapproaches 2astanh(X ) 1. Anasymptotically
1 1
→ ±∞ ∓ → ±
constantscoreimpliesthedensitydecaysasexp( 2X ),provingstrictlysub-exponentialtails.
1
− | |
RemarkE.3(Linearrestoringforce). Notethattheusageoftheerrorfunctionforsquashingcreates
alinearspring-likerestoringforce 2X (seePropositionE.2)forthescorefunctioninthesquashed
1
−
space. ThisimprovesrobustnesstooutliercriticgradientsandisalsorelevantforGaussianpolicy
MaxEnt-RLalgorithms,suchasSAC[45],whichalsofollowthescoreimplicitlyintheirobjective
throughbackpropagationthroughthechange-of-variablesandsincelogπ (as)=Qπ(s,a)/α.
∗
|
AsalsodetailedinSection4,theerrorfunctionprovidesanopportunitytochoosethescalingfactor
k(see(14))suchthatthemodifiedadjointmatchingloss(Eq. (13))canbesimplifiedto(Eq. (15)),
bycancelingthegradientofthelogratiolog(cid:12) Π0 1 (X1| s) (cid:12). Here,weshowthisspecificdesignchoice
(cid:12)detJf(X1)(cid:12)
fortheone-dimensionalcaseforsimplicity,wheretheelement-wiseextensionisstraightforward.
Tothisend,recallthatforaconstantscalingfactorkthesclaederrorfunctionwasdefinedas
erf(kx)=
2 (cid:90) kx
exp
(cid:0) v2(cid:1)
dv, (76)
√π −
0
whichgivesustheJacobian
J (x)=
derf(kx)
k =
2k
exp
(cid:0) k2x2(cid:1)
. (77)
erf
dx · √π −
ThescalingparameterkprovidesadegreeoffreedomthatallowsustoshapetheJacobiansuchthat
thegradientofthelogratioinEq. (13)cancels. Moreconcretely,thespecificchoicek = 1 with
√2σ¯2
1
σ¯2 =
(cid:82)1
σ2(τ)dτ (seeAppendixE.3)yields
1 0
2
(cid:18) X2(cid:19)
J (X )= exp 1 , (78)
erf 1 (cid:112) 2πσ¯2 −2σ¯2
1 1
whichalsoequalstheabsolutedeterminantoftheJacobianintheone-dimensionalcase. Wecannow
writethelogratioinEq. (13)as
log(cid:12) (cid:12)d Π et 0 1 ( J X f ( 1 X | s 1 ) ) (cid:12) (cid:12) = − 1 2 log (cid:0) 2πσ¯ 1 2(cid:1) − 2σ 1 ¯ 1 2 X 1 2 − log2+ 1 2 log (cid:0) 2πσ¯ 1 2(cid:1) + 2 x σ¯ 2 1 1 2 (79)
= log2, (80)
−
whichisaconstantsuchthatitsgradientiszero.
RemarkE.4(ErrorfunctionsquashingsimplifiesEntropyLowerBound). ApplyingEq. (80)tothe
marginal,squashedentropylowerbound(30)reveals
(cid:20)(cid:90) 1 1 (cid:21)
H (πu( ·| s)) ≥− E X ∼ Πu 0 2∥ u(X τ ,s,τ) ∥ 2dτ +log2= L s ENT (u), (81)
thusdirectlyconnectingthekineticenergyofthediffusiontotheentropylosscomparedagainstthe
uniformmarginal, ( ( 1,1))=log2,thatisachievedforzerocontrolatinitialization.
H U −
E.8 Implementationdetails
Lossscaling Weutilizeageometricnoiseschedulewhichcoversabroadrangeofnoiselevels,
i.e.σ(τ),whichdirectlyaffectsthepredictedneuralnetworkoutputscale,astheAdjointMatching
targets scale proportionally with σ(τ). Thus we scale the neural network output by σ(τ) during
inferenceandlosscomputationandscaletheMSE-losswith 1 toweightthedifferenttimesteps,
σ(τ)
32

whichdoesnotaffecttheoptimalsolution[48].Anobservantreadermightnoticethe 1 intheAdjoint
α
Matchingtargetsandworryaboutnumericalandoptimizationinstabilityatlowertemperatureswhen
thecriticitselfissmooth. Ourempiricalexperienceshowsthatscalingthelosswithα,adirectloss
scalingofalltimesandsamplesthatclearlydoesnotaffecttheoptimalsolution,slowsdowntraining
fartoomuchasαdecays.
33

E.9 Detailedalgorithmicdescription
Weprovideafullalgorithmdescriptionfortheon-policycase,thatisheavilyinspiredbyREPPO
[108]below. Notethatourimplementationisisnotfullyoptimizedbutrathersimple. Asanexample,
wealwayssamplenewactionsforthenextstatetodeterminetheTD-λreturns,althoughitwouldbe
possibletoreusethenexttransitionsactiongiventheon-policysettingandonlysamplefreshactions
forthetruncationcase.
Algorithm2:On-policyAMDP:AdjointMatchingDiffusionPolicy
Input :Initializedparametersforpolicyθsuchthatu 0,criticϕ,temperatureαandtrust
θ
≈
regionLagrangianλ
1 foreachiterationdo
// Collect Parallel Policy Rollouts into Buffer
B
2 =
B ∅
3 forstepk =1toK do
// Sample action for each environment i
4 Solve(6)forX 1,t usingEuler-Maruyamainstatesi t ,integrate ∥ u(X τ ,si t ) ∥ 2alongthe
pathanddeterminetheinnertermh of(16)
i
5 ApplyErrorfunctionsquashingai t ← erf(X 1 i)
6 Collecttransition(s t ,a t ,r t ,s t+1 ) i ineachenvironmenti
// Compute values for TD-λ
7 Solve(6)forX 1′ instatesi t+1 ,applysquashingforai t ′,andevaluatenextstatevalue
Q
t+1
=Q
ϕ
(si
t+1
,ai
t
′)
8 Addtobuffer (s t ,a t ,r t ,s t+1 ,X 1,t ,Q t+1 ,h) i i
B ←B∪{ }
9 end
10 ComputeTD-λreturnsV t usingr t ,Q t+1
11 foreachcriticepochdo
12 foreachminibatchin do
B
13 OptimizecriticQ ϕ (s t ,a t )withTD-λreturnsV t andentropylowerboundh i using
HL-Gauss[35]lossandauxiliarylosslikeREPPO[108].
14 end
15 end
16 ComputeQ-scores x Q ϕ (f erf (X 1,t ),s t )onceandaddtobuffer .
∇ B
17 foreachactorepochdo
18 foreachminibatchin do
19 NotethatX 1,t from B BufferaredistributedasΠ 1 u¯(X 1 | s t )
20 Samplerandomtimeτ [0,1],determinenoiselevelσ(τ)andsample
∼U
X Π0
τ,t ∼ τ 1
21 Computetar | getsσ(τ)
∇
xα 1Q ϕ (f erf (X 1,t ),s t )usingcurrenttemperatureαand
precomputedQ-score
22 Evaluateoldmodelcontrolu old (X τ,t ,s t ,τ)
23 Optimizeactoru θ (X τ ,s,τ)andλwith(19)
24 Auto-tunetemperatureα(seeAppendixE.6).
25 end
26 end
27 Setu old u θ .
←
28 end
F Experimentalsetup
Table 2 lists the default hyperparameters for all used algorithms that form the basis for the on-
policyexperiments. FollowingthereferenceREPPOcodebase2, wemakethefollowingchanges
perbenchmark: Thediscountfactorisadjustedtoγ =0.97fortheMujocoPlaygroundsHumanoid
tasks and for ManiSkill a heuristic, based on the varying episode length L, γ = 1 10 is used.
− L
2https://github.com/cvoelcker/reppo
34

Thedistributionalcriticvaluebinrangearealsoadjustedtothe(discounted)returnrangetoprevent
saturation.
DuetotheCPU-basedsimulationofHumanoidBench,weuseonly128parallelenvironmentswith
128 environment steps in each iteration to achieve a buffer size of 16384. Thus we switch to 8
minibatchesand8epochswithabatchsizeof2048.
Table2: Hyperparametersforallalgorithms.
AMDP
| Parameter |     | REPPO | DIME | SPO | PPO | FPO | DPPO |
| --------- | --- | ----- | ---- | --- | --- | --- | ---- |
(Ours)
ActorNetwork
| Hiddendim.      | 512  | 512  | 512  | 256 | 256 | 32   | 256  |
| --------------- | ---- | ---- | ---- | --- | --- | ---- | ---- |
| Hiddenlayers    | 3    | 3    | 3    | 3   | 3   | 5    | 3    |
| Activation      | GeLU | GeLU | GeLU | ELU | ELU | SiLU | Mish |
| Flow/diff.steps | 16   | N/A  | 16   | N/A | N/A | 10   | 8    |
CriticNetwork
|               | Dist.      | Dist.      |      |     |     |      |      |
| ------------- | ---------- | ---------- | ---- | --- | --- | ---- | ---- |
| Critictype    |            |            | N/A  | MSE | MSE | MSE  | MSE  |
|               | (HL-Gauss) | (HL-Gauss) |      |     |     |      |      |
| Hiddendim.    | 512        | 512        | 512  | 256 | 256 | 256  | 256  |
| Hiddenlayers  | 3          | 3          | 3    | 3   | 3   | 5    | 3    |
| Ensemble/bins | 151bins    | 151bins    | 100  | 1   | 1   | 1    | 1    |
| Activation    | GeLU       | GeLU       | GeLU | ELU | ELU | SiLU | Mish |
Optimization
| Optimizer    | Adam   | Adam   | Adam   | Adam    | Adam   | Adam   | Adam   |
| ------------ | ------ | ------ | ------ | ------- | ------ | ------ | ------ |
| ActorLR      | 3×10−4 | 3×10−4 | 3×10−4 | 1×10−3  | 1×10−3 | 3×10−4 | 3×10−4 |
| CriticLR     | 3×10−4 | 3×10−4 | 3×10−4 | 1×10−3  | 1×10−3 | 3×10−4 | 3×10−4 |
| Maxgrad.norm | 0.5    | 0.5    | N/A    | 1.0     | 1.0    | 1.0    | 1.0    |
|              | ϵ=0.1  | ϵ=0.1  |        | ϵ=0.2   | ϵ=0.2  | 0.2    | 0.2    |
| Constraint   |        |        | N/A    |         |        |        |        |
|              | KL     | KL     |        | Penalty | Clip   | Clip   | Clip   |
Additional/Off-PolicySettings
|                | 1   | 1   | 1   |     |     |     |     |
| -------------- | --- | --- | --- | --- | --- | --- | --- |
| Update-to-data |     |     |     | N/A | N/A | N/A | N/A |
|                | 32  | 32  | 32  |     |     |     |     |
ratio
| Discount      | 0.99                         | 0.99   | 0.99   | N/A  | N/A | N/A | N/A |
| ------------- | ---------------------------- | ------ | ------ | ---- | --- | --- | --- |
| Batchsize     | 1024                         | 1024   | 256    | 1024 | N/A | N/A | N/A |
| Buffersize    | 131072                       | 131072 | 131072 | N/A  | N/A | N/A | N/A |
| Targetentropy | −1.0dim(A)−0.5dim(A)−4dim(A) |        |        | N/A  | N/A | N/A | N/A |
35

Table3: HyperparametersofAMDPanddiffusion-basedbaselinesfortheDMCDogandHumanoid
benchmarksuitesintheoff-policysetting.
|           | AMDP   |      |     |         | Consistency |
| --------- | ------ | ---- | --- | ------- | ----------- |
| Parameter |        | DIME | QSM | Diff-QL |             |
|           | (Ours) |      |     |         | -AC         |
ActorNetwork
| Hiddendim.      | 512   | 256      | 256    | 256 | 256 |
| --------------- | ----- | -------- | ------ | --- | --- |
| Hiddenlayers    | 3     | 3        | 3      | 4   | 4   |
| Flow/diff.steps | 32    | 16       | 15     | 5   | N/A |
| Priordistr.     | Dirac | N(0,2.5) | N(0,1) | N/A | N/A |
CriticNetwork
| Hiddendim.     | 2048 | 2048 | 2048 | 256 | 256 |
| -------------- | ---- | ---- | ---- | --- | --- |
| Hiddenlayers   | 2    | 2    | 2    | 2   | 3   |
| Bins/quantiles | 100  | 100  | N/A  | N/A | N/A |
Optimization
| Optimizer | Adam   | Adam   | Adam   | Adam   | Adam   |
| --------- | ------ | ------ | ------ | ------ | ------ |
|           | 3×10−4 | 3×10−4 | 3×10−4 | 1×10−5 | 1×10−5 |
ActorLR
| CriticLR      | 3×10−4 | 3×10−4 | 3×10−4 | 3×10−4 | 3×10−4 |
| ------------- | ------ | ------ | ------ | ------ | ------ |
| TemperatureLR | 1×10−3 | 1×10−3 | N/A    | N/A    | N/A    |
AdditionalSettings
| Update-to-dataratio | 2       | 2        | 1    | 1    | 1    |
| ------------------- | ------- | -------- | ---- | ---- | ---- |
| Discount            | 0.99    | 0.99     | 0.99 | 0.99 | 0.99 |
| Batchsize           | 256     | 256      | 256  | 256  | 256  |
| Buffersize          | 106     | 106      | 106  | 105  | 105  |
| Targetentropy       | −dim(A) | −4dim(A) | N/A  | N/A  | N/A  |
| Explorationsteps    | 5       | 5000     | 104  | 104  | 104  |
| Score-Qalign.factor | N/A     | N/A      | 50   | N/A  | N/A  |
F.1 Benchmarks
DeepMindControlSuite. DeepMindControlSuite(DMC)[104]isacollectionofcontinuous-
controlenvironmentbuiltontheMuJoCophysicsengine. Itprovidesstandardizedtaskscovering
locomotion, balance, and motor with continuous state and action spaces. Representative DMC
domainsareshowinFigure7.
Forouroff-policyevaluation,weusesevenhigh-dimensionallocomotiontasks: fourtasksusingthe
dogembodimentandthreetasksusingthehumanoidembodiment. Theseexperimentsusetheoriginal
CPU-baseddm_controlimplementationandaredistinctfromouron-policyMuJoCoPlayground
experiments,whichuseGPU-acceleratedMJXreimplementationsofDMCtasks. Thecompletetask
setissummarizedinTable4.
Figure 7: DeepMind Control Suite benchmark domains. The suite covers a diverse set of
continuous-controlproblems, randingfromclassiccontroltaskssuchasAcrobot, Cart-pole, and
Pendulum to locomotion and manipulation-style domains such as Cheetah, Walker, Humanoid,
Manipulator,andFish.
MuJoCo Playground: DMC and Humanoid. We evaluate on a set of tasks from MuJoCo
Playground, a GPU-accelerated robot-learning benchmark suite built on MuJoCo XLA (MJX).
36

Table4: DMControlevaluationtasksusedinouroff-policyexperiments. Observationdimensions
correspondtoflattenedstateobservations.
| Category | Task      | Obs. Act. Description                      |
| -------- | --------- | ------------------------------------------ |
|          | dog-stand | 223 38 Maintainanuprightstandingposture.   |
|          | dog-walk  | 223 38 Moveforwardatthewalkingtargetspeed. |
Dog
|     | dog-trot       | 223 38 Moveforwardatthetrottingtargetspeed.   |
| --- | -------------- | --------------------------------------------- |
|     | dog-run        | 223 38 Moveforwardattherunningtargetspeed.    |
|     | humanoid-stand | 67 21 Maintainanuprightposturewhileminimizing |
movement.
Humanoid
|     | humanoid-walk | 67 21 Walkatthetargethorizontalspeed. |
| --- | ------------- | ------------------------------------- |
|     | humanoid-run  | 67 21 Runatthetargethorizontalspeed.  |
Ourevaluationincludes20environmentsfromtheMuJoCoPlaygroundreimplementationofthe
DeepMindControl(DMC)Suite,spanningclassiccontrol,planarlocomotion,targetreaching,and
simplemanipulation-stylecontroltasks. WesometimesabbreviateMuJoCoPlaygroundasMJX,to
distinguishMJXDMCfromtheoff-policy(CPU-based)MuJoCoDMCtasks.
Weadditionallyevaluatefourjoystick-basedhumanoidlocomotiontasksusingtheUnitreeG1and
BoosterT1embodimentsonflatandroughterrain, whichwedenoteasMuJoCoPlayground(or
MJX)Humanoid.
Figure8: RepresentativeMuJoCoPlaygroundenvironments. Thebenchmarkprovidesdiverse
continuous-controltasksacrossclassiccontrol,locomotion,andmanipulation-stylesettings.
AsummaryofallusedMuJoCoPlaygrondtaskscanbefoundinTable5,eachrepresentingadistinct
skill.
37

Table5: MuJoCoPlaygroundevaluationtasksusedinourexperiments. Policyandcriticobservation
dimensionsarereportedseparately. DMControltasksuseidenticalobservationsforbothnetworks,
whilehumanoidtasksprovideprivilegedobservationsonlytothecritic.
| Category | Task           | PolicyObs. CriticObs. | Act. Description       |
| -------- | -------------- | --------------------- | ---------------------- |
|          | AcrobotSwingup | 6 6                   | 1 Swingupandbalancethe |
pole.
|     | AcrobotSwingupSparse | 6 6 | 1 Sparserewardvariantof |
| --- | -------------------- | --- | ----------------------- |
AcrobotSwingup.
|     | BallInCup             | 8 8 | 2 Puttheballinthecup.   |
| --- | --------------------- | --- | ----------------------- |
|     | CartpoleBalance       | 5 5 | 1 Balancethecartpole.   |
|     | CartpoleBalanceSparse | 5 5 | 1 Sparserewardvariantof |
CartpoleBalance.
|     | CartpoleSwingup       | 5 5 | 1 Swingupthecartpole.   |
| --- | --------------------- | --- | ----------------------- |
|     | CartpoleSwingupSparse | 5 5 | 1 Sparserewardvariantof |
DM Control
CartpoleSwingup.
|     | CheetahRun     | 17 17 | 6 Trainaplanarcheetahtorun. |
| --- | -------------- | ----- | --------------------------- |
|     | FingerSpin     | 9 9   | 2 Spinthebody.              |
|     | FingerTurnEasy | 12 12 | 2 Turnthebodytoatarget      |
angle.
|     | FingerTurnHard | 12 12 | 2 Hardertarget-anglevariant |
| --- | -------------- | ----- | --------------------------- |
ofFingerTurnEasy.
|     | FishSwim    | 24 24 | 5 Swimwithsmoothreward.   |
| --- | ----------- | ----- | ------------------------- |
|     | HopperStand | 15 15 | 4 Balanceanuprighthopper. |
|     |             | 15 15 | 4 Hopforward.             |
HopperHop
|     | PendulumSwingup | 3 3 | 1 Swingupandbalancethe |
| --- | --------------- | --- | ---------------------- |
pendulum.
|     | ReacherEasy | 6 6 | 2 Reacharandomizedtarget |
| --- | ----------- | --- | ------------------------ |
withrelaxedtolerance.
|     | ReacherHard | 6 6 | 2 Reacharandomizedtarget |
| --- | ----------- | --- | ------------------------ |
withstrictertolerance.
|     | WalkerStand | 24 24 | 6 Standupright.           |
| --- | ----------- | ----- | ------------------------- |
|     | WalkerWalk  | 24 24 | 6 Walkatatargethorizontal |
velocity.
|     | WalkerRun | 24 24 | 6 Runatatargethorizontal |
| --- | --------- | ----- | ------------------------ |
velocity.
|     | G1JoystickFlatTerrain | 103 216 | 29 Trackjoystickcommandson |
| --- | --------------------- | ------- | -------------------------- |
flatterrain.
Humanoid
|     | G1JoystickRoughTerrain | 103 216 | 29 Trackjoystickcommandson |
| --- | ---------------------- | ------- | -------------------------- |
roughterrain.
|     | T1JoystickFlatTerrain | 85 180 | 23 Trackjoystickcommandson |
| --- | --------------------- | ------ | -------------------------- |
flatterrain.
|     | T1JoystickRoughTerrain | 85 180 | 23 Trackjoystickcommandson |
| --- | ---------------------- | ------ | -------------------------- |
roughterrain.
38

Maniskill3. ManiSkill3[101]isalarge-scaleGPU-parallelizedsimulationbenchmarkdesigned
forscalabletrainingofembodiedagents. Itoffersdiverseobject-centriccontact-richmanipulation
taskswithdiverseobjectgeometriessuchasgrasping,assembling,andtooluse,withsupportforboth
imitationandreinforcementlearning.
Figure9: OverviewofManiSkill3SimulationEnvironments. Exampleobject-centricmanipulation
tasksillustratingthediversityofinteractionssupportedbyManiSkill3.
AsummaryofalltasksincludedinourreportedManiskill3benchmarkcanbefoundinTable6,each
representingadistinctskill.
Table6: ManiSkill3evaluationtasksusedinourexperiments.
| Category | Task                | Description                             |
| -------- | ------------------- | --------------------------------------- |
|          | PegInsertionSide-v1 | Pickupapegandinsertitintoaboxwithahole. |
|          | LiftPegUpright-v1   | Moveapeglyingonthetabletoanupright      |
position.
|     | PickCube-v1 | Graspacubeandmoveittoatargetgoal |
| --- | ----------- | -------------------------------- |
position.
Table-top 2F
|     | PlaceSphere-v1  | Placeasphereintoashallowbin.           |
| --- | --------------- | -------------------------------------- |
|     | PokeCube-v1     | Pokeacubewithapegandpushittothetarget. |
|     | PullCube-v1     | Pullacubeontoatargetregion.            |
|     | PullCubeTool-v1 | UseanL-shapedtooltopullanout-of-reach  |
cube.
|     | PushT-v1     | PushaT-shapedblockintothetargetregion.  |
| --- | ------------ | --------------------------------------- |
|     | RollBall-v1  | Pushandrollaballtoagoalregion.          |
|     | StackCube-v1 | Stackonecubeontopofanotherandreleaseit. |
39

HumanoidBench. HumanoidBench[94]evaluateswhole-bodyhumanoidcontrolacrosslocomo-
tion,agility,andmanipulationtasks. Comparedwithstandardlocomotionbenchmarks,thesetasks
requirethepolicytocombinebalance,long-horizoncoordination,andtask-directedbehavior. We
usethisbenchmarktotestwhethertheexpressivityofdiffusionpoliciesimprovesperformancein
complexhigh-dimensionalcontrol.
Asummaryofall29usedHumanoidBenchtaskscanbefoundinTable7,eachrepresentingadistinct
skill.
Figure10: OverviewofHumanoidBenchSimulationEnvironments. Theselectedtaskscover
locomotion,staticmanipulation,anddynamicmanipulationcategories.
40

Table7: HumanoidBenchevaluationenvironmentsusedinourexperiments.
| Category | Environment     | Description                                |
| -------- | --------------- | ------------------------------------------ |
|          | h1hand-stand-v0 | Maintainastandingpose.                     |
|          | h1hand-walk-v0  | Keepforwardvelocityclosetothewalkingtarget |
withoutfalling.
|     | h1hand-run-v0   | Runforwardatthetargetspeed.                 |
| --- | --------------- | ------------------------------------------- |
|     | h1hand-reach-v0 | Reacharandomlyinitialized3Dpointwiththeleft |
hand.
|     | h1hand-maze-v0 | Reachthegoalpositioninamazebytakingmultiple |
| --- | -------------- | ------------------------------------------- |
Locomotion
turnsatintersections.
|     | h1hand-hurdle-v0     | Moveforwardwhileovercominghurdles.          |
| --- | -------------------- | ------------------------------------------- |
|     | h1hand-crawl-v0      | Moveforwardwhilepassingthroughatunnel.      |
|     | h1hand-sit_simple-v0 | Sitontoachairsituatedcloselybehindtherobot. |
|     | h1hand-sit_hard-v0   | Sitontoachairwithrandomizedrobotandchair    |
configurations.
|     | h1hand-balance_simple-v0 | Balanceonanunstableboardwithafixedspherical |
| --- | ------------------------ | ------------------------------------------- |
pivot.
|     | h1hand-balance_hard-v0 | Balanceonanunstableboardwithamoving |
| --- | ---------------------- | ----------------------------------- |
sphericalpivot.
|     | h1hand-stair-v0 | Traversearepeatedsequenceofupwardand |
| --- | --------------- | ------------------------------------ |
downwardstairs.
|     | h1hand-slide-v0 | Walkoverarepeatedsequenceofupwardand |
| --- | --------------- | ------------------------------------ |
downwardslides.
|     | h1hand-pole-v0 | Travelforwardthroughdense,thinpoleswithout |
| --- | -------------- | ------------------------------------------ |
collidingwiththem.
|     | h1hand-cube-v0 | Manipulatetwoin-handcubestomatcharandomly |
| --- | -------------- | ----------------------------------------- |
initializedtargetorientation.
|     | h1hand-bookshelf_simple-v0 | Relocateobjectsacrossshelvesinafixedorder. |
| --- | -------------------------- | ------------------------------------------ |
|     | h1hand-bookshelf_hard-v0   | Relocateobjectsacrossshelveswithrandomized |
objectordersanddestinations.
|     | h1hand-window-v0 | Useawindowwipingtoolwhilekeepingitstip |
| --- | ---------------- | -------------------------------------- |
paralleltothewindow.
Whole-body h1hand-spoon-v0 Useaspoontofollowacircularpatterninsideapot.
manipulation h1hand-door-v0 Pulladooropenusingthedoorknobandtraverse
throughthedoorway.
|     | h1hand-push-v0 | Moveaboxtoarandomlyinitialized3Dpointona |
| --- | -------------- | ---------------------------------------- |
table.
|     | h1hand-basketball-v0 | Catchaballcomingfromarandomdirectionand |
| --- | -------------------- | --------------------------------------- |
throwitintothebasket.
|     | h1hand-truck-v0 | Unloadpackagesfromatruckbymovingthemonto |
| --- | --------------- | ---------------------------------------- |
aplatform.
|     | h1hand-package-v0 | Moveaboxtoarandomlyinitializedtargetposition. |
| --- | ----------------- | --------------------------------------------- |
|     | h1hand-cabinet-v0 | Opencabinetdoorsandmanipulateobjectsinside    |
thecabinet.
|     | h1hand-room-v0 | Organizescatteredobjectsbyreducingthevariance |
| --- | -------------- | --------------------------------------------- |
oftheirplanarlocations.
|     | h1hand-insert_normal-v0 | Inserttheendsofarectangularblockintotwosmall |
| --- | ----------------------- | -------------------------------------------- |
pegs.
|     | h1hand-insert_small-v0 | Inserttheendsofasmallerrectangularblockinto |
| --- | ---------------------- | ------------------------------------------- |
twosmallpegs.
|     | h1hand-powerlift-v0 | Liftabarbellofadesignatedmass. |
| --- | ------------------- | ------------------------------ |
41

Table8: Runtimeperformancecomparisonacrossenvironmentsandconfigurations. Allvaluesare
reportedinmillisecondsasmean onestandarddeviationoverfourruns. SeeAppendixF.2forthe
±
experimentsetup.
|        | Cartpole | Hopper | Walker | G1Joystick | T1Joystick |
| ------ | -------- | ------ | ------ | ---------- | ---------- |
| Method | Steps    |        |        |            |            |
|        | Balance  | Hop    | Run    | Flat       | Rough      |
EnvironmentRolloutTime
| REPPO  | – 84±0.3   | 1309±14  | 1657±10 | 9605±21  | 4107±37 |
| ------ | ---------- | -------- | ------- | -------- | ------- |
| AMDP   | 16 404±0.4 | 1694±7.4 | 2013±4  | 10031±28 | 4525±41 |
| rev.KL | 16 404±0.7 | 1671±18  | 2027±17 | 10041±31 | 4545±19 |
| AMDP   | 128 2738±5 | 4375±13  | 4743±22 | 13097±35 | 7501±43 |
| rev.KL | 128 2751±8 | 4418±29  | 4734±34 | 13129±42 | 7505±51 |
NetworkUpdateTime
| REPPO  | – 948±1.5     | 943±1.6   | 958±1.7   | 1014±1    | 999±3     |
| ------ | ------------- | --------- | --------- | --------- | --------- |
| AMDP   | 16 994±7.7    | 1030±11   | 1032±8    | 1113±14   | 1123±11   |
| AMDP   | 128 991±7.5   | 1023±11   | 1035±8    | 1117±13   | 1122±10   |
| rev.KL | 16 9944±11    | 10443±17  | 10520±19  | 11421±29  | 11258±17  |
| rev.KL | 128 71669±134 | 76239±176 | 76725±197 | 82101±182 | 80750±173 |
F.2 PerformanceBenchmarkingDetails
We select five tasks from the fast GPU- and JAX-based MuJoCo simulation with varying action
dimensionalityandsimulationcomplexity,removeallevaluationrelatedcomputationfromourJAX
[13]implementationandmeasurethetimeperiterationintheon-policysetting. Wemeasurethe
combinedtimeforinferencediffusionsamplingandenvironmentstepping,toaccuratelyportraythe
speedunderJIT-optimization,andthecombinedtimeforallnetworkupdaterelatedcomputations,i.e.,
targetvaluecomputation,criticupdatesandactorupdates,periteration. Weaccumulatethesetimes
forchunksof20iterations,skippingthefirstchunkforwarmupandconsideringthenext20chunks.
Themeasuredtimeperchunkisthendividedby20toobtainthetimespentperiteration. Thisyields
80measurementsacrossthefourseeds,exceptfortheslowreverseKL128stepsconfigurationdueto
timeouts,representing1600iterations.
AllbenchmarkswereperformedononeNVIDIAA100SXM440GBGPUand12AMDZen2CPU
cores,usingthesametypeofservercomputenodes,equippedwithdualAMDEPYCRome7402
CPUsandfourNVIDIAA100GPUsintotal. Allrunswereperformedwithexclusiveallocationof
thenodeandfourseedsrunninginparallel.
F.3 VRAMRequirements
In Appendix G.1, larger actor models are evaluated and we demonstrate the (low) VRAM
requirements of our method, even for larger actor network architectures, below. Utilizing
XLA_PYTHON_CLIENT_PREALLOCATE=false and nvidia-smi for VRAM measurement, we see
2722MiB,2788MiBand4710MiBrespectivelyforourstandardactorofroughly290kparameters,
4-block256wide( 2.7M)and10-block1024wide( 106M)residualactors(seeAppendixG.1).
|     | ≈   |     | ≈   |     |     |
| --- | --- | --- | --- | --- | --- |
Furthermore,wescaletoa1B-parameteractor(24-block2048wide)andsee24.1GiBwithoutany
reduced-precision or offloading. Note that this closely tracks the storage needed for the old and
current policy parameters, the Adam optimizer state, and the activations in single precision, and
remainsconstantasthenumberofdiffusionstepsincreases.
F.4 Computeresources
Experiments where performed on a range of hardware, from local workstations with consumer
NVIDIAGPUs(RTX3060,RTX2080Ti,RTX3080,RTX3090,RTX5090)tocomputeclusters,
equippedwithNVIDIAA10040GB.DuetothecomputationalefficiencyofourmethodandtheGPU-
accelerationofthemajorityofon-policyenvironments,eachexperimentrequireslittleresourcesand
doesnotrequireHPCresources.AsingleMuJoCoPlaygroundenvironmenttakesroughly20minutes,
aMuJoCoHumanoidorManiskillenvironment1-3hoursandonlyoff-policyandHumanoidBench
evaluationsrequiremultiplehoursoftraining.
42

G Furtherexperimentalresults
This appendix provides additional experimental results. Appendix G.1 investigates scaling the
diffusionactorarchitecture. Moreover, weprovidefulltrainingcurvesofall63On-Policyand7
Off-PolicyenvironmentsinAppendixG.2,G.3,G.4andG.5.
G.1 LargeActorModelScalingProof-of-Concept
To demonstrate the efficiency of our method with large networks, we scale the diffusion control
networkwhilemaintainingthecriticmodelsizeforfaircomparison,althoughwebelievethatour
methods’cheaplyrealizableexpressivitycancreatemeaningfulperformanceimprovementswhen
adjustingthecritic’sexpressiveness[57,74,79]. Inparticular,weexperimentwitharesidualnetwork
architectureinspiredbyDiT[82],usingaresidualarchitecturewithGatedGeLU[95]blockswith
threelayersof8/3expansionfactor,andAdaptiveLayerNorm(AdaLN)[82,83]forconditioning
usingcontextembeddingsthatcombineobservationandembeddedtimefourierfeatures. Thecontext
iscreatedwithatwo-layerGeLUMLP(usingthesamehiddendimensionastheresidualstream)
whichisthenprojectedwithanotherlinearlayerforeachAdaLNnormalizationatthestartofthe
residualblockonthestream(likeinPre-LN)beforethenormalizedandshiftedhiddenfeaturesare
passedtotheGeGLUblock.
In Fig 11 we compare our default 290k parameter model with a 2.7M parameter model using 4
blocksand256hiddendimensiononbothMuJoCoPlaygroundsuites. OntheHumanoidsuite,we
additionally evaluation an extremely large 106M-parameter actor, using ten blocks and a hidden
dimensionof1024.
Asexpected,justscalingtheactorwhilekeepingthecriticfixeddoesnotyieldlargedownstream
performanceimprovementsbuttheabilitytotrainthesemodelsizes,keepingallotherhyperparameters
identical,atallshowsaqualitativedifferenceofourscalablealgorithm.
|     | default:290k | residual2.7M | residual106M |     |     |
| --- | ------------ | ------------ | ------------ | --- | --- |
1000
30
| erocS MQI 750 |     | erocS MQI |     |     |     |
| ------------- | --- | --------- | --- | --- | --- |
20
500
|     | 900 |     | 10  |     |     |
| --- | --- | --- | --- | --- | --- |
30
| 250 | 750 |     | 0   |     |     |
| --- | --- | --- | --- | --- | --- |
25
600
|                   | 3 4   | 5 1e7 |                   | 3 4 | 5 1e7 |
| ----------------- | ----- | ----- | ----------------- | --- | ----- |
| 0                 |       |       | 10                |     |       |
| 0 1               | 2 3 4 | 5     | 0 1 2             | 3 4 | 5     |
| Environment Steps |       |       | Environment Steps |     |       |
| (a)MJXDMC         |       |       | (b)MJXHumanoid    |     |       |
Figure 11: Ablation results on scaling the actor model. Aggregated results for the MuJoCo
PlaygroundDMCandHumanoidsuites.
43

G.2 MuJoCoPlaygroundPer-TaskResults
The per-task DMC results in Fig. 12 show that AMDP is competitive across most environments.
Severaltasks,includingCartpole,Reacher,andWalkervariants,approachsaturatedperfromance
acrossdifferentmethods. Differencesaremorepronouncedontheharderlocomotiontasks,suchas
AcrobotSwingup,FishSwimandCartpoleSwingupSparse,whereAMDPperformsstrongly,whereas
DIMEandREPPOperformbetteronAcrobotSwingupSparseandtheHoppertasks. AMDP-BoN
evaluationimprovestheperformanceincomparisontoAMDPonseveraltaskswhilehavinglittle
effectwherereturnsarealreadysaturated.
|           |                 | AMDP(Ours) |           |                        | AMDPBoN(Ours) |     |             | DIME  |           | DPPO             |     |
| --------- | --------------- | ---------- | --------- | ---------------------- | ------------- | --- | ----------- | ----- | --------- | ---------------- | --- |
|           |                 | FPO        |           |                        | PPO           |     |             | REPPO |           | SPO              |     |
|           | Acrobot Swingup |            |           | Acrobot Swingup Sparse |               |     |             |       |           |                  |     |
|           |                 |            |           | 80                     |               |     | Ball In Cup |       |           | Cartpole Balance |     |
| 450       |                 |            | erocS MQI |                        |               |     | 1000        |       | 1000      |                  |     |
| erocS MQI |                 |            |           | 60                     |               |     | erocS MQI   |       | erocS MQI |                  |     |
|           |                 |            |           |                        |               |     | 750         |       |           | 750              |     |
| 300       |                 |            |           | 40                     |               |     |             |       |           |                  |     |
|           |                 |            |           |                        |               |     | 500         |       |           | 500              |     |
150
|     |       |       |     | 20  |     |     | 250 |         |     | 250     |     |
| --- | ----- | ----- | --- | --- | --- | --- | --- | ------- | --- | ------- | --- |
|     | 0     |       | 1e7 | 0   |     | 1e7 | 0   |         | 1e7 | 0       | 1e7 |
|     |       |       |     | 0 1 | 2 3 | 4 5 |     |         |     |         |     |
|     | 0 1 2 | 3 4 5 |     |     |     |     | 0 1 | 2 3 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|     |     |     |     | Cartpole Swingup |     |     | Cartpole Swingup Sparse |     |     | Cheetah Run |     |
| --- | --- | --- | --- | ---------------- | --- | --- | ----------------------- | --- | --- | ----------- | --- |
Cartpole Balance Sparse
| 1000      |       |       |           | 800 |     |     | 800       |       |               |         |     |
| --------- | ----- | ----- | --------- | --- | --- | --- | --------- | ----- | ------------- | ------- | --- |
| erocS MQI |       |       | erocS MQI |     |     |     | erocS MQI |       | erocS MQI 750 |         |     |
|           | 750   |       |           | 600 |     |     | 600       |       |               |         |     |
|           | 500   |       |           | 400 |     |     | 400       |       | 500           |         |     |
|           | 250   |       |           | 200 |     |     | 200       |       | 250           |         |     |
|           | 0     |       | 1e7       | 0   |     | 1e7 | 0         |       | 1e7           | 0       | 1e7 |
|           |       |       |           | 0 1 | 2 3 | 4 5 | 0 1 2     | 3 4 5 |               | 0 1 2 3 | 4 5 |
|           | 0 1 2 | 3 4 5 |           |     |     |     |           |       |               |         |     |
Environment Steps Environment Steps Environment Steps Environment Steps
Fish Swim
|           | Finger Spin |     |           | Finger Turn Easy |     |     | Finger Turn Hard |     |           |     |     |
| --------- | ----------- | --- | --------- | ---------------- | --- | --- | ---------------- | --- | --------- | --- | --- |
| 1000      |             |     |           | 1000             |     |     | 1000             |     | erocS MQI |     |     |
| erocS MQI |             |     | erocS MQI |                  |     |     | erocS MQI        |     | 600       |     |     |
|           | 750         |     |           | 750              |     |     | 750              |     |           |     |     |
400
|     | 500   |       |     | 500 |     |     | 500 |         |     |         |     |
| --- | ----- | ----- | --- | --- | --- | --- | --- | ------- | --- | ------- | --- |
|     | 250   |       |     | 250 |     |     | 250 |         | 200 |         |     |
|     | 0     |       | 1e7 | 0   |     | 1e7 | 0   |         | 1e7 | 0       | 1e7 |
|     | 0 1 2 | 3 4 5 |     | 0 1 | 2 3 | 4 5 | 0 1 | 2 3 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|     | Hopper Hop |     |     | Hopper Stand |     |     | Pendulum Swingup |     |     |     |     |
| --- | ---------- | --- | --- | ------------ | --- | --- | ---------------- | --- | --- | --- | --- |
Reacher Easy
| erocS MQI 450 |     |     | erocS MQI |     |     |     | erocS MQI 800 |     | 1000      |     |     |
| ------------- | --- | --- | --------- | --- | --- | --- | ------------- | --- | --------- | --- | --- |
|               |     |     |           | 750 |     |     |               |     | erocS MQI |     |     |
|               |     |     |           |     |     |     | 600           |     |           | 750 |     |
| 300           |     |     |           | 500 |     |     |               |     |           |     |     |
|               |     |     |           |     |     |     | 400           |     |           | 500 |     |
150
|     |       |       |     | 250 |     |     | 200   |       |     | 250     |     |
| --- | ----- | ----- | --- | --- | --- | --- | ----- | ----- | --- | ------- | --- |
|     | 0     |       | 1e7 | 0   |     | 1e7 | 0     |       | 1e7 | 0       | 1e7 |
|     | 0 1 2 | 3 4 5 |     | 0 1 | 2 3 | 4 5 | 0 1 2 | 3 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|           | Reacher Hard |     |           | Walker Run |     |     | Walker Stand |     |           | Walker Walk |     |
| --------- | ------------ | --- | --------- | ---------- | --- | --- | ------------ | --- | --------- | ----------- | --- |
| 1000      |              |     | erocS MQI |            |     |     | 1000         |     | 1000      |             |     |
| erocS MQI |              |     |           | 750        |     |     | erocS MQI    |     | erocS MQI |             |     |
|           | 750          |     |           |            |     |     | 750          |     |           | 750         |     |
500
|     | 500   |       |     |     |     |     | 500 |         |     | 500     |     |
| --- | ----- | ----- | --- | --- | --- | --- | --- | ------- | --- | ------- | --- |
|     | 250   |       |     | 250 |     |     | 250 |         |     | 250     |     |
|     | 0     |       | 1e7 | 0   |     | 1e7 | 0   |         | 1e7 | 0       | 1e7 |
|     | 0 1 2 | 3 4 5 |     | 0 1 | 2 3 | 4 5 | 0 1 | 2 3 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
Figure12: MuJoCoPlaygroundDMCper-taskresults. Single-taskIQMlearningcurvesforthe
| maincomparison. |     | Shadedregionsshow95%bootstrapconfidenceintervals. |     |     |     |     |     |     |     |     |     |
| --------------- | --- | ------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
TheHumanoidresultsinFig.15exhibitaconsistentsample-efficiencyadvantageofAMDPacross
alltasksincomparisontoallotheralgorithms,whereAMDP-BoNevalutionconsistentlyimproves
itsfinalperformance.
44

|     |     | AMDP(Ours) |     | AMDPBoN(Ours) |     |     |     | DIME  |     | DPPO |     |
| --- | --- | ---------- | --- | ------------- | --- | --- | --- | ----- | --- | ---- | --- |
|     |     | FPO        |     | PPO           |     |     |     | REPPO |     | SPO  |     |
G1 Joystick Flat Terrain G1 Joystick Rough Terrain T1 Joystick Flat Terrain T1 Joystick Rough Terrain
|              |     |     | erocS MQI 30 |     |     | erocS MQI |     |     | erocS MQI 32 |     |     |
| ------------ | --- | --- | ------------ | --- | --- | --------- | --- | --- | ------------ | --- | --- |
| erocS MQI 30 |     |     |              |     |     | 30        |     |     |              |     |     |
|              |     |     | 20           |     |     |           |     |     | 24           |     |     |
| 20           |     |     |              |     |     | 20        |     |     |              |     |     |
|              |     |     | 10           |     |     |           |     |     | 16           |     |     |
10
|     |     |     |     |     |     | 10  |     |     | 8   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | 0   |     | 0   |     |     |     |     |     |     |     |     |
|     |     |     | 1e7 |     | 1e7 | 0   |     | 1e7 | 0   |     | 1e7 |
10
|     | 0 1 2 | 3 4 | 5   | 0 1 2 3 | 4 5 | 0   | 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 |
| --- | ----- | --- | --- | ------- | --- | --- | ----- | --- | --- | ------- | --- |
Environment Steps Environment Steps Environment Steps Environment Steps
Figure13: MuJoCoPlaygroundHumanoidper-taskresults. Single-taskIQMlearningcurvesfor
| themaincomparison. |     |     | Shadedregionsshow95%bootstrapconfidenceintervals. |     |     |     |     |     |     |     |     |
| ------------------ | --- | --- | ------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
G.3 ManiSkill3Per-TaskResults
Theper-taskresultsinFig.14supportsimilaraggregateperformanceofAMDP,DIME,andREPPO.
Allthreemethodsexhibitbettersample-efficiencyincomparisontoallothermethodsonmostof
the reported tasks, including LiftPegUpright, PegInsertionSide, PlaceSphere, PokeCube,
RollBall,andStackCube.
|     |                  |     | AMDP(Ours) |                    | DIME  |     | DPPO      |     | FPO |              |     |
| --- | ---------------- | --- | ---------- | ------------------ | ----- | --- | --------- | --- | --- | ------------ | --- |
|     |                  |     | PPO        |                    | REPPO |     | SPO       |     |     |              |     |
|     | Lift Peg Upright |     |            | Peg Insertion Side |       |     | Pick Cube |     |     | Place Sphere |     |
40
| erocS MQI 40 |     |     | erocS MQI 80 |     |     | erocS MQI |     |     | erocS MQI 40 |     |     |
| ------------ | --- | --- | ------------ | --- | --- | --------- | --- | --- | ------------ | --- | --- |
30
| 30  |       |     | 60    |         |     |     |     |     | 30  |       |     |
| --- | ----- | --- | ----- | ------- | --- | --- | --- | --- | --- | ----- | --- |
| 20  |       |     | 40    |         |     | 20  |     |     | 20  |       |     |
| 10  |       |     | 20    |         |     | 10  |     |     | 10  |       |     |
|     | 0     |     | 1e7 0 |         | 1e7 | 0   |     | 1e7 | 0   |       | 1e7 |
|     | 0 1 2 | 3 4 | 5     | 0 1 2 3 | 4 5 | 0 1 | 2 3 | 4 5 | 0   | 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|     | Poke Cube |     |     | Pull Cube |     |     |     |     |     | Push T |     |
| --- | --------- | --- | --- | --------- | --- | --- | --- | --- | --- | ------ | --- |
Pull Cube Tool
| 40        |       |     | 40        |         |     |           |       |     | 80        |       |     |
| --------- | ----- | --- | --------- | ------- | --- | --------- | ----- | --- | --------- | ----- | --- |
| erocS MQI |       |     | erocS MQI |         |     | erocS MQI |       |     | erocS MQI |       |     |
| 30        |       |     | 30        |         |     | 150       |       |     | 60        |       |     |
| 20        |       |     | 20        |         |     | 100       |       |     | 40        |       |     |
| 10        |       |     | 10        |         |     | 50        |       |     | 20        |       |     |
|           | 0     |     | 1e7 0     |         | 1e7 | 0         |       | 1e7 | 0         |       | 1e7 |
|           | 0 1 2 | 3 4 | 5         | 0 1 2 3 | 4 5 | 0         | 1 2 3 | 4 5 | 0         | 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|           | Roll Ball         |     |           | Stack Cube        |     |     |     |     |     |     |     |
| --------- | ----------------- | --- | --------- | ----------------- | --- | --- | --- | --- | --- | --- | --- |
| 20        |                   |     | 40        |                   |     |     |     |     |     |     |     |
| erocS MQI |                   |     | erocS MQI |                   |     |     |     |     |     |     |     |
| 15        |                   |     | 30        |                   |     |     |     |     |     |     |     |
| 10        |                   |     | 20        |                   |     |     |     |     |     |     |     |
|           | 5                 |     | 10        |                   |     |     |     |     |     |     |     |
|           | 0                 |     | 1e7 0     |                   | 1e7 |     |     |     |     |     |     |
|           | 0 1 2             | 3 4 | 5         | 0 1 2 3           | 4 5 |     |     |     |     |     |     |
|           | Environment Steps |     |           | Environment Steps |     |     |     |     |     |     |     |
Figure14: ManiSkill3per-taskresults. Single-taskIQMlearningcurvesforthemaincomparison.
Shadedregionsshow95%bootstrapconfidenceintervals.
45

G.4 HumanoidBenchPer-TaskResults
Figure15showthatAMDPclearlyoutperformsallbaselinesonseveralchallengingtasks,including
balance-simple, balance-hard, cabinet, cube, push, stair and window. These tasks combine high-
dimensional control space of the humanoid embodiment with demanding balance, long-horizon
reasoning, and in many cases, contact-rich manipulation. These results suggest that AMDP’s
expressive policy representation is particularly beneficial for complex whole-body control and
contact-richmanipulation.
46

|     |     |     | AMDP(Ours) |     | DIME  |     | DPPO |     | FPO |     |     |
| --- | --- | --- | ---------- | --- | ----- | --- | ---- | --- | --- | --- | --- |
|     |     |     | PPO        |     | REPPO |     | SPO  |     |     |     |     |
H1hand Balance Hard H1hand Balance Simple H1hand Basketball H1hand Bookshelf Hard
|     | 600 |     |     |     |     | 240 |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
800
| erocS MQI |     |     | erocS MQI |     |     | erocS MQI 180 |     |     | erocS MQI 600 |     |     |
| --------- | --- | --- | --------- | --- | --- | ------------- | --- | --- | ------------- | --- | --- |
|           | 450 |     | 600       |     |     |               |     |     |               |     |     |
400
|     | 300     |     | 400 |         |     | 120 |       |     |     |         |     |
| --- | ------- | --- | --- | ------- | --- | --- | ----- | --- | --- | ------- | --- |
|     | 150     |     | 200 |         |     | 60  |       |     | 200 |         |     |
|     | 0       | 1e7 |     | 0       | 1e7 | 0   |       | 1e7 |     | 0       | 1e7 |
|     | 0 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 | 0   | 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
| H1hand Bookshelf Simple |     |     |     | H1hand Cabinet |     |     |     |     |     | H1hand Cube |     |
| ----------------------- | --- | --- | --- | -------------- | --- | --- | --- | --- | --- | ----------- | --- |
H1hand Crawl
|               |     |     |               |     |     | 1000      |     |     | 200       |     |     |
| ------------- | --- | --- | ------------- | --- | --- | --------- | --- | --- | --------- | --- | --- |
| erocS MQI 800 |     |     | erocS MQI 300 |     |     | erocS MQI |     |     | erocS MQI |     |     |
|               |     |     |               |     |     | 750       |     |     | 150       |     |     |
600
|     |     |     | 200 |     |     | 500 |     |     | 100 |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
400
|     |     |     | 100 |     |     | 250 |     |     | 50  |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
200
|     |         | 1e7 |     | 0       | 1e7 |     |       |     |     | 0       | 1e7 |
| --- | ------- | --- | --- | ------- | --- | --- | ----- | --- | --- | ------- | --- |
|     | 0       |     |     |         |     | 0   |       |     | 1e7 |         |     |
|     | 0 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 | 0   | 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
H1hand Door H1hand Hurdle H1hand Insert Normal H1hand Insert Small
| 320       |     |     |           |     |     | 240       |     |     | 200       |     |     |
| --------- | --- | --- | --------- | --- | --- | --------- | --- | --- | --------- | --- | --- |
| erocS MQI |     |     | erocS MQI |     |     | erocS MQI |     |     | erocS MQI |     |     |
| 240       |     |     | 600       |     |     | 180       |     |     | 150       |     |     |
| 160       |     |     | 400       |     |     | 120       |     |     |           |     |     |
100
200
|     | 80      |     |     |         |     | 60  |       |     | 50  |         |     |
| --- | ------- | --- | --- | ------- | --- | --- | ----- | --- | --- | ------- | --- |
|     | 0       | 1e7 |     | 0       | 1e7 | 0   |       | 1e7 |     | 0       | 1e7 |
|     | 0 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 | 0   | 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|               | H1hand Maze |     |     |                |     |      | H1hand Pole |     |               | H1hand Powerlift |     |
| ------------- | ----------- | --- | --- | -------------- | --- | ---- | ----------- | --- | ------------- | ---------------- | --- |
|               |             |     |     | H1hand Package |     | 1000 |             |     |               |                  |     |
| erocS MQI 320 |             |     |     |                |     |      |             |     | erocS MQI 320 |                  |     |
erocS MQI
| 240 |         |     | erocS MQI | 7000    |     | 750 |       |     | 240 |         |     |
| --- | ------- | --- | --------- | ------- | --- | --- | ----- | --- | --- | ------- | --- |
| 160 |         |     |           | 8000    |     | 500 |       |     | 160 |         |     |
|     | 80      |     |           | 9000    |     | 250 |       |     | 80  |         |     |
|     | 0       | 1e7 | 10000     |         | 1e7 | 0   |       |     | 1e7 | 0       | 1e7 |
|     | 0 1 2 3 | 4 5 |           |         |     | 0   | 1 2 3 | 4 5 |     | 0 1 2 3 | 4 5 |
|     |         |     |           | 0 1 2 3 | 4 5 |     |       |     |     |         |     |
Environment Steps Environment Steps Environment Steps Environment Steps
|     |     |     |     | H1hand Reach |     | H1hand Room |     |     |     | H1hand Run |     |
| --- | --- | --- | --- | ------------ | --- | ----------- | --- | --- | --- | ---------- | --- |
H1hand Push
0
| erocS MQI |       |       | erocS MQI |         |     | erocS MQI 150 |       |     | erocS MQI 750 |         |     |
| --------- | ----- | ----- | --------- | ------- | --- | ------------- | ----- | --- | ------------- | ------- | --- |
|           | 100   |       | 6000      |         |     |               |       |     |               |         |     |
|           | 200   |       | 4000      |         |     | 100           |       |     | 500           |         |     |
|           | 300   |       | 2000      |         |     | 50            |       |     | 250           |         |     |
|           | 400   |       | 1e7       | 0       | 1e7 | 0             |       | 1e7 |               | 0       | 1e7 |
|           | 0 1 2 | 3 4 5 |           | 0 1 2 3 | 4 5 | 0             | 1 2 3 | 4 5 |               | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
|     | H1hand Sit Hard |     |     |     |     | H1hand Slide |     |     |     | H1hand Spoon |     |
| --- | --------------- | --- | --- | --- | --- | ------------ | --- | --- | --- | ------------ | --- |
H1hand Sit Simple
| 800       |     |     | 1000      |     |     |           |     |     | 400       |     |     |
| --------- | --- | --- | --------- | --- | --- | --------- | --- | --- | --------- | --- | --- |
| erocS MQI |     |     | erocS MQI |     |     | erocS MQI |     |     | erocS MQI |     |     |
| 600       |     |     | 750       |     |     | 750       |     |     | 300       |     |     |
|           |     |     | 500       |     |     | 500       |     |     | 200       |     |     |
400
|     |                   |     |     |         |     | 250               |       |     | 100 |                   |     |
| --- | ----------------- | --- | --- | ------- | --- | ----------------- | ----- | --- | --- | ----------------- | --- |
| 200 |                   |     | 250 |         |     |                   |       |     |     |                   |     |
|     | 0                 | 1e7 |     | 0       | 1e7 | 0                 |       | 1e7 |     | 0                 | 1e7 |
|     | 0 1 2 3           | 4 5 |     | 0 1 2 3 | 4 5 | 0                 | 1 2 3 | 4 5 |     | 0 1 2 3           | 4 5 |
|     | Environment Steps |     |     |         |     | Environment Steps |       |     |     | Environment Steps |     |
Environment Steps
|     | H1hand Stair |     |      | H1hand Stand |     |      | H1hand Truck |     |      | H1hand Walk |     |
| --- | ------------ | --- | ---- | ------------ | --- | ---- | ------------ | --- | ---- | ----------- | --- |
|     |              |     | 1000 |              |     | 1600 |              |     | 1000 |             |     |
erocS MQI 800
|     |         |     | erocS MQI |         |     | erocS MQI |       |     | erocS MQI |         |     |
| --- | ------- | --- | --------- | ------- | --- | --------- | ----- | --- | --------- | ------- | --- |
| 600 |         |     | 750       |         |     | 1200      |       |     | 750       |         |     |
| 400 |         |     | 500       |         |     | 800       |       |     | 500       |         |     |
| 200 |         |     | 250       |         |     | 400       |       |     | 250       |         |     |
|     | 0       | 1e7 |           | 0       | 1e7 | 0         |       |     | 1e7       | 0       | 1e7 |
|     | 0 1 2 3 | 4 5 |           | 0 1 2 3 | 4 5 | 0         | 1 2 3 | 4 5 |           | 0 1 2 3 | 4 5 |
Environment Steps Environment Steps Environment Steps Environment Steps
H1hand Window
erocS MQI 600
400
200
|     | 0       | 1e7 |     |     |     |     |     |     |     |     |     |
| --- | ------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|     | 0 1 2 3 | 4 5 |     |     |     |     |     |     |     |     |     |
Environment Steps
Figure 15: HumanoidBench per-task results. Single-task IQM learning curves for the main
| comparison. | Shadedregionsshow95%bootstrapconfidenceintervals. |     |     |     |     |     |     |     |     |     |     |
| ----------- | ------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
47

G.5 Off-PolicyDMCPer-TaskResults
TheindividualcurvesinFig.16indicatethatAMDPandDIMEarethestrongestmethodsacrossall
off-policymethods,whereAMDPconsistentlymatchingDIME’sperformanceacrossthedogand
humanoidtasks. TheseresultsdemonstratethatAMDP’sadjoint-matchingobjectiveiscompetitive
withDIME’sreverse-KLobjectiveintheoff-policysetting.
|           |         |     | AMDP(Ours) | DIME    |               | Consistency-AC |     |           |     |
| --------- | ------- | --- | ---------- | ------- | ------------- | -------------- | --- | --------- | --- |
|           |         |     | QSM        | Diff-QL |               |                |     |           |     |
|           | Dog Run |     |            |         |               | Dog Trot       |     |           |     |
|           |         |     | Dog Stand  |         |               |                |     | Dog Walk  |     |
|           |         |     | 1000       |         |               |                |     | 1000      |     |
| erocS MQI | 600     |     | erocS MQI  |         | erocS MQI 800 |                |     | erocS MQI |     |
|           |         |     | 750        |         | 600           |                |     | 750       |     |
400
|     |                    |     | 500                |     | 400                |     |     | 500                |     |
| --- | ------------------ | --- | ------------------ | --- | ------------------ | --- | --- | ------------------ | --- |
|     | 200                |     | 250                |     | 200                |     |     | 250                |     |
|     | 0                  | 1e6 | 0                  | 1e6 | 0                  |     | 1e6 | 0                  | 1e6 |
|     | 0.00.20.40.60.81.0 |     |                    |     | 0.00.20.40.60.81.0 |     |     |                    |     |
|     |                    |     | 0.00.20.40.60.81.0 |     |                    |     |     | 0.00.20.40.60.81.0 |     |
Environment Steps Environment Steps Environment Steps Environment Steps
|           | Humanoid Run       |     | Humanoid Stand     |     | Humanoid Walk      |     |     |     |     |
| --------- | ------------------ | --- | ------------------ | --- | ------------------ | --- | --- | --- | --- |
|           | 320                |     |                    |     | 800                |     |     |     |     |
| erocS MQI |                    |     | erocS MQI          |     | erocS MQI          |     |     |     |     |
|           | 240                |     | 750                |     | 600                |     |     |     |     |
|           | 160                |     | 500                |     | 400                |     |     |     |     |
|           | 80                 |     | 250                |     | 200                |     |     |     |     |
|           | 0                  | 1e6 | 0                  | 1e6 | 0                  |     | 1e6 |     |     |
|           | 0.00.20.40.60.81.0 |     | 0.00.20.40.60.81.0 |     | 0.00.20.40.60.81.0 |     |     |     |     |
|           | Environment Steps  |     | Environment Steps  |     | Environment Steps  |     |     |     |     |
Figure16: Off-policyper-taskperformancecomparison. Single-taskIQMlearningcurvesforthe
| off-policycomparison. |     | Shadedregionsindicateuncertaintyestimatesacrossseeds. |     |     |     |     |     |     |     |
| --------------------- | --- | ----------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
48
