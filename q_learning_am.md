PublishedasaconferencepaperatICLR2026
| Q-LEARNING |     |     |     | ADJOINT |     | MATCHING |     |     |     |     |
| ---------- | --- | --- | --- | ------- | --- | -------- | --- | --- | --- | --- |
WITH
| QiyangLi          |     |     |     |     | SergeyLevine          |     |     |     |     |     |
| ----------------- | --- | --- | --- | --- | --------------------- | --- | --- | --- | --- | --- |
| UCBerkeley        |     |     |     |     | UCBerkeley            |     |     |     |     |     |
| qcli@berkeley.edu |     |     |     |     | svlevine@berkeley.edu |     |     |     |     |     |
ABSTRACT
WeproposeQ-learningwithAdjointMatching(QAM),anovelTD-basedreinforce-
mentlearning(RL)algorithmthattacklesalong-standingchallengeincontinuous-
6202 yaM 81  ]GL.sc[  4v43241.1062:viXra
actionRL:efficientoptimizationofanexpressivediffusionorflow-matchingpolicy
|     | withrespecttoaparameterizedQ-function. |     |     |     |     | Effectiveoptimizationrequiresexploit- |     |     |     |     |
| --- | -------------------------------------- | --- | --- | --- | --- | ------------------------------------- | --- | --- | --- | --- |
ingthefirst-orderinformationofthecritic,butitischallengingtodosoforflow
ordiffusionpoliciesbecausedirectgradient-basedoptimizationviabackpropaga-
|     | tionthroughtheirmulti-stepdenoisingprocessisnumericallyunstable. |     |     |     |     |     |     |     | Existing |     |
| --- | ---------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | -------- | --- |
methodsworkaroundthiseitherbyonlyusingthevalueanddiscardingthegradi-
entinformation,orbyrelyingonapproximationsthatsacrificepolicyexpressivity
|     | orbiasthelearnedpolicy. |     |     | QAMsidestepsbothofthesechallengesbyleveraging |     |     |     |     |     |     |
| --- | ----------------------- | --- | --- | --------------------------------------------- | --- | --- | --- | --- | --- | --- |
adjointmatching,arecentlyproposedtechniqueingenerativemodeling,which
transformsthecritic’sactiongradienttoformastep-wiseobjectivefunctionthatis
freefromunstablebackpropagation,whileprovidinganunbiased,expressivepol-
|     | icyattheoptimum. |     | Combinedwithtemporal-differencebackupforcriticlearning, |     |     |     |     |     |     |     |
| --- | ---------------- | --- | ------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- |
QAMconsistentlyoutperformspriorapproachesonhard,sparserewardtasksin
|     | bothofflineandoffline-to-onlineRL.Code: |     |     |     |     | github.com/ColinQiyangLi/qam |     |     |     |     |
| --- | --------------------------------------- | --- | --- | --- | --- | ---------------------------- | --- | --- | --- | --- |
1 INTRODUCTION
|     | Noises |     |     | Actions |     |     |     | Offline RL (50 tasks) |     |     |
| --- | ------ | --- | --- | ------- | --- | --- | --- | --------------------- | --- | --- |
denoising
|                  |       |     |     |     |     |     | QAM-E     |     |     | 46  |
| ---------------- | ----- | --- | --- | --- | --- | --- | --------- | --- | --- | --- |
| Behavior         |       |     |     |     | a   |     |           |     |     | 45  |
|                  |       |     |     |     | β   |     | QAM-F     |     |     |     |
| Fl o w  Po li cy |       | v   |     | v   |     |     | Q A M     |     |     | 44  |
|                  |       | β   | v β | β   |     |     | ReB R A C |     |     | 4 0 |
| π ( ⋅ ∣ s        | ) z∼𝒩 |     |     |     |     |     |           |     |     |     |
| β                |       |     |     |     |     |     | Q S M     |     |     | 3 9 |
|                  |       |     |     |     |     |     | DSRL      |     |     | 38  |
37
|             |     |     |     | a      |           |               | CGQL-L   |     |     |     |
| ----------- | --- | --- | --- | ------ | --------- | ------------- | -------- | --- | --- | --- |
|             |     |     |     | Q(s,a) |           |               | DAC      |     |     | 36  |
|             |     |     |     |        |           |               | FQL      |     |     | 36  |
|             |     |     |     |        |           |               | BAM      |     |     | 35  |
|             |     |     |     |        | C         | r i tic ’s    | CGQ L -M |     |     | 3 5 |
| Fine-tuned  |     |     |     | v      | Actio n   |   G ra d ient | IF Q L   |     |     | 3 4 |
| Flow Policy |     |     |     | β      |           |               |          |     |     |     |
|             |     |     | v   |        | ∇a Q(s,a) |               | FEdit    |     | 33  |     |
| π           | s)  |     | β   |        |           |               | C G Q L  |     | 30  |     |
| θ(⋅ ∣       |     | v   |     |        |           |               |          |     |     |     |
|             |     | β   | L   | (θ)    |           |               | F B RA C | 11  |     |     |
|             | z∼𝒩 |     | QAM |        |           |               | FAWAC    | 8   |     |     |
Fine-tune via
|     |     |     | Adjoint Matching |     |     |     | 0   | 10 20 | 30  | 40 50 |
| --- | --- | --- | ---------------- | --- | --- | --- | --- | ----- | --- | ----- |
Aggregated Score
Figure1: QAM:Q-learningwithAdjointMatching. Left: QAMusesadjointmatching(Domingo-
Enrichetal.,2025)thatleveragesthecritic’sactiongradientdirectlytofine-tuneaflowpolicytowards
theoptimalbehavior-constrainedpolicy: π (·|s)∝π (·|s)eQ(s,·). Right: Aggregatedscorefor
|     |     |     |     |     | θ   | β   |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
offlineRLon50OGBench(Parketal.,2025a)tasks.
A long-standing tension in continuous-action reinforcement learning (RL) especially in the
offline/offline-to-onlinesetting,isbetweenpolicyexpressivityandoptimizationtractabilitywithre-
specttoacritic(i.e.,Q(s,a)). Simplepolicies,suchassingle-stepGaussianpolicies,areeasyto
train,sincetheycandirectlyleveragethecritic’sactiongradient(i.e.,∇ Q(s,a))viathereparameter-
a
izationtrick(Haarnojaetal.,2018). Thisoptimizationtractability,however,oftencomesatthecost
ofexpressivity. Someofthemostexpressivepolicyclassestoday,suchasflowordiffusionpolicies,
generateactionsthroughamulti-stepdenoisingprocess. Whilethisallowsthemtorepresentcomplex,
1

PublishedasaconferencepaperatICLR2026
multi-modalactiondistributions,leveragingtheactiongradientrequiresbackpropagationthroughthe
entiredenoisingprocess,whichoftenleadstoinstability(Parketal.,2025c). Priorworkhasthere-
foreresortedtoeither(1)discardingthecritic’sactiongradiententirelyandonlyusingitsvalue(Ren
etal.,2025;Zhangetal.,2025;McAllisteretal.,2025),or(2)distillingexpressive,multi-stepflow
policiesintoone-stepnoise-conditionedapproximations(Parketal.,2025c). Theformersacrifices
learningefficiencyandoftenunder-performsmethodsthatusethecritic’sactiongradient(Parketal.,
2024;2025c),whilethelattercompromisesexpressivity. Thisraisesaquestion: canwesomehow
keepthefullexpressivityofflowpolicieswhileincorporatingthecritic’sactiongradientdirectlyinto
thedenoisingprocesswithoutbackpropagationinstability?
One might be tempted to directly apply the critic’s action gradient to intermediate noisy actions
withinthedenoisingprocess,asindiffusionclassifierguidance(withthecriticfunctionbeingthe
classifier) (Dhariwal & Nichol, 2021). Intuitively, this blends two generative processes together:
onethatgeneratesabehavioractiondistribution,andanotherthathill-climbsthecritictomaximize
actionvalue. Whilethisapproachbypassesthebackpropagationinstabilityandretainsfullpolicy
expressivity,itreliesontheassumptionthatthecritic’sgradientatanoisyactionisagoodproxyfor
itsgradientatthecorrespondingdenoisedaction. Inpractice,thisassumptionoftenbreaksdown:
when the offline dataset has limited action coverage, the critic is well-trained only on a narrow
distributionofnoiselessactions,renderingitsgradientsunreliableforintermediatenoisyactionsthat
areoutofdistribution.
WeproposeQ-learningwithAdjointMatching(QAM),anewRLalgorithmthatappliesadjoint
matching(Domingo-Enrichetal.,2025), arecentlydevelopedtechniqueingenerativemodeling,
to policy optimization. QAM leverages the critic’s action gradient for training flow policies to
maximizereturnssubjecttoapriorconstraint(e.g.,behaviorconstraint)(Figure1). Ingeneral,sucha
constrainedoptimizationproblemonaflowmodelcanbeformulatedasastochasticoptimalcontrol
(SOC)objective, whichcanbesolvedbyusingthecontinuousadjointmethod(Pontryaginetal.,
1962). However,thisstandardformulationhasthesamelosslandscapeasdirectlybackpropagating
through the SOC objective, causing instability. Instead, we leverage a modified objective from
Domingo-Enrichetal.(2025)thatadmitsthesameoptimalsolution,butdoesnotsufferfromthe
instabilitychallenge. Atahighlevel,thecritic’sgradientatnoiselessactionsisdirectlytransformed
byaflowmodelconstructedfromtheprior,independentfromthepossiblyill-conditionedflowmodel
thatisbeingoptimized,toconstructunbiasedgradientestimatesforoptimizingthestate-conditioned
velocityfieldatintermediatedenoisingsteps. Thisallowstheflowpolicy’svelocityfieldtoalign
directlywiththeoptimalstate-conditionedvelocityfieldimpliedbythecriticandtheprior,without
directandpotentiallyunstablebackpropagation,whilepreservingthefullexpressivityofmulti-step
flowmodels. Bycombiningthispolicyextractionprocedurewithastandardtemporal-difference
(TD)backupforcriticlearning,QAMenablestheflowpolicytoefficientlyconvergetotheoptimal
policysubjecttothepriorconstraint. Incontrast,approximationmethodsthatrelyonthecritic’s
gradientsatnoisyintermediateactionslacksuchconvergenceguarantees.
OurmaincontributionisanewTD-basedRLalgorithmthatleveragesadjointmatchingtoperform
policyextractioneffectivelyonacritic. UnlikepriorQ-learningmethodswithflow-matchingthat
rely on approximations or throw away the action gradient of the critic altogether, our algorithm
directlyusesthegradienttoformanobjectivethatatconvergencerecoverstheoptimalbehavior-
regularizedpolicy.Weconductacomprehensiveempiricalstudycomparingpolicyextractionmethods
forflow/diffusionpolicies,includingrecentapproachesandnovelbaselines,andshowthatQAM
consistentlyachievesstrongperformanceacrossbothofflineRLandoffline-to-onlineRLbenchmarks.
2 RELATED WORK
RLwithdiffusionandflowpolicies. Diffusionandflowpolicieshavebeenexploredinbothpolicy
gradientmethods(Renetal.,2025)andactor-criticmethods(Fangetal.,2025b;Kangetal.,2023;
Chenetal.,2024c;a;Luetal.,2023b;Dingetal.,2024b;Wangetal.,2023;Heetal.,2023;Ding&
Jin,2024;Adaetal.,2024;Zhangetal.,2024;Hansen-Estruchetal.,2023). Thekeychallengeof
leveragingdiffusion/flowpoliciesinTD-basedRLmethodsistooptimizethesepoliciesagainstthe
criticfunction(i.e.,Q(s,a)). Priorworkcanbelargelyputintothreecategoriesbasedonhowthe
valuefunctionisused:
(1)Post-processingapproachesrefinetheactiondistributionfromabasediffusion/flowpolicywith
rejectionsamplingbasedonthecriticvalue(Hansen-Estruchetal.,2023;Marketal.,2025;Lietal.,
2

PublishedasaconferencepaperatICLR2026
2025;Dongetal.,2025),orusingadditionalgradientstepstohillclimbthecritic(Marketal.,2025)
(i.e.,a ←a +∇ Q(s,a)). Theseapproachesoftenreliablyimprovethequalityofextractedpolicy
t t a
butattheexpenseofadditionalcomputationduringevaluationoreventraining(i.e.,rejectionsampling
forvaluebackuptarget(Lietal.,2025;Dongetal.,2025)). Alternatively,onemaytrainaresidual
policythatmodifiesabasebehaviorpolicyineitherthenoisespace(Singhetal.,2021;Wagenmaker
etal.,2025)orintheactionspacedirectly(Yuanetal.,2025;Ankileetal.,2025a;b;Dongetal.,2025).
(2) Backprop-based approaches perform direct backpropagation through both the critic and the
policy(Wangetal.,2023;Heetal.,2023;Ding&Jin,2023;Zhangetal.,2024;Parketal.,2025c;
Espinosa-Diceetal.,2025;Chenetal.,2025). Whilethisisthemoststraightforwardimplementation,
itrequiresbackpropagationthroughthediffusion/flowpolicy’sdenoisingprocesswhichhasbeen
observedtobeunstable(Parketal.,2025c),orinsteadlearnsadistilledpolicy(Ding&Jin,2023;
Chenetal.,2024b;Parketal.,2025c;Espinosa-Diceetal.,2025;Chenetal.,2025),attheexpense
ofpolicyexpressivity.
(3)Intermediatefine-tuningapproaches,whichourmethodalsobelongsto,mitigatetheneedforthe
stability/expressivitytrade-offinbackprop-basedapproachesbyleveragingthecritictoconstructan
objectivethatprovidesdirectstep-wisesupervisiontotheintermediatedenoisingprocess(Psenka
etal.,2024a;Fangetal.,2025b;Dingetal.,2024a;Lietal.,2024b;Fransetal.,2025;Zhangetal.,
2025; Ma et al., 2025; Koirala & Fleming, 2025). While these approaches remove the need for
backpropagationthroughthedenoisingprocesscompletely,thechallengeliesincarefullycraftingthe
step-wiseobjectivethatdoesnotintroduceadditionalbiasesandlearninginstability. Comparedto
priormethodsthateitherrelyonapproximations(Luetal.,2023a;Fangetal.,2025b)thatdonot
providetheoreticalguarantees(seemorediscussionsinSectionC)ordirectlythrowawaythecritic’s
actiongradient(anduseitsvalueinstead)(Dingetal.,2024a;Zhangetal.,2025;Maetal.,2025;
Koirala&Fleming,2025),weleverageadjointmatching(Domingo-Enrichetal.,2025)whichallows
ustousethecritic’sactiongradientdirectlytoconstructadirectstep-wiseobjectiveforourflow
policythatrecoverstheoptimalpriorregularizedpolicyattheoptimumoftheobjective.
Offline-to-onlinereinforcementlearningmethodsfocusonleveragingofflineRLtofirstpre-train
on an offline dataset, and then use the pretrained policy and value function(s) as initialization to
accelerate online RL (Xie et al., 2021; Song et al., 2023; Lee et al., 2022; Agarwal et al., 2022;
Zhang et al., 2023; Zheng et al., 2023; Ball et al., 2023; Nakamoto et al., 2024; Li et al., 2024a;
Wilcoxsonetal.,2025;Zhouetal.,2025). Whileitispossibletoskiptheofflinepre-trainingphase
altogetheranduseonlineRLmethodsdirectlybytreatingtheofflinedatasetasadditionaloff-policy
datathatispre-loadedintothereplaybuffer(Leeetal.,2022;Songetal.,2023;Balletal.,2023),
thesemethodsoftenunder-performthemethodsthatleverageexplicitofflinepre-training,especially
onmorechallengingtasks(Nakamotoetal.,2024;Parketal.,2025c). Ourmethodalsooperatesin
thisregimewherewefirstperformofflineRLpre-trainingandthenperformonlinefine-tuningfrom
theofflinepre-trainedinitialization. Inaddition,wefollowacommondesigninpriorworkwhere
thesameofflineRLobjectiveisusedforbothofflinepre-trainingandonlinefine-tuning(Kostrikov
et al., 2022; Fujimoto & Gu, 2021; Tarasov et al., 2023; Park et al., 2025c). While we focus on
evaluatingourmethodintheoffline-to-onlineRLsetting,theideaofusingadjointmatchingtotrain
anexpressiveflowpolicycanbeappliedtoothersettingssuchasonlineRL.
Foradditionalrelatedworkondiffusionandflow-matchingwithguidance,seeSectionC.
3 PRELIMINARIES
Reinforcement learning and problem setup. We consider a Markov Decision Process (MDP),
M = (S,A,P,γ,R,µ), where S is the state space, A = RA (A ∈ Z+) is the action space,
P :S×A→∆ isthetransitionfunction,γ ∈[0,1)isthediscountfactor,R:S×RA →Risthe
S
rewardfunction,andµ∈∆ istheinitialstatedistribution. WehaveaccesstoadatasetDconsisting
A
ofasetoftransitionsD ={(s ,a ,s′,r )}|D|,wheres′ ∼P(·|s,a)andr =R(s,a).Ourfirstgoal
i i i i i=1
(offlineRL)istolearnapolicyπ :S →∆ fromDthatmaximizesitsexpecteddiscountedreturn,
θ A
(cid:34) ∞ (cid:35)
(cid:88)
U =E γkR(s ,a ) . (1)
π s0∼µ,sk+1∼P(·|sk,ak),ak∼π(·|sk) k k
k=0
Thesecondgoal(offline-to-onlineRL)istofine-tunetheofflinepre-trainedpolicyπ bycontinuously
θ
interactingwiththeMDPthroughtrajectoryepisodeswithatask/environmentdependentmaximum
3

PublishedasaconferencepaperatICLR2026
episodelengthofH (i.e.,themaximumnumberoftimestepsbeforetheagentisresettoµ). The
centralchallengeofoffline-to-onlineRListomaximallyleveragethebehaviorpriorinDtolearnas
sample-efficiently(highreturnwithfewenvironmentinteractions)aspossibleonline.
Flow-matchinggenerativemodel. Aflowmodelusesatime-variantvelocityfieldv :Rd×[0,1]→
Rdtoestimatethemarginaldistributionofadenoisingprocessfromnoise,X =N(0,I ),todata,
0 d
X =D,ateachintermediatetimet∈[0,1]:
1
X =(1−t)X +tX . (2)
t 0 1
Inparticular,theflowmodelapproximatestheintermediateX viaanordinarydifferentialequation
t
(ODE)startingfromthenoise: X =N:
0
dXˆ =f(Xˆ ,t)dt. (3)
t t
Flowmodelsaretypicallytrainedwithaflowmatchingobjective(Liuetal.,2023):
L (θ)=E (cid:2) ∥f ((1−t)x +tx ,t)−x +x ∥2(cid:3) , (4)
FM t∼U[0,1],x0∼N,x1∼D θ 0 1 1 0 2
whereanyoptimalvelocityfield,v ,resultsinXˆ whereitsmarginaldistributionp (x )exactly
θ⋆ t f t
recovers the marginal distribution of the original denoising process X , p (x ), for each t ∈
t D t
[0,1](Lipmanetal.,2024). Furthermore,onemayusetheFokker-Planckequationstoconstructa
familyofstochasticdifferentialequations(SDE)thatadmitthesamemarginalsaswell:
(cid:18) σ2t (cid:16) (cid:17)(cid:19)
dXˆ = f(Xˆ ,t)+ t f(Xˆ ,t)+X /t dt+σ dB (5)
t t 2(1−t) t t t t
withB beingaBrownianmotionandσ >0beinganynoiseschedule.
t t
Adjoint matching is a technique developed by Domingo-Enrich et al. (2025) with the goal of
modifyingabaseflow-matchinggenerativemodelf suchthattheresultingflowmodelf generates
β θ
thefollowingtiltdistribution:
p (X )∝p (X )eQ(X1) (6)
θ 1 β 1
where p is the tilt distribution induced by f and p is the base distribution induced by f , and
θ θ β β
Q:Rd →Risanyvaluefunctionthatup-weightsordown-weightstheprobabilityofeachexample
inthedomainRd. Domingo-Enrichetal.(2025)usesamarginal-preservingSDEwitha‘memory-
(cid:112)
less’noiseschedule(i.e.,X andX areindependent),σ = 2(1−t)/t:1
0 1 t
(cid:112)
dX =(2f(X ,t)−X /t)dt+ 2(1−t)/tdB , (7)
t t t t
wheretheminimizerofthefollowingstochasticoptimalcontrolequation(withX samplingfromthe
t
jointdistributiondefinedbytheSDEinEquation(7)),
(cid:20)(cid:90) 1(cid:18)
2
(cid:19) (cid:21)
L(θ)=E ∥f (X ,t)−f (X ,t)∥2 dt−Q(X ) (8)
X={Xt}t σ2 θ t β t 2 1
0 t
givesthecorrectmarginaltiltdistributionforX (Domingo-Enrichetal.,2024):
1
p(X )∝p (X )eQ(X1). (9)
1 β 1
LettheadjointstatebethegradientofthetiltfunctionappliedatthedenoisedX :
1
(cid:20)(cid:90) 1(cid:18)
2
(cid:19) (cid:21)
g(X,t)=∇ ∥f (X ,t′)−f (X ,t′)∥2 dt′−Q(X ) , (10)
Xt σ2 θ t′ β t′ 2 1
t t′
whereX ={X } istherandomvariablethatrepresentstheSDEtrajectory,andgsatisfies
t t
dg(X,t) 2
=−∇ [2f (X ,t)−X /t]g(X,t)− ∇ ∥f (X ,t)−f (X ,t)∥2, (11)
dt Xt θ t t σ2 Xt θ t β t 2
t
1Theadjoint-matchingpaper(Domingo-Enrichetal.,2025)usesamoregeneralframeworkwithX =
t
(cid:112)
β X +α X .Forsimplicity,weassumethespecialcasewhereα =t,β =1−t,andσ = 2(1−t)/t.
t 0 t 1 t t t
4

PublishedasaconferencepaperatICLR2026
withtheboundaryconditiong(X,t = 1) = −∇ Q(X ). Wecancomputetheadjointstatesby
X1 1
stepping through the reverse ODE (which can be efficiently computed with the vector-Jacobian
product(VJP)inmostmoderndeeplearningframeworks). Then,itcanbeshownthatthestochastic
optimalcontrollossinEquation(8)isequivalenttothe‘basic’adjointmatchingobjectivebelow:
|     |       |       |     | (cid:20)(cid:90) 1 |         |               |            | (cid:21) |      |
| --- | ----- | ----- | --- | ------------------ | ------- | ------------- | ---------- | -------- | ---- |
|     |       | (θ)=E |     |                    |         |               | g(X,t)∥2dt |          |      |
|     | L BAM |       | X   | ∥2(f θ (X          | t ,t)−f | β (X t ,t))/σ | t +σ t     | .        | (12) |
2
0
The optimal f coincides with the optimal solution in the original SOC equation (Equation (8)),
θ
whichgivesthecorrectmarginaldistributionofX asaresult. However,theobjectiveisequivalentto
1
theobjectiveusedinthecontinuousadjointmethod(Pontryaginetal.,1962)withitsgradientequal
tothatofbackpropagationthroughthedenoisingprocess. Instead,Domingo-Enrichetal.(2025)
derivethe‘lean’adjointstatewhereallthetermsintheadjointstatethatarezeroattheoptimumare
removedfromtheoriginaladjointstate. The‘lean’adjointstatesatisfiesthefollowingODE:
|                                        |     |     | dg˜(X,t)=−∇ | Xt  | [2f β (X t | ,t)−X t /t]g˜(X,t)dt, |     |     | (13) |
| -------------------------------------- | --- | --- | ----------- | --- | ---------- | --------------------- | --- | --- | ---- |
| withthesameboundaryconditiong˜(X,1)=−∇ |     |     |             |     |            | Q(X ).                |     |     |      |
X1 1
Note that computing the ‘lean’ adjoint state only requires the base flow model f β (X t ,t) and no
longerneedstousef (X ,t)asneededineitherthebasicadjointmatchingobjective(Equation(12))
|     |     | θ   | t   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
ornaivebackpropagationthroughthedenoisingprocess. Theresultingadjointmatchingobjectiveis
|     |     |     | (cid:20)(cid:90) |     |     |     |     | (cid:21) |     |
| --- | --- | --- | ---------------- | --- | --- | --- | --- | -------- | --- |
1
|     | L   | (θ)=E |     | ∥2(f (X | ,t)−f | (X ,t))/σ | +σ g˜(X,t)∥2dt | ,   | (14) |
| --- | --- | ----- | --- | ------- | ----- | --------- | -------------- | --- | ---- |
|     |     | AM    | X   | θ       | t     | β t t     | t              | 2   |      |
0
whereagainX issampledfromthemarginal-preservingSDEinEquation(7). Thetermsomittedin
the‘lean’adjointstatearezeroattheoptimumandthereforedonotchangetheoptimalsolutionfor
f θ . Thus,theoptimalsolutionfortheadjointmatchinggivesthecorrecttiltdistribution.
| 4 Q-LEARNING |     |     | ADJOINT | MATCHING |     | (QAM) |     |     |     |
| ------------ | --- | --- | ------- | -------- | --- | ----- | --- | --- | --- |
WITH
Inthissection,wedescribeindetailhowourmethodleveragesadjointmatchingtodirectlyalignthe
flowpolicytotheprior-regularizedoptimalpolicywithoutsufferingfrombackpropagationinstability.
Tostartwith,wefirstdefinetheoptimalpolicythatwewanttolearnasthesolutionofthefollowing
objective:
|     |     | argmax |     | E [Q(s,a)] | s.t. | D (π | ∥π )≤ϵ(s). |     | (15) |
| --- | --- | ------ | --- | ---------- | ---- | ---- | ---------- | --- | ---- |
|     |     |        | π   | a∼π(·|s)   |      | KL   | β          |     |      |
orequivalently,foranappropriateτ(s),Nairetal.(2020)showthat
|     |     |     |     | π⋆(a|s)∝π | (a|s)eτ(s)Qϕ(s,a) |     |     |     | (16) |
| --- | --- | --- | --- | --------- | ----------------- | --- | --- | --- | ---- |
β
whereτ :S →R+ istheinversetemperaturecoefficientthatcontrolsthestrengthofthebehavior
constraintateachstate.
:S×RA×[0,1]→
| Weapproximatethebehaviorpolicyusingaflow-matchingbehaviorpolicy,f |     |     |     |     |     |     | β   |     |     |
| ----------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
RAthatisoptimizedwiththestandardflow-matchingobjective:
|     |     | (β)=E |                     |     | (cid:2) | (s,(1−t)z+ta,t)−a+z∥2(cid:3) |     |     |      |
| --- | --- | ----- | ------------------- | --- | ------- | ---------------------------- | --- | --- | ---- |
|     | L   |       |                     |     | ∥f      |                              |     |     | (17) |
|     |     | FM    | (s,a)∼D,t∼[0,1],z∼N |     | β       |                              |     | 2   |      |
Wethenparameterizeourapproximationoftheoptimalpolicyasanotherflowmodelf :S×RA×
θ
[0,1]→RAandsolvethefollowingSOCequation:
|     |        |        | (cid:20)(cid:90) | 1 2       |         |             |        | (cid:21) |      |
| --- | ------ | ------ | ---------------- | --------- | ------- | ----------- | ------ | -------- | ---- |
|     | L(θ)=E |        |                  |           |         | ,t)∥2−τ(s)Q |        |          |      |
|     |        | s∼D,at |                  | ∥f θ (s,a | t ,t)−f | β (s,a t    | ϕ (s,a | 1 )dt ,  | (18) |
|     |        |        |                  | σ2        |         |             | 2      |          |      |
0 t
wherea t isdefinedbythefollowing‘memory-less’SDE(e.g.,a 0 isindependentfroma 1 ):
(cid:112)
|     |     |     | da t =(2f | θ (s,a t ,t)−a | t /t)dt+ | 2(1−t)/tdB | t . |     | (19) |
| --- | --- | --- | --------- | -------------- | -------- | ---------- | --- | --- | ---- |
5

PublishedasaconferencepaperatICLR2026
SimilartothederivationbyDomingo-Enrichetal.(2025),thememory-lesspropertyallowsusto
directlyconcludethattheSOCequationhastheoptimumat
(·|s)eτ(s)Qϕ(s,a)
|     |     |     | π   | (·|s)∝π |     |     |     |     |     |     | (20) |
| --- | --- | --- | --- | ------- | --- | --- | --- | --- | --- | --- | ---- |
|     |     |     | θ   |         | β   |     |     |     |     |     |      |
whereπ (·|s)andπ (·|s)arethecorrespondingactiondistributionsdefinedbyf andf .
|     | θ   | β   |     |     |     |     |     |     |     | θ   | β   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
However,directlysolvingtheSOCequationinvolvesbackpropagationthroughtimethatintroduces
additionalinstability. Tocircumventthisissue,weusetheadjointmatchingobjectiveproposedby
Domingo-Enrichetal.(2025)(Equation(14))toconstructasimilarobjectiveforpolicyoptimization
inourcase:
|     |     |       | (cid:20)(cid:90) | 1    |      |       |      |        |     | (cid:21) |      |
| --- | --- | ----- | ---------------- | ---- | ---- | ----- | ---- | ------ | --- | -------- | ---- |
|     | L   | (θ)=E |                  | ∥2(f | (s,a | ,t)−f | (s,a | ,t))/σ | +σ  | g˜∥2dt   | (21) |
|     | AM  |       | s∼D,{at}t        |      | θ    | t     | β    | t      | t   | t t 2    |      |
0
| whereg˜ | t isthe‘lean’adjointstatedefinedbyareverseODEconstructedfroma |     |         |     |          |       |          |     |     | t ’s: |      |
| ------- | ------------------------------------------------------------- | --- | ------- | --- | -------- | ----- | -------- | --- | --- | ----- | ---- |
|         |                                                               |     | dg˜ =−∇ |     | [2f (s,a | ,t)−a | /t]g˜dt. |     |     |       | (22) |
|         |                                                               |     | t       | at  | β        | t     | t        | t   |     |       |      |
Unlike the original SOC objective (Equation (18)) from which calculating the gradient requires
backpropagating through an SDE, which suffers from stability challenges, the adjoint matching
objectiveisconstructedwithoutbackpropagation. Instead,itusesthebehaviorvelocityfieldf to
β
calculate the ‘lean’ adjoint states {g˜} through a series of VJPs for every SDE trajectory {a } ,
|     |     |     |     | t t |     |     |     |     |     |     | t t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
which are then used to form a squared loss in the adjoint matching objective. Mathematically,
backpropagationcanalsobeinterpretedascalculatingtheadjointstatesthroughaseriesofVJPs,
withthekeydistinctionthattheVJPsarecomputedundertheflowmodelthatisbeingoptimized(i.e.,
f ). Thisisanimportantdistinctionbecausefordirectbackpropagation,anyill-conditionedaction
θ
gradientinf (i.e.,∇ f (s,a,t))wouldcompoundovertheentiredenoisingprocess,contributing
|     | θ   | a   | θ   |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
θ,
to the ‘ill-conditioning’ of the overall gradient to the parameter which can in turn destabilize
thewholeoptimizationprocess. Incontrast,inadjointmatching,theactiongradientoff θ hasno
contributiontotheoverallgradienttoθ,whichallowstheoptimizationtobemuchmorestable.
Finally,wecombinethepolicyoptimizationwiththestandardTD-learningobjective:
| L(ϕ)=E |            |     | (cid:2)      |     | ϕ¯(s′,a′) | (cid:3) | a′     |     | (s′,·,·),a′ |     |      |
| ------ | ---------- | --- | ------------ | --- | --------- | ------- | ------ | --- | ----------- | --- | ---- |
|        | s,a,s′,r∼D |     | (Q(s,a)−r−γQ |     |           | ,       | ←ODE(f |     |             | ∼N) | (23) |
|        |            |     |              |     |           |         |        |     | θ           | 0   |      |
(cid:82)1
where ODE(f (s′,·,·),a′) := f (s′,a′,t)dt (sampling an action from the velocity field
|     | θ   |     | 0 0 | θ   | t   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
(s′,·,·))andϕ¯istheexponentialmovingaverageofϕwithatime-constantofλ
| f θ |     |     |     |     |     |     |     |     |     | = 0.005(i.e., |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ------------- | --- |
ϕ¯ ←(1−λ)ϕ¯
|     |     | +λϕ | foreachtrainingstepi). |     |     |     |     |     |     |     |     |
| --- | --- | --- | ---------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
| i+1 |     | i   | i                      |     |     |     |     |     |     |     |     |
Practicalconsiderations. Inpractice,followingDomingo-Enrichetal.(2025),wesolveboththe
SDEandthereverseODEwithdiscreteapproximationandafixedstepsizeofh=1/T,whereT is
thenumberofdiscretizationsteps.Inparticular,witha 0 ∼N andz t ∼N,∀t∈{0,h,···(T−1)h},
theforwardSDEprocessisapproximatedby
(cid:112)
|     |     | a   | ←a +h·(2f | (s,a | ,t)−a | /t)+ |     | 2h(1−t)/tz |     | .   | (24) |
| --- | --- | --- | --------- | ---- | ----- | ---- | --- | ---------- | --- | --- | ---- |
|     |     | t+h | t         | θ    | t     | t    |     |            |     | t   |      |
Wesettheboundaryconditionasg˜ =−τ∇ Q (s,a ),whereweuseastate-independentinverse
|     |     |     | 1   |     | a1 ϕ | 1   |     |     |     |     |     |
| --- | --- | --- | --- | --- | ---- | --- | --- | --- | --- | --- | --- |
temperature coefficient τ to modulate the influence of the prior π and we additionally clip the
β
magnitudeoftheparametergradientelement-wiseby1fornumericalstability. Thebackwardadjoint
statecalculationprocessisthenapproximatedby
|     |     |     | g˜ ←g˜ +h·VJP(∇ |     |     | (2f (s,a | ,t)−a | /t),g˜), |     |     | (25) |
| --- | --- | --- | --------------- | --- | --- | -------- | ----- | -------- | --- | --- | ---- |
|     |     |     | t−h t           |     | at  | β        | t     | t        | t   |     |      |
with VJP(∇ b(y),x) = [∇ b(y)]x being the vector-Jacobian product and it can be practically
|     | y   |     | y   |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
implementedbycarryingthe‘gradient’xwithbackpropagationthroughf. Forthecritic,weuse
anensembleofK = 10criticfunctionsϕ1,··· ,ϕK andusethepessimistictargetvaluebackup
followingFangetal.(2025a)(originallyinspiredbyGhasemipouretal.(2022)). Thelossfunction
foreachϕj,j
|     | ∈{1,2,··· |        | ,K}is       |     |            |             |     |     |         |                 |      |
| --- | --------- | ------ | ----------- | --- | ---------- | ----------- | --- | --- | ------- | --------------- | ---- |
|     |           | L(ϕj)= | (cid:0)     |     | (cid:2) Q¯ | (s′,a′)−ρQ¯ |     |     | (s′,a′) | (cid:3)(cid:1)2 |      |
|     |           |        | Q (s,a)−r−γ |     |            |             |     |     |         | ,               | (26) |
|     |           |        | ϕj          |     |            | mean        |     | std |         |                 |      |
(cid:113)
whereQ¯ (s′,a′):= 1 (cid:80) Q (s′,a′),Q¯ (s′,a′)= 1 (cid:80) (Q (s′,a′)−Q¯ (s′,a′))2,
|     | mean |     | k ϕ¯k |     | std |     |     | k   | ϕ¯k | mean |     |
| --- | ---- | --- | ----- | --- | --- | --- | --- | --- | --- | ---- | --- |
|     |      |     | K     |     |     |     | K   |     |     |      |     |
anda′istheactionsampledfromthefine-tunedflowmodel:f (s,·,·).Forallourexperiments,wedo
θ
6

PublishedasaconferencepaperatICLR2026
notuseaseparatetrainingprocessforf andinsteadtrainitatthesametimeasf andQ ,following
β θ ϕ
Parketal.(2025c);Lietal.(2025). Forallourlossfunctions,thetransitiontuple(s,a,s′,r)isdrawn
fromDuniformly. Duringofflinetraining,Distheofflinedata. Duringonlinefine-tuning,Disa
combinationoftheofflineandonlinereplaybufferdatawithoutanyre-weighting. Apseudocodeof
ouralgorithmisavailableinAlgorithm1intheAppendix.
Theoreticalguarantees. AsouralgorithmbuildsofffromDomingo-Enrichetal.(2025),wecan
directlyextendtheirtheoreticalresultstooursetting(seeSectionG)—aslongasthelossfunction
L isoptimizedtoconvergence(i.e., with∂L/∂f = 0), thelearnedpolicycoincideswiththe
AM θ
optimalbehavior-constrainedpolicy(i.e.,π⋆(a|s)∝π (a|s)exp(τQ(s,a))inEquation(16)).
β
Expanding the constraint set beyond the KL behavior constraint. While our method, QAM,
is guaranteed to converge to the optimal behavior-constrained policy (i.e., ∝ π exp(Q)), it can
β
struggletorepresentanypolicythathasasupportmismatchwiththebehaviorpolicy. Fortaskswhere
theoptimalactionshaveextremelylowprobabilityunderthebehaviordistribution,ouralgorithm
mayhavetroublerepresentinganoptimalpolicyforthesetasks. Inpractice,weoftenfindittobe
beneficialtorelaxthebehaviorconstraintinQAMtoallowactionsthatare‘close’(intheaction
space)tothebehavioractions. Thisamountstooptimizingthepolicyunderthefollowingconstraint:
argmax E [Q(s,a)] s.t. D (π˜ ∥π )≤ϵ(s),W (π,π˜)≤σ , (27)
π,π˜ a∼π(·|s) KL β q a
whereW istheq-Wassersteindistancebetweenπ,π˜ undersomemetricd:A×A(cid:55)→R+,andσ is
0 a
someconstantthatcontrolsthestrengthoftheconstraint:
(cid:104) (cid:105)
W (π(·|s),π˜(·|s)):= inf E [d(a,a˜)q]1/q , (28)
q a,a˜∼c(a,a˜|s)
c∈C(π,π˜)
whereC(π,π˜)isthesetofallcouplingsbetweenπandπ˜. Withthisdesign,πnotonlyrespectsthe
KLbehaviorconstraint,butcanalsorepresentactionsthatare‘close’(inthegeometryoftheaction
space)tothebehaviorpolicy. Whiledirectlyoptimizingthisobjectiveisintractable,weapproximate
itbyusingthesolutionfromQAM(i.e.,π )toapproximatetheoptimalπ˜,allowingustotranspose
θ
theproblemintoabehavior-constrainedpolicyoptimizationproblemwithπ beingthebasepolicy:
θ
π⋆ ≈π =argmax E [Q(s,a)] s.t. W (π(a|s),π (a|s))≤σ . (29)
ω π a∼π(·|s) q θ a
Inpractice,weexploretwopracticalvariantsforoptimizingπwithdifferentchoicesofqanddand
approximations.
Thefirstvariant,QAM-FQL:Forourfirstvariant,weuseq =2andd(a,a˜)=∥a−a˜∥ ,whichallows
2
us to directly use a prior flow RL method, FQL (Park et al., 2025c). In particular, we learn a 1-
stepnoise-conditionedpolicy,π (asrepresentedbyµ (s,z):S ×RA (cid:55)→RA),andoptimizethe
ω ω
followingobjective(withαbeingatunableBCcoefficient),
L (ω)=E (cid:2) −Q (s,µ (s,z))+α∥µ (s,z)−ODE(f (s,·,·),z)∥2(cid:3) . (30)
QAM-FQL z∼N ϕ ω ω θ 2
AsadirectapplicationofthetheoreticalresultinParketal.(2025c),thesecondtermintheequation
above is an upper bound on squared Wasserstein distance W2(π ,π ) between the 1-step noise-
2 ω θ
conditioned policy π and the optimal behavior-constrained policy obtained via QAM, π . This
ω θ
isexactlythedesiredconstraint(i.e.,W2(π ,π ) ≤ ϵ ). Wethenusethis1-steppolicyπ both
2 ω θ W ω
to interact with the environment and to compute value targets (i.e., Q¯(s′,a′ = µ(s,z ∼ N))).
Intuitively,the1-steppolicyisoptimizedtoremainclosetotheQAM-fine-tunedflowpolicywhilealso
maximizingtheactionvalueunderthecurrentcritic. WecallthisfirstvariantofourmethodQAM-FQL.
The second variant, QAM-EDIT: Our second variant uses q = 1 and d(a,a˜) = ∥a − a˜∥ . To
∞
implementthis,welearnaneditpolicyπ (∆ |s,a)thatpredictsanactionedit∆ tomodifythe
ω a a
actionoutputfromπ byatmostσ intheL distance(i.e.,∥∆ ∥ ≤σ ). Thisensuresthatthe
θ a ∞ a ∞ a
Wassersteindistanceconstraint(i.e.,W (π ,π )≤σ )isenforcedbyconstruction. Inpractice,we
1 ω θ a
trainaneditpolicy(Dongetal.,2025),π (· | s,a˜),whereitfirstpredictsaGaussiandistribution,
ω
thenissquashedbyatanhfunctiontobetween−1and1,andfinallyrescaledtobebetween−σ and
a
σ astheactionedit. Toavoidthedegeneratecasewheretheeditpolicyalwaysoutputstheboundary
a
actionedits(i.e.,−σ orσ ),wealsoincludethestandardentropytermfromHaarnojaetal.(2018)
a a
withtheautomaticentropytuningtricksuchthatthepolicy’sentropyisclosetoaconstantvalueof
H(π )=H =−A/2.
ω target
L (ω)=E [−Q (s,∆ +a)+ηlogπ (∆ |s,a)],
QAM-EDIT ∆a∼πω(·|s,a) ϕ a ω a
(31)
L(η)=η
(cid:2)E
[logπ (∆ |s,a)]−H
(cid:3)
,
∆a∼πω(·|s,a) ω a target
7

PublishedasaconferencepaperatICLR2026
where a ∼ π (· | s) for both losses and again ∆ is restricted to be ∥∆ ∥ ≤ σ . Similarly to
θ a a ∞ a
ourfirstvariant,weuseπ bothtointeractwiththeenvironmentandtocomputevaluetargets. A
ω
potentialsidebenefitoftheentropytermisthatitcanalsoencourageactiondiversitythatcanbe
helpfulforonlineexplorationandfine-tuning. Aswewillshowinourexperiments,thisQAMvariant
notonlyexcelsinofflineRLbutalsofine-tuneseffectivelyonline.
5 EXPERIMENTS
We conduct experiments to evaluate the effectiveness of our method on a range of long-horizon,
sparse-rewarddomainsandcompareitagainstasetofrepresentativebaselines.
Domains and datasets. We consider 10 domains (5 tasks each) from OGBench (Park
etal.,2025a): scene,puzzle-3x3(p33),puzzle-4x4(p44),cube-double(c2),cube-triple
(c3), cube-quadruple (c4), humanoidmaze-medium (hm), humanoidmaze-large (hl),
antmaze-large(al),andantmaze-giant(ag). Forantmaze-*andhumanoidmaze-*,weuse
thedefaultnavigatedatasets. Forscene,puzzle-*,andcube-*,weusethedefaultplaydatasets
exceptforc4andp44whereweusethelarger100M-sizedatasetfromParketal.(2025b),anduse
thesparserewarddefinitionfor{p33, p44, scene},followingLietal.(2025). Inaddition,forall
{cube-*, scene-*, p33-*, p44-*}domains,wefollowLietal.(2025)tolearnactionchunking
policieswithanactionchunkingsizeofh=5. Actionchunkingpoliciesoutputhigh-dimensional
actionsthatexhibitamuchmorecomplexbehaviordistribution,wherethepolicyextractionbecomes
critical. Sinceourapproachprimarilyfocusesonthepolicyextractionaspect,thesedomainsmake
anidealtestbedforcomparingourmethodtopriorwork. SeeSectionDformoredetailsonthese
domains.
Comparisons. Wecarefullyselect13representative,strongbaselinesthatcanberoughlycatego-
rizedintothefollowing5categories—(1)Gaussian: ReBRAC(Tarasovetal.,2023),(2)Backprop:
FBRAC(Parketal.,2025c)(backpropthroughtheflowpolicy’sdenoisingstepdirectly),FQL(back-
propthrougha1-stepdistilledpolicy)(Parketal.,2025c);(3)Advantage-weighted: FAWAC(Park
etal.,2025c)(advantageweightedactorcritic,AWAC(Nairetal.,2020),withflowpolicy);(4)Guid-
ancewiththecritic’sactiongradient: DAC(Fangetal.,2025b),QSM(Psenkaetal.,2024a),and
CGQL/CGQL-MSE/CGQL-Linex(threevariantsofclassifierguidance-basedmethodsinspiredby
Dhariwal&Nichol(2021));(5)Post-processing-based: DSRL(Wagenmakeretal.,2025),FEdit
(flow+GaussianeditpolicyfromDongetal.(2025)),andIFQL(flowcounterpartofIDQL(Hansen-
Estruchetal.,2023)). Foroffline-to-onlineevaluationsweadditionallycomparewithRLPD(Ball
etal.,2023). Finally,wecomparewithBAM,adirectablationfromourmethodQAMwherewe
usethe‘basic’adjointmatching(andhencetheabbreviationBAM)objectiveinEquation(12)in-
steadoftheadjointmatchingobjectiveinEquation(14),andkeeptherestoftheimplementation
exactlythesame. Wecategorizeitasa“backprop”methodbecauseitsgradientisequivalenttothat
ofbackpropagatingthroughthememory-lessSDEaswediscussaboveinSection3.
Among them, RLPD does not employ any behavior constraint, so we directly train from scratch
online. To make the comparison fair, we use K = 10 critic networks, pessimistic value backup
withρ=0.5(exceptonhumanoidmaze-largewherewefindρ=0toworkbetter),nobest-of-N
sampling(i.e.,N =1)forbothourmethodsandourbaselinesexceptforIFQLwherebest-of-Nis
usedforpolicyextraction. SeeSectionEfordetaileddescriptionandimplementationdetailsforeach
ofthebaselines. Wealsoincludethedomain-specifichyperparametersforeachbaselineinSectionF.
6 RESULTS
Inthissection,wepresentourexperimentalresultstoanswerthefollowingthreequestions:
(Q1)HoweffectiveisourmethodforofflineRL?
Table1reportstheofflineRLperformanceacross10differentdomains(50tasksintotal). QAM
outperformsallpriormethodswithanaggregatedscoreof44. Inparticular,amongallthebaselines,
FAWACalsoconvergestotheoptimalbehavior-constraineddistribution(Equation(16))butdoesnot
leveragetheactiongradientofthecritic,resultinginamuchworseaggregatedscoreof8;BAMalso
leveragestheSOCobjectivebutoptimizesitwithbackpropagationthroughtheSDEchain(without
usingthe‘lean’adjoint),leadingtoaworseaggregatedscoreof35. ItisworthnotingthatFBRAC
alsoleveragesbackpropagationthroughtime(BPTT)similartoBAM,butperformsmuchworsethan
8

PublishedasaconferencepaperatICLR2026
al ag hm hl scene p33 p44 c2 c3 c4 all
5tasks 5tasks 5tasks 5tasks 5tasks 5tasks 5tasks 5tasks 5tasks 5tasks 50tasks
GAUSSIAN ReBRAC 9[94,495] 5[53,760] 6[65,974] 1[15,719] 6[61,569] 7[73,984] [00,0] [89,10] [01,1] [69,11] 4[39,041]
FBRAC [12,4] [00,0] 3[37,941] [00,0] 5[43,057] [00,1] 1[12,519] [00,0] [00,1] [00,0] 1[10,112]
BACKPROP BAM 8[82,485] [01,2] 6[58,062] [45,8] 9[97,899] 5[48,664] [00,0] 4[44,750] [23,5] [00,0] 3[34,536]
FQL 7[72,679] [00,0] 6[63,873] [79,11] 7[77,880] 7[60,078] [35,7] 4[43,649] [23,4] [12,5] 3[34,637]
ADV.WEIGHTED FAWAC 1[15,719] [00,0] 2[22,426] [00,0] 3[35,841] [23,3] [00,0] [22,2] [00,0] [00,0] [88,9]
CGQL 7[73,680] [00,2] 6[57,062] [45,5] 3[36,840] 4[40,855] 2[16,433] 3[36,841] [78,9] [00,0] 3[29,031]
CGQL-M 7[68,173] [14,8] 4[40,243] [36,8] 7[72,476] 1[1000,1000] [00,0] 4[39,143] [78,9] [01,1] 3[34,535]
GUIDANCE CGQL-L 6[62,567] [13,6] 6[57,268] [56,8] 8[85,891] 9[83,096] [00,0] 4[43,547] [78,9] [00,1] 3[36,738]
DAC 8[86,890] 1[11,620] 8[81,385] [00,0] 6[65,870] 6[62,875] [00,0] 3[33,536] [35,6] [13,5] 3[35,638]
QSM 9[88,092] 2[19,429] 8[79,284] [56,7] 7[77,880] 5[52,763] [00,0] 3[31,334] [56,6] 1[18,919] 3[38,940]
DSRL 6[56,166] [13,4] 5[48,358] [23,5] [999,1900] 8[82,792] [00,0] 7[72,476] [11,2] [22,3] 3[38,839]
POST-PROCESSING FEdit 5[54,862] [12,3] 2[20,223] [23,3] 6[60,265] [998,1900] 3[30,437] 4[37,043] [22,3] [35,7] 3[32,333]
IFQL 3[32,639] [01,2] 8[85,687] 2[21,427] 8[83,485] 1[1000,1000] [00,0] 1[10,112] [00,0] [12,3] 3[34,435]
QAM 8[78,184] 1[14,822] 6[64,769] 1[9,114] 9[96,798] 1[990,1000] [00,0] 6[62,466] [33,4] [23,4] 4[44,445]
ADJOINTMATCHING QAM-F 8[81,384] 1[8,126] 6[62,568] 1[9,124] 9[92,597] [999,1900] [56,8] 6[63,567] [23,3] 1[11,417] 4[45,546]
QAM-E 8[80,386] [01,3] 5[54,963] [12,3] 9[96,798] 1[1000,1000] 3[35,943] 6[63,568] [45,6] [46,9] 4[45,647]
Table1: OfflineRLperformanceat1Mtrainingsteps(50tasks,12seeds). Ourmethod(QAM)and
twoofitsvariants,QAM-FQL(QAM-F)andQAM-EDIT(QAM-E)outperformallpriorbaselines. Weuse
CGQL-M,CGQL-L,QAM-F,QAM-EastheabbreviationsforCGQL-MSE,CGQL-Linex, QAM-FQL,and
QAM-EDITrespectively. Forresultsonindividualtasks,seeTable2inSectionB.
BAM.ThemaindistinctionbetweenBAMandFBRACisthatBAMleveragestheSOCformulation
whichenjoystheguaranteethatthepolicyattheoptimumrecoverstheoptimalbehavior-constrained
policy,whereasFBRAChasnotbeenfoundtoenjoysuchaguarantee. Thissuggeststhatcarefully
designingthelossfunctionwhereitsoptimumcoincideswiththeoptimalbehavior-constrainedpolicy
caninfluencethealgorithm’sperformance. Furthermore,BAMendsupperformingsimilarlytoFQL,
whichaddressestheBPTTinstabilityissuebyleveraginga1-stepdistilledpolicy. Thissuggeststhat
BPTTmightnotbeasdisadvantageousaspreviouslyreportedinParketal.(2025c)inthebestcase,
butcanbesensitivetoimplementationdetails. Inaddition,wefindQSM,oneoftheearliestmethods
proposedintheliteratureofdiffusion/flow-matchingandRL,canperformverywellwhenaugmented
withabehaviorcloningterm.2 WealsofindthataGaussianbaseline,ReBRAC,whileworseon
manipulationtasks,oftenoutperformsotherflow/diffusion-basedmethodsonlocomotiontasks. This
makesReBRACthefifth-bestmethodintermsofaggregatedscore,fallingshortcomparedtoQSM
andallthreeQAMvariants. Lastbutnotleast,combiningQAMwithFQLandFEdit(QAM-Fand
QAM-Erespectively)canpushtheperformanceevenfurther,achievinganaggregatedscoreof45
and46respectively.
(Q2)Howeffectiveisourmethodforoffline-to-onlinefine-tuning?
Next,wetakethebestperformingvariantofQAM,QAM-EDIT,andevaluateitsabilitytoonlinefine-
tunefromitsofflineRLinitialization. Figure2showsthesampleefficiencycurve(withx-axisbeing
thenumberofenvironmentsteps). Ourmethodoutperformsallpriormethodsoncube-tripleand
isthemostrobustmethodacrosstheboard. Forexample,comparedtoours,QSMfine-tunesbetter
onagbutstrugglesonallothertasksexceptonc2whereitperformssimilartoourmethod. FQL
fine-tunesslightlybetteronagbutismuchsloweronbothp44andc3.
(Q3) How sensitive is our method to hyperparameters? We also conduct sensitivity analyses
forvariouscomponentsofourbestperformingvariant, QAM-EDIT,includinggradientclipping,
2TheoriginalQSMimplementationdoesnothaveabehaviorcloningterm.Itonlyalignstheactiongradient
ofthecritictothediffusiondenoisingprocess.ThismakesthevanillaQSMveryhardtolearnanythingduringthe
offlinepre-trainingphase.Toadaptittoouroffline-to-onlinesettingandmakethecomparisonfair,weaugment
theoriginalQSMlosswiththestandardDDPMlossasthebehaviorcloningloss.SeemoredetailsinSectionE.
9

PublishedasaconferencepaperatICLR2026
antmaze-giant humanoidmaze-large puzzle-4x4-sparse-100M cube-double cube-triple cube-quadruple-100M
100
75
50
25
0
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Online Environment Steps (×104)
erocS
detagerggA
QAM-E FBRAC DSRL QSM ReBRAC
FQL FEdit CGQL-L IFQL RLPD
Figure2: QAMonlinefine-tunesmoreeffectivelythanpriormethods(50tasks,12seeds). We
usetheQAM-EDIT(QAM-E)variantforQAMandtheCGQL-LinexvariantforCGQL(CGQL-L)because
theyworkwellforonlinefine-tuning. Forfullresults,seeFigure5intheAppendix.
Gradient Clipping Flow Steps (T) Critic Ensemble Size (K) Temperature ( )
100 100 100 100
80 80 80 80
60 60 60 60
40 40 T=30 40 40 10×
T=20 3×
20 20 T=10 (ours) 20 20 1× (ours)
without clipping T=3 K=2 0.3×
0 with clipping (ours) 0 T=1 0 K=10 (ours) 0 0.1×
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Online Environment Steps (×104)
erocS
detagerggA
Figure 3: Sensitivity analysis of QAM-EDIT on the representative task from each domain (12
seeds). Foralllocomotiontasks,weusetask1. Forallmanipulationtasks,weusetask2. Wereport
theaggregatedperformanceacrossthese10representativetasks. GradientClipping: whethertouse
gradientclippinginouroptimizer;FlowSteps(T): thisparameterindicatesthenumberofnumerical
integrationstepsthatweusefortheflowmodel. CriticEnsembleSize(K): numberofcriticnetworks
intheensemble;Temperature(τ): theparameterthatmodulatestheinfluenceoftheprior. Wererun
ourmethodwith0.1×,0.3×,3×,and10×thebestτ fromtuning. FullresultsinFigure6.
numberofflowsteps(T),criticensemblesize(K)andthetemperaturecoefficient(τ). Asweshow
in Figure 3, all of these components contribute to our method’s effectiveness. Among them, the
temperatureparameter(τ)hasthebiggestimpactonperformanceandneedstobetuned. Fortheother
components,wefindenablinggradientclippingandhavingalargecriticensemblesize(K = 10)
alsohelp. Lastly,wefindthatsettingthenumberofflowstepstoT = 10workswellenoughand
increasingitfurtherdoesnotimproveperformance.
7 DISCUSSION
WepresentQ-learningwithAdjointMatching(QAM),anewTD-basedRLmethodthateffectively
leveragesthecritic’sactiongradienttoextractanoptimalprior-constrainedpolicywhilecircumventing
commonlimitationsofpriorapproaches(e.g.,approximationsthatdonotguaranteetoconvergetothe
desiredoptimalsolution,learninginstability,orreducedexpressivityfromdistillation). Ourempirical
results suggest that QAM is an effective policy extraction method in both the offline RL setting
andtheoffline-to-onlineRLsetting,performingonparorbetterthanpriormethods. Therearestill
practicalchallengesassociatedwithQAM.WhileQAM’seffectivenesscanbelargelyattributedto
howwellitisabletoleveragethecritic’sactiongradient,thiscanbeadouble-edgedsword—forcases
wherethecriticfunctionisill-conditioned,itcouldleadtooptimizationstabilityissues. Gradient
clipping(asdoneinourmethod)canalleviatethisissue,butamoreprincipledmethodthatcombines
bothvalueandgradientinformationcouldfurtherimproverobustnessandperformance. Another
possible extension is to apply QAM in real-world robotic settings with action chunking policies.
Ourinitialsuccess(especiallyinthemanipulationdomainswherewealsoleverageactionchunking
policies)maysuggestthatourmethodmightworkmoreeffectivelyincomplexreal-worldscenarios.
10

PublishedasaconferencepaperatICLR2026
ACKNOWLEDGMENTS
ThisresearchwaspartlysupportedbyDARPAANSRandONRN00014-25-1-2060. Thisresearch
usedtheSaviocomputationalclusterresourceprovidedbytheBerkeleyResearchComputingprogram
at UC Berkeley. We would like to thank William Chen, Kevin Frans, David Ma, Vivek Myers,
SeohongPark,MichaelPsenka,AmeeshShah,MaxWilcoxson,CharlesXu,BillZheng,Zhiyuan
(Paul)Zhou,andLarsAnkileforhelpfuldiscussionsandfeedbackonearlydraftsofthepaperand
CatherineGlossopforspottingthebuginanearlyversionoftheQSMimplementation. Wewould
alsoliketothankanonymousICLRreviewersfortheinsightfulcommentsanddiscussions.
REFERENCES
SuzanEceAda,ErhanOztop,andEmreUgur.Diffusionpoliciesforout-of-distributiongeneralization
inofflinereinforcementlearning. IEEERoboticsandAutomationLetters(RA-L),9:3116–3123,
2024.
RishabhAgarwal,MaxSchwarzer,PabloSamuelCastro,AaronCCourville,andMarcBellemare.
Reincarnating reinforcement learning: Reusing prior computation to accelerate progress. In
S.Koyejo,S.Mohamed,A.Agarwal,D.Belgrave,K.Cho,andA.Oh(eds.),AdvancesinNeural
InformationProcessingSystems,volume35,pp.28955–28971.CurranAssociates,Inc.,2022.
LarsAnkile,ZhenyuJiang,RockyDuan,GuanyaShi,PieterAbbeel,andAnushaNagabandi.Residual
off-policyrlforfinetuningbehaviorcloningpolicies. arXivpreprintarXiv:2509.19301,2025a.
LarsAnkile,AnthonySimeonov,IdanShenfeld,MarcelTorne,andPulkitAgrawal. Fromimitationto
refinement-residualRLforpreciseassembly. In2025IEEEInternationalConferenceonRobotics
andAutomation(ICRA),pp.01–08.IEEE,2025b.
PhilipJBall,LauraSmith,IlyaKostrikov,andSergeyLevine. Efficientonlinereinforcementlearning
withofflinedata. InInternationalConferenceonMachineLearning,pp.1577–1594.PMLR,2023.
JamesBradbury,RoyFrostig,PeterHawkins,MatthewJamesJohnson,ChrisLeary,DougalMaclau-
rin,GeorgeNecula,AdamPaszke,JakeVanderPlas,SkyeWanderman-Milne,andQiaoZhang.
JAX:composabletransformationsofPython+NumPyprograms, 2018. URLhttp://github.
com/jax-ml/jax.
Arwen Bradley and Preetum Nakkiran. Classifier-free guidance is a predictor-corrector. arXiv
preprintarXiv:2408.09000,2024.
HuayuChen,ChengLu,ZhengyiWang,HangSu,andJunZhu.Scoreregularizedpolicyoptimization
through diffusion behavior. In International Conference on Learning Representations (ICLR),
2024a.
TianyiChen,HaitongMa,NaLi,KaiWang,andBoDai. One-stepflowpolicymirrordescent. arXiv
preprintarXiv:2507.23675,2025.
TianyuChen,ZhendongWang,andMingyuanZhou. Diffusionpoliciescreatingatrustregionfor
offlinereinforcementlearning. AdvancesinNeuralInformationProcessingSystems,37:50098–
50125,2024b.
TianyuChen,ZhendongWang,andMingyuanZhou. Diffusionpoliciescreatingatrustregionfor
offlinereinforcementlearning. InNeuralInformationProcessingSystems(NeurIPS),2024c.
PrafullaDhariwalandAlexanderNichol. Diffusionmodelsbeatgansonimagesynthesis. Advances
inneuralinformationprocessingsystems,34:8780–8794,2021.
ShutongDing,KeHu,ZhenhaoZhang,KanRen,WeinanZhang,JingyiYu,JingyaWang,andYeShi.
Diffusion-basedreinforcementlearningviaQ-weightedvariationalpolicyoptimization. Advances
inNeuralInformationProcessingSystems,37:53945–53968,2024a.
ShutongDing,KeHu,ZhenhaoZhang,KanRen,WeinanZhang,JingyiYu,JingyaWang,andYeShi.
Diffusion-basedreinforcementlearningviaQ-weightedvariationalpolicyoptimization. InNeural
InformationProcessingSystems(NeurIPS),2024b.
11

PublishedasaconferencepaperatICLR2026
ZihanDingandChiJin. Consistencymodelsasarichandefficientpolicyclassforreinforcement
learning. arXivpreprintarXiv:2309.16984,2023.
ZihanDingandChiJin. Consistencymodelsasarichandefficientpolicyclassforreinforcement
learning. InInternationalConferenceonLearningRepresentations(ICLR),2024.
Carles Domingo-Enrich, Jiequn Han, Brandon Amos, Joan Bruna, and Ricky T. Q. Chen.
Stochastic optimal control matching. In A. Globerson, L. Mackey, D. Belgrave, A. Fan,
U. Paquet, J. Tomczak, and C. Zhang (eds.), Advances in Neural Information Pro-
cessing Systems, volume 37, pp. 112459–112504. Curran Associates, Inc., 2024. doi:
10.52202/079017-3573. URL https://proceedings.neurips.cc/paper_files/paper/
2024/file/cc32ec39a5073f61d38c338d963df30d-Paper-Conference.pdf.
CarlesDomingo-Enrich,MichalDrozdzal,BrianKarrer,andRickyT.Q.Chen. Adjointmatching:
Fine-tuning flow and diffusion generative models with memoryless stochastic optimal control.
In The Thirteenth International Conference on Learning Representations, 2025. URL https:
//openreview.net/forum?id=xQBRrtQM8u.
PerryDong,QiyangLi,DorsaSadigh,andChelseaFinn. EXPO:Stablereinforcementlearningwith
expressivepolicies. arXivpreprintarXiv:2507.07986,2025.
YilunDu,ConorDurkan,RobinStrudel,JoshuaBTenenbaum,SanderDieleman,RobFergus,Jascha
Sohl-Dickstein,ArnaudDoucet,andWillSussmanGrathwohl. Reduce,reuse,recycle: Composi-
tionalgenerationwithenergy-baseddiffusionmodelsandmcmc. InInternationalconferenceon
machinelearning,pp.8489–8510.PMLR,2023.
NicolasEspinosa-Dice,YiyiZhang,YidingChen,BradleyGuo,OwenOertell,GokulSwamy,Kiante
Brantley,andWenSun. ScalingofflineRLviaefficientandexpressiveshortcutmodels. arXiv
preprintarXiv:2505.22866,2025.
Linjiajie Fang, Ruoxue Liu, Jing Zhang, Wenjia Wang, and Bingyi Jing. Diffusion actor-critic:
Formulatingconstrainedpolicyiterationasdiffusionnoiseregressionforofflinereinforcement
learning. InTheThirteenthInternationalConferenceonLearningRepresentations,2025a. URL
https://openreview.net/forum?id=ldVkAO09Km.
Linjiajie Fang, Ruoxue Liu, Jing Zhang, Wenjia Wang, and Bingyi Jing. Diffusion actor-critic:
Formulatingconstrainedpolicyiterationasdiffusionnoiseregressionforofflinereinforcement
learning. InTheThirteenthInternationalConferenceonLearningRepresentations,2025b. URL
https://openreview.net/forum?id=ldVkAO09Km.
KevinFrans,SeohongPark,PieterAbbeel,andSergeyLevine. Diffusionguidanceisacontrollable
policyimprovementoperator. arXivpreprintarXiv:2505.23458,2025.
ScottFujimotoandShixiangShaneGu. Aminimalistapproachtoofflinereinforcementlearning. In
Thirty-FifthConferenceonNeuralInformationProcessingSystems,2021.
ScottFujimoto,HerkeHoof,andDavidMeger. Addressingfunctionapproximationerrorinactor-
criticmethods. InInternationalconferenceonmachinelearning,pp.1587–1596.PMLR,2018.
Kamyar Ghasemipour, Shixiang Shane Gu, and Ofir Nachum. Why so pessimistic? estimating
uncertaintiesforofflineRLthroughensembles,andwhytheirindependencematters. Advancesin
NeuralInformationProcessingSystems,35:18267–18281,2022.
TuomasHaarnoja, AurickZhou, Pieter Abbeel, andSergey Levine. Softactor-critic: Off-policy
maximumentropydeepreinforcementlearningwithastochasticactor. InInternationalconference
onmachinelearning,pp.1861–1870.PMLR,2018.
PhilippeHansen-Estruch,IlyaKostrikov,MichaelJanner,JakubGrudzienKuba,andSergeyLevine.
IDQL: Implicit Q-learning as an actor-critic method with diffusion policies. arXiv preprint
arXiv:2304.10573,2023.
AaronHavens,BenjaminKurtMiller,BingYan,CarlesDomingo-Enrich,AnuroopSriram,Brandon
Wood, Daniel Levine, Bin Hu, Brandon Amos, Brian Karrer, et al. Adjoint sampling: Highly
scalablediffusionsamplersviaadjointmatching. arXivpreprintarXiv:2504.11713,2025.
12

PublishedasaconferencepaperatICLR2026
LongxiangHe,LiShen,LinruiZhang,JunboTan,andXueqianWang. DiffCPS:Diffusionmodel
basedconstrainedpolicysearchforofflinereinforcementlearning. ArXiv,abs/2310.05333,2023.
JonathanHoandTimSalimans. Classifier-freediffusionguidance. arXivpreprintarXiv:2207.12598,
2022.
JonathanHo,AjayJain,andPieterAbbeel. Denoisingdiffusionprobabilisticmodels. Advancesin
neuralinformationprocessingsystems,33:6840–6851,2020.
JonathanHo,TimSalimans,AlexeyGritsenko,WilliamChan,MohammadNorouzi,andDavidJFleet.
Videodiffusionmodels. Advancesinneuralinformationprocessingsystems,35:8633–8646,2022.
BingyiKang,XiaoMa,ChaoDu,TianyuPang,andShuichengYan. Efficientdiffusionpoliciesfor
offlinereinforcementlearning. InNeuralInformationProcessingSystems(NeurIPS),2023.
PrajwalKoiralaandCodyFleming. Flow-basedsingle-stepcompletionforefficientandexpressive
policylearning. arXivpreprintarXiv:2506.21427,2025.
Ilya Kostrikov, Ashvin Nair, and Sergey Levine. Offline reinforcement learning with implicit q-
learning. In International Conference on Learning Representations, 2022. URL https://
openreview.net/forum?id=68n2s9ZJWF8.
Seunghyun Lee, Younggyo Seo, Kimin Lee, Pieter Abbeel, and Jinwoo Shin. Offline-to-online
reinforcementlearningviabalancedreplayandpessimisticQ-ensemble. InConferenceonRobot
Learning,pp.1702–1712.PMLR,2022.
QiyangLi,JasonZhang,DibyaGhosh,AmyZhang,andSergeyLevine. Acceleratingexploration
withunlabeledpriordata. AdvancesinNeuralInformationProcessingSystems,36,2024a.
QiyangLi,ZhiyuanZhou,andSergeyLevine. Reinforcementlearningwithactionchunking. In
The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025. URL
https://openreview.net/forum?id=XUks1Y96NR.
Steven Li, Rickmer Krohn, Tao Chen, Anurag Ajay, Pulkit Agrawal, and Georgia Chalvatzaki.
Learningmultimodalbehaviorsfromscratchwithdiffusionpolicygradient. AdvancesinNeural
InformationProcessingSystems,37:38456–38479,2024b.
YaronLipman,MartonHavasi,PeterHolderrieth,NetaShaul,MattLe,BrianKarrer,RickyTQChen,
DavidLopez-Paz,HeliBen-Hamu,andItaiGat. Flowmatchingguideandcode. arXivpreprint
arXiv:2412.06264,2024.
XingchaoLiu,ChengyueGong,andqiangliu.Flowstraightandfast:Learningtogenerateandtransfer
datawithrectifiedflow. InTheEleventhInternationalConferenceonLearningRepresentations,
2023. URLhttps://openreview.net/forum?id=XVjTT1nw5z.
AaronLou,ChenlinMeng,andStefanoErmon. Discretediffusionmodelingbyestimatingtheratios
ofthedatadistribution. InForty-firstInternationalConferenceonMachineLearning,2024. URL
https://openreview.net/forum?id=CNicRIVIPA.
ChengLu,HuayuChen,JianfeiChen,HangSu,ChongxuanLi,andJunZhu. Contrastiveenergy
prediction for exact energy-guided diffusion sampling in offline reinforcement learning. In
InternationalConferenceonMachineLearning,pp.22825–22855.PMLR,2023a.
ChengLu,HuayuChen,JianfeiChen,HangSu,ChongxuanLi,andJunZhu. Contrastiveenergy
prediction for exact energy-guided diffusion sampling in offline reinforcement learning. In
InternationalConferenceonMachineLearning(ICML),2023b.
HaitongMa,TianyiChen,KaiWang,NaLi,andBoDai. Efficientonlinereinforcementlearningfor
diffusionpolicy. arXivpreprintarXiv:2502.00361,2025.
MaxSobolMark, TianGao, GeorgiaGabrielaSampaio, MohanKumarSrirama, ArchitSharma,
ChelseaFinn,andAviralKumar. Policy-agnosticRL:OfflineRLandonlineRLfine-tuningof
anyclassandbackbone. In7thRobotLearningWorkshop: TowardsRobotswithHuman-Level
Abilities,2025. URLhttps://openreview.net/forum?id=VGOFxdc6AD.
13

PublishedasaconferencepaperatICLR2026
DavidMcAllister,SongweiGe,BrentYi,ChungMinKim,EthanWeber,HongsukChoi,Haiwen
Feng,andAngjooKanazawa. Flowmatchingpolicygradients. arXivpreprintarXiv:2507.21053,
2025.
Vivek Myers, Bill Zheng, Benjamin Eysenbach, and Sergey Levine. Offline goal-conditioned
reinforcementlearningwithquasimetricrepresentations. InTheThirty-ninthAnnualConference
onNeuralInformationProcessingSystems,2025. URLhttps://openreview.net/forum?id=
P23UMiw7iJ.
Ashvin Nair, Abhishek Gupta, Murtaza Dalal, and Sergey Levine. AWAC: Accelerating online
reinforcementlearningwithofflinedatasets. arXivpreprintarXiv:2006.09359,2020.
MitsuhikoNakamoto,SimonZhai,AnikaitSingh,MaxSobolMark,YiMa,ChelseaFinn,Aviral
Kumar,andSergeyLevine. Cal-QL:CalibratedofflineRLpre-trainingforefficientonlinefine-
tuning. AdvancesinNeuralInformationProcessingSystems,36,2024.
SeohongPark, KevinFrans, SergeyLevine, andAviralKumar. Isvaluelearningreallythemain
bottleneckinofflineRL? AdvancesinNeuralInformationProcessingSystems,37:79029–79056,
2024.
SeohongPark,KevinFrans,BenjaminEysenbach,andSergeyLevine. OGBench: Benchmarking
offlinegoal-conditionedRL. InTheThirteenthInternationalConferenceonLearningRepresenta-
tions,2025a. URLhttps://openreview.net/forum?id=M992mjgKzI.
Seohong Park, Kevin Frans, Deepinder Mann, Benjamin Eysenbach, Aviral Kumar, and Sergey
Levine. Horizon reduction makes RL scalable. In The Thirty-ninth Annual Conference on
NeuralInformationProcessingSystems,2025b. URLhttps://openreview.net/forum?id=
hguaupzLCU.
SeohongPark,QiyangLi,andSergeyLevine.FlowQ-learning.InForty-secondInternationalConfer-
enceonMachineLearning,2025c. URLhttps://openreview.net/forum?id=KVf2SFL1pi.
AhmadParsianandSNUAKirmani. Estimationunderlinexlossfunction. InHandbookofapplied
econometricsandstatisticalinference,pp.75–98.CRCPress,2002.
AngusPhillips,Hai-DangDau,MichaelJohnHutchinson,ValentinDeBortoli,GeorgeDeligiannidis,
andArnaudDoucet. Particledenoisingdiffusionsampler. InRuslanSalakhutdinov,ZicoKolter,
KatherineHeller,AdrianWeller,NuriaOliver,JonathanScarlett,andFelixBerkenkamp(eds.),
Proceedingsofthe41stInternationalConferenceonMachineLearning,volume235ofProceedings
of Machine Learning Research, pp. 40688–40724. PMLR, 21–27 Jul 2024. URL https://
proceedings.mlr.press/v235/phillips24a.html.
Lev Semenovich Pontryagin, V G Boltyanskii, R V Gamkrelidze, and E F Mishchenko. The
MathematicalTheoryofOptimalProcesses. Wiley,1962.
MichaelPsenka,AlejandroEscontrela,PieterAbbeel,andYiMa. Learningadiffusionmodelpolicy
from rewards via Q-score matching. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller,
AdrianWeller,NuriaOliver,JonathanScarlett,andFelixBerkenkamp(eds.),Proceedingsofthe
41st International Conference on Machine Learning, volume 235 of Proceedings of Machine
LearningResearch,pp.41163–41182.PMLR,21–27Jul2024a. URLhttps://proceedings.
mlr.press/v235/psenka24a.html.
MichaelPsenka,AlejandroEscontrela,PieterAbbeel,andYiMa. Learningadiffusionmodelpolicy
fromrewardsviaQ-scorematching. InInternationalConferenceonMachineLearning(ICML),
2024b.
Allen Z. Ren, Justin Lidard, Lars Lien Ankile, Anthony Simeonov, Pulkit Agrawal, Anirudha
Majumdar, Benjamin Burchfiel, Hongkai Dai, and Max Simchowitz. Diffusion policy policy
optimization. In The Thirteenth International Conference on Learning Representations, 2025.
URLhttps://openreview.net/forum?id=mEpqHvbD2h.
Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-
resolutionimagesynthesiswithlatentdiffusionmodels. InProceedingsoftheIEEE/CVFconfer-
enceoncomputervisionandpatternrecognition,pp.10684–10695,2022.
14

PublishedasaconferencepaperatICLR2026
AviSingh,HuihanLiu,GaoyueZhou,AlbertYu,NicholasRhinehart,andSergeyLevine. Parrot:
Data-drivenbehavioralpriorsforreinforcementlearning. InInternationalConferenceonLearning
Representations,2021. URLhttps://openreview.net/forum?id=Ysuv-WOFeKR.
RaghavSinghal,ZacharyHorvitz,RyanTeehan,MengyeRen,ZhouYu,KathleenMcKeown,and
Rajesh Ranganath. A general framework for inference-time scaling and steering of diffusion
models. In Forty-second International Conference on Machine Learning, 2025. URL https:
//openreview.net/forum?id=Jp988ELppQ.
MartaSkreta,TaraAkhound-Sadegh,ViktorOhanesian,RobertoBondesan,AlánAspuru-Guzik,
ArnaudDoucet,RobBrekelmans,AlexanderTong,andKirillNeklyudov. Feynman-kaccorrectors
indiffusion: Annealing,guidance,andproductofexperts. arXivpreprintarXiv:2503.02819,2025.
Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. arXiv
preprintarXiv:2010.02502,2020.
YangSongandStefanoErmon. Generativemodelingbyestimatinggradientsofthedatadistribution.
Advancesinneuralinformationprocessingsystems,32,2019.
YangSongandStefanoErmon. Improvedtechniquesfortrainingscore-basedgenerativemodels.
Advancesinneuralinformationprocessingsystems,33:12438–12448,2020.
YudaSong,YifeiZhou,AyushSekhari,DrewBagnell,AkshayKrishnamurthy,andWenSun. Hybrid
RL: Using both offline and online data can make RL efficient. In The Eleventh International
ConferenceonLearningRepresentations,2023. URLhttps://openreview.net/forum?id=
yyBis80iUuU.
DenisTarasov,VladislavKurenkov,AlexanderNikulin,andSergeyKolesnikov. Revisitingthemini-
malistapproachtoofflinereinforcementlearning. InThirty-seventhConferenceonNeuralInfor-
mationProcessingSystems,2023. URLhttps://openreview.net/forum?id=vqGWslLeEw.
Denis Tarasov, Vladislav Kurenkov, Alexander Nikulin, and Sergey Kolesnikov. Revisiting the
minimalistapproachtoofflinereinforcementlearning. AdvancesinNeuralInformationProcessing
Systems,36,2024.
James Thornton, Louis Béthune, Ruixiang ZHANG, Arwen Bradley, Preetum Nakkiran, and
ShuangfeiZhai. Controlledgenerationwithdistilleddiffusionenergymodelsandsequentialmonte
carlo. InThe28thInternationalConferenceonArtificialIntelligenceandStatistics,2025. URL
https://openreview.net/forum?id=6GyX0YRw8P.
AndrewWagenmaker,MitsuhikoNakamoto,YunchuZhang,SeohongPark,WaleedYagoub,Anusha
Nagabandi,AbhishekGupta,andSergeyLevine. Steeringyourdiffusionpolicywithlatentspace
reinforcementlearning. ConferenceonRobotLearning,2025.
ZhendongWang,JonathanJHunt,andMingyuanZhou. Diffusionpoliciesasanexpressivepolicy
classforofflinereinforcementlearning. InInternationalConferenceonLearningRepresentations
(ICLR),2023.
MaxWilcoxson,QiyangLi,KevinFrans,andSergeyLevine. Leveragingskillsfromunlabeledprior
dataforefficientonlineexploration. InInternationalConferenceonMachineLearning(ICML),
2025.
TengyangXie,NanJiang,HuanWang,CaimingXiong,andYuBai. Policyfinetuning: Bridging
sample-efficientofflineandonlinereinforcementlearning. Advancesinneuralinformationpro-
cessingsystems,34:27395–27407,2021.
XiuYuan, TongzhouMu, StoneTao, YunhaoFang, MengkeZhang, andHaoSu. Policydecora-
tor: Model-agnosticonlinerefinementforlargepolicymodel. InTheThirteenthInternational
ConferenceonLearningRepresentations,2025. URLhttps://openreview.net/forum?id=
e5jGTEiJMT.
HaichaoZhang,WeiXu,andHaonanYu. Policyexpansionforbridgingoffline-to-onlinereinforce-
mentlearning. InTheEleventhInternationalConferenceonLearningRepresentations,2023. URL
https://openreview.net/forum?id=-Y34L45JR6z.
15

PublishedasaconferencepaperatICLR2026
RuoqiZhang,ZiweiLuo,JensSjölund,ThomasBSchön,andPerMattsson. Entropy-regularized
diffusion policy with Q-ensembles for offline reinforcement learning. In Neural Information
ProcessingSystems(NeurIPS),2024.
Shiyuan Zhang, Weitong Zhang, and Quanquan Gu. Energy-weighted flow matching for offline
reinforcementlearning. InTheThirteenthInternationalConferenceonLearningRepresentations,
2025. URLhttps://openreview.net/forum?id=HA0oLUvuGI.
HanZheng,XufangLuo,PengfeiWei,XuanSong,DongshengLi,andJingJiang. Adaptivepolicy
learningforoffline-to-onlinereinforcementlearning. InProceedingsoftheAAAIConferenceon
ArtificialIntelligence,volume37,pp.11372–11380,2023.
ZhiyuanZhou,AndyPeng,QiyangLi,SergeyLevine,andAviralKumar. Efficientonlinereinforce-
mentlearningfine-tuningneednotretainofflinedata. InTheThirteenthInternationalConference
onLearningRepresentations,2025. URLhttps://openreview.net/forum?id=HN0CYZbAPw.
16

PublishedasaconferencepaperatICLR2026
A ADDITIONAL RESULTS
How robust is our method to data corruption? We study how robust QAM-EDIT is to data
corruptions. Inparticular,wetakethenoisy(formanipulationtasks)andstitch(fornavigation
tasks)datasetsfromOGBench.Thenoisy-styledatasetswerecollectedbyexpertpolicieswithlarger,
uncorrelatedGaussiannoise,resultinginbroaderstatecoveragebutagreaterlearningchallenge. The
stitch-styledatasetswerecollectedbythesameexpertpoliciesastheoriginalnavigation-style
datasets(whatweuseinallourotherexperiments),butthetrajectoriesaremuchshortersegments
(travelingupto4cellsinthemaze). Thesevariantsstresstestthealgorithm’sabilitytolearnfrom
noisytrajectoriesand‘stitch’shorttrajectorysegments. Weevaluateourmethodandcompareit
againstarepresentativesetofbest-performingbaselines. Weusethesamehyperparametersfrom
our main experiments for each domain and report the results in Figure 4. For locomotion tasks,
we observe almost no performance difference when switching from navigate-style to stitch-
styledatasets. Formanipulationtasks,ourmethodexhibitsstrongrobustnessagainstactionnoise.
In particular, while all our baselines (except BAM) fail completely on the cube-triple-noisy
environments,ourmethodsuffersonlyaminorperformancedrop.
hm-navigate al-navigate scene-play p33-play c2-play c3-play
100
75
50
25
0
hm-stitch al-stitch scene-noisy p33-noisy c2-noisy c3-noisy
100
75
50
25
0
0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50 0 10 20 30 40 50
Environment Steps (×104)
erocS
detagerggA
QAM-E BAM FQL DSRL FEdit QSM ReBRAC
Figure4: Dataqualityanalysis(12seeds). Top: performanceontheoriginal{navigate/play}-
styledatasetsweuseinourmainexperiments;Bottom: performanceonthe{stitch/noisy}-style
datasets. Each subplot reports the aggregated score over 5 tasks in each domain. For results on
individualtasksandfulltrainingcurvesoffline,seeFigure7below.
B FULL RESULTS
We provide full training curves and result table for all methods and tasks individually. Figure 5
showsboththeofflinephase(until1Msteps)andtheonlinephase(after1Msteps). Table2reports
theperformanceattheendofthe1M-stepofflinetraining. Thehyperparameterscanbefoundin
SectionF.Figure6showsthefulltrainingcurvesforoursensitivityanalysis.
C ADDITIONAL DISCUSSIONS FOR RELATED WORK
Diffusionandflow-matchingwithguidance. Diffusionandflow-matchingmodelshavebeenused
forgeneratingdatawithdifferentmodalitiesrangingfromimages(Rombachetal.,2022),videos(Ho
etal.,2022),andtext(Louetal.,2024). Inmostapplications,thegenerativemodelstrainedonlarge-
scaleunlabeleddatadonotprovidehigh-qualitysampleswhenconditionedonsomecontext(e.g.,
languagedescription),andacommonpracticeistoaugmentthesamplingprocesswithclassifier
guidance/classifier-freeguidance(Dhariwal&Nichol,2021;Ho&Salimans,2022),withthegoalof
aligningthesamplingdistributionbetterwiththeposteriordistributionconditionedonthecontext.
However,mostoftheguidancemethodssufferfromabiasproblemthatistrickytotackle,stemming
fromthefactthatsimplyaddingorinterpolatingtwodiffusion/flow-matchingsamplingprocesses
17

PublishedasaconferencepaperatICLR2026
doesnotleadtothecorrectcompositedistributioningeneral(Duetal.,2023;Bradley&Nakkiran,
2024). OnesolutionistouseLangevindynamicssamplingapproaches(Song&Ermon,2019)where
onlythescorefunctionforthenoise-freedistributionisrequired,buttheyhavebeenknowntounder-
performdiffusion/flowmodelsduetothechallengeofaccuratelyestimatingthescorefunctionsin
low-densityregions(Song&Ermon,2020). Sincethen,alineofworkhasproposedsolutionsto
generatethecorrectcompositedistribution. Duetal.(2023),Phillipsetal.(2024),Thorntonetal.
(2025),Singhaletal.(2025)andSkretaetal.(2025)proposetouseSequentialMonteCarlo(SMC)
thatusesresamplingprocedurestoleverageadditionaltest-timecomputetocorrectsuchbias. Rather
thancorrectingthedistributionattest-time,Domingo-Enrichetal.(2025)andHavensetal.(2025)
takeadifferentperspectivebyformulatingitasastochasticoptimalcontrol(SOC)objectivethat
can be efficiently optimized as a fine-tuning process while providing a guarantee that the model
convergestothecorrectdistributionattheoptimum. Theflow/diffusionpolicyoptimizationproblem
inactor-criticRLmethodssharesasimilaritytotheaforementionedclassifier/classifier-freeguidance
probleminthegenerativemodelingliteraturewherethecriticfunctionservesastheguidancetothe
generativepolicymodel. Thisallowsourmethodtobuilddirectlyontopofthealgorithmdeveloped
byDomingo-Enrichetal.(2025)whileenjoyingtheguaranteethatthepolicyconvergestoanoptimal
| prior-regularizedsolution(i.e.,π |     |     |     |     | ∝π exp(Q(s,a))). |     |     |     |     |
| -------------------------------- | --- | --- | --- | --- | ---------------- | --- | --- | --- | --- |
β
CEP(Luetal.,2023a)andCFGRL(Fransetal.,2025). Bothofthembuildofffromtheideaof
classifier/classifier-freeguidance,whichcombinesthedenoisingstepofabasediffusion/flowpolicy
tothedenoisingstepofatiltdistribution.
CEP(diffusion): logπ(s,a t ,t)←αlogπ β (s,a t ,t)+(1−α)Q(s,a t ,t) (32)
|     |     | CFGRL(flow): |     | f(s,a | ,t)←αf | (s,a ,t)+(1−α)f |     | (s,a ,t) | (33) |
| --- | --- | ------------ | --- | ----- | ------ | --------------- | --- | -------- | ---- |
|     |     |              |     |       | t      | β t             |     | o=1 t    |      |
(cid:2) eQ(s,a)(cid:3)
whereQ(s,a ,t)←logE isthescoreoftheBoltzmanndistribution(i.e.,∝eQ(s,a))at
|     |     | t   |     | at|a |     |     |     |     |     |
| --- | --- | --- | --- | ---- | --- | --- | --- | --- | --- |
denoisingtimetandf isthevelocityfieldofthepolicythatisconditionedonanoptimalityvariable,
o
abinaryindicatorofwhetherthepolicyis‘optimal’(o=1meansitis). CEPaimsatapproximating
|     |       | )α(eQ(s,a))(1−α)whereasCFGRLaimsatapproximatingπ |     |     |     |     |     | )α(π )(1−α). |     |
| --- | ----- | ------------------------------------------------ | --- | --- | --- | --- | --- | ------------ | --- |
| π   | ∝(π β |                                                  |     |     |     |     |     | ∝(π β o=1    |     |
However,asdiscussedinmanypriorwork(Duetal.,2023;Bradley&Nakkiran,2024),evenwhen
boththedenoisingstepsareexact(logπ(s,a ,t)fordiffusionandf(·,·,t)forflow),thedenoising
t
processthatusesasummationofthemdoesnotleadtothecorrectdistribution:
|     |     |     | ∇ at logπ(a |     | t |s)̸=∇ at | logπ β (a t |s)+τ∇ | at  | Q(s,a t ). | (34) |
| --- | --- | --- | ----------- | --- | ----------- | ------------------ | --- | ---------- | ---- |
DAC(Fangetal.,2025b). Diffusionactorcriticusesthediffusionformulationwherethegoalis
tofindapolicythatsatisfiesπ(·|s)∝π (·|s)eQ(s,·). However,theirtrainingobjectiveisderived
β
basedontheassumptionthat
|     |     |     | ∇ logp | (a  | |s)≈∇ | logp (a |s)+τ∇ |     | Q (s,a ), | (35) |
| --- | --- | --- | ------ | --- | ----- | -------------- | --- | --------- | ---- |
|     |     |     | at     | t   | t at  | β t            | at  | t t       |      |
andadditionally
|     |     |     |     |     | ∇ at Q t (s,a | t )≈∇ at Q(s,a | t ). |     | (36) |
| --- | --- | --- | --- | --- | ------------- | -------------- | ---- | --- | ---- |
Whiletheseassumptionsprovideaconvenientapproximationoftheobjectivefunction,theydonot
provideguaranteesonwherethepolicyconvergestoattheoptimum.
| D   | DOMAIN |     | AND EXPERIMENT |     | DETAILS |     |     |     |     |
| --- | ------ | --- | -------------- | --- | ------- | --- | --- | --- | --- |
We consider 10 domains in our experiments. The dataset size, episode length, and the action
dimensionforeachdomainareavailableinTable3. Foreachmethodandeachtask,werun12seeds.
All plots and tables report the means with 95% confidence intervals computed via bootstrapping
using5000samples. AllourexperimentsarerunonNVIDIARTX-A5000GPUsandourcodeis
writteninJAX(Bradburyetal.,2018). Eachcompleteoffline-to-onlineexperimentruntakesaround
3hours. ToreproduceallourresultsinTable1andFigure2,weestimatethatitwouldtakearound
|                   | 5                                    | ×   | 17                                   | × 50                                 | × 12                                 | =51000GPUhours. |     |     |     |
| ----------------- | ------------------------------------ | --- | ------------------------------------ | ------------------------------------ | ------------------------------------ | --------------- | --- | --- | --- |
|                   | (cid:124)(cid:123)(cid:122)(cid:125) |     | (cid:124)(cid:123)(cid:122)(cid:125) | (cid:124)(cid:123)(cid:122)(cid:125) | (cid:124)(cid:123)(cid:122)(cid:125) |                 |     |     |     |
| hourspersinglerun |                                      |     | #ofmethods                           | #oftasks                             | #ofseeds                             |                 |     |     |     |
18

PublishedasaconferencepaperatICLR2026
E BASELINES
In this section, we describe in detail how each of our baselines is implemented. In all the loss
functions below, unless specified otherwise, s,a,r,s′ are assumed to be sampled from D and
includedaspartoftheexpectationevenwhenitisnotexplicitlywrittenundertheexpectation(i.e.,
E [·]:=E [·]).
z∼N (s,a,r,s′)∼D,z∼N
1. Backprop-based.
FBRACisabaselineconsideredinFQL(Parketal.,2025c)asaflowcounterpartofdiffusionQ-
learning(DQL)(Wangetal.,2023),wherethemulti-stepflowpolicyisdirectlyoptimizedagainst
theQ-functionwithbackpropagationthroughtime(BPTT).InadditiontomaximizingtheQ-value,
FBRACalsohasabehaviorcloningtermwheretheflowpolicyistrainedwiththestandardflow-
matchingobjectiveonthedatasetactionswithaBCcoefficientα.
Weimplementthisbaselinebytrainingaflow-matchingpolicywiththefollowingloss:
L (θ)=αL (θ)+L (θ), (37)
FBRAC FM BPTT
whereL isthestandardflow-matchinglossthatclonesthedatabehavior(i.e.,Equation(17))and
FM
  (cid:34) T−1 (cid:35)1 
(cid:88)
L
BPTT
(θ)=−E a0=z∼N(0,IA)Q ϕs,Clip z+h f
θ
(s,ak−1,kh) , (38)
k=0 −1
whereClip[·]b isanelement-wiseclippingfunctionthatmakessuretheactionsgeneratedfromthe
a
flowmodelf arewithinthevalidrange[−1,1]and{ai} isthediscreteapproximationoftheODE
θ i
trajectoryusingEuler’smethodwithastepsizeofh=1/T:
ai+1 :=ai+hf (s,ai−1,ih),∀i∈{0,1,··· ,T}. (39)
θ
Weuse
(cid:34) T−1 (cid:35)1
(cid:88)
ODE(f (s,·,·),z):=Clip z+h f (s,ai−1,ih) (40)
θ θ
i=0 −1
astheabbreviationfortherestofthissection,andadditionallyuseπ todenotethedistributionof
fθ
actionsgeneratedbyf .
θ
ThecriticlossisthestandardTDbackup:
L(ϕ)=E
z∼N
(cid:2) (Q
ϕ
(s,a)−r−Q ϕ¯(s′,ODE(f
θ
(s′,·,·),z))2(cid:3) (41)
Inpractice,wealsouseK =10criticfunctionsandpessimistictargetvaluebackupasdescribedin
Equation(26)andthepolicyweusetointeractwiththeenvironmentisπ .
fθ
FQL(Parketal.,2025c)distillsamulti-stepflowpolicyintoaone-steppolicytoavoidBPTT.
Thisbaselineisimplementedbytrainingabehaviorcloningflow-matchingpolicy(i.e.,f : S ×
θ
RA×[0,1]→RA),anda1-stepdistillednoise-conditionedpolicy(i.e.,Ω :S×RA →RA):
ω
L (θ,ω)=L (θ)+L (ω) (42)
FQL FM onestep
whereL (θ)isthestandardflow-matchingloss(i.e.,Equation(17))and
FM
L (ω)=E (cid:2) α∥Ω (s,z)−ODE(f (s,·,·),z)∥2−Q(s,Ω (s,z)) (cid:3) (43)
onestep z∼Z ω θ 2 ω
whereαistheBCcoefficientthatcontrolshowclosethe1-stepdistilledpolicyshouldberelativeto
theBCpolicyπ . Finally,thecriticlossisthestandardTDbackup:
fθ
L(ϕ)=E
z∼N
(cid:2) (Q
ϕ
(s,a)−r−Q ϕ¯(s′,Ω
ω
(s′,z))2(cid:3) (44)
Inpractice,wealsouseK = 10criticfunctionsandpessimistictargetvaluebackupasdescribed
inEquation(26)andthepolicyweusetointeractwiththeenvironmentisπ wheretheactionis
Ωω
sampledbyfirstdrawingaGaussiannoisez ∼N andthenobtainingtheactionbyrunningthrough
theone-stepdistilledmodel: a=Ω (s,z).
ω
19

PublishedasaconferencepaperatICLR2026
2. Directlyusingtheactiongradientofthecritic(i.e.,∇ Q(s,a))withapproximations.
a
QSM(Psenkaetal.,2024b)usestheactiongradientofthecritictotrainadiffusionmodelsuchthat
itcanreconstructthepolicythatfollowstheBoltzmanndistributionoftheQ-function:
π(·|s)∝exp(τQ (s,·)). (45)
ϕ
Toapproximatethescoreoftheintermediateactions,∇ logπi(ai |s),QSMdirectlyusesthecritic
ai
evaluatedatai:
∇ logπi(ai |s)≈τ∇ Q (s,ai) (46)
ai ai ϕ
√ √
whereai = αia+ 1−αiεwithε∼N and{α0,··· ,αT−1}beinganydiffusionschedulewith
thenumberofdiffusionstepsofT. Foralldiffusionmethodsinthispaper,wefollowHansen-Estruch
etal.(2023)tousethevariancepreservingdiffusionschedule:
(cid:18) (cid:19)
b (b −b )(2i+1)
βi =1−exp − min − max min , (47)
T 2T2
i
(cid:89)
αi = (1−βj), (48)
j=0
foralli∈{0,1,··· ,T −1}withb =0.1,b =10andT beingthenumberofdiffusionsteps.
min max
Totrainthediffusionmodel,QSMusesthefollowinglossfunction:
L (θ)=E (cid:2) ∥−τ∇ Q (s,ai)−f (s,ai,i)∥2(cid:3) , (49)
QSM ε∼N,i∼U{0,···,T−1} a ϕ θ 2
√ √
whereagainai = αia+ 1−αiε.Inpractice,wefindthatusing∇
a
Q ϕ¯(s,ai)(theactiongradient
ofthecriticnetwork)helpslearningstability,soweusethatinstead.
ToadoptQSMintotheoffline-to-onlineRLsetting,weadditionallyaugmentthelossfunctionwith
thestandarddiffusionloss(Hoetal.,2020)asthebehaviorregularization:
L (θ)=E (cid:2) ∥ε−f (s,ai,i)∥2(cid:3) . (50)
DDPM ε∼N,i∼U{0,···,T−1} θ 2
Theoverallactorlossisthus
L(θ)=L (θ)+ηL (θ). (51)
QSM DDPM
QSMthenusesthestandarddiffusiondenoisingprocedure(withclippingtomakesuregenerated
actionsarewithin[−1,1]|A|):
(cid:34) 1 (cid:18) βi (cid:19) (cid:112) (cid:35)1
ai−1 ←Clip ai− √ f (s,ai,i) + βiεi , εi ∼N, (52)
(cid:112) θ
1−βi 1−αi
−1
where aT ∼ N. We denote Diff(f (s,·,·)) as the resulting a0 after going through the diffusion
θ
procedureaboveandπ :s(cid:55)→Diff(f (s,·,·))asthepolicythatgeneratesactionsusingf .
fθ θ θ
Thecriticlosscannowbedefinedasfollows:
L(ϕ)=E
z∼N
(cid:2) (Q
ϕ
(s,a)−r−Q ϕ¯(s′,a′ ∼π
fθ
(·|s′)))2(cid:3) (53)
Inpractice,wealsouseK =10criticfunctionsandpessimistictargetvaluebackupasdescribedin
Equation(26)andthepolicyweusetointeractwiththeenvironmentisπ .
fθ
DAC(Fangetal.,2025b)isanothermethodthatusesasimilarapproximationwithabehaviorprior
(i.e.,∇ logπi(ai |s)≈∇ logπi(ai |s)+τ∇ Q (s,ai)). Totrainthediffusionmodel,DAC
ai ai β ai ϕ
matchesf toalinearcombinationofε(behaviorcloning)and∇ Q(s,ai)(Q-maximization).
θ ai
L (θ)=E (cid:2) ∥ε−τ∇ Q (s,ai)−f (s,ai,i)∥2(cid:3)
DAC ε∼N,i∼U{0,···,T−1} ai ϕ θ 2
=E (cid:2) ∥ε−f (s,ai,i)∥2+η−1(f (s,ai,i)·∇ Q (s,ai)) (cid:3) +C,
ε∼N,i∼U{0,···,T−1} θ 2 θ ai ϕ
(54)
withη =2/τ. Inpractice,itisimplementedasacombinationof
L(θ)=E (cid:2) ∥(f (s,ai,i)·∇ Q (s,ai)) (cid:3) +ηL (θ) (55)
ε∼N,i∼U{0,···,T−1} θ ai ϕ DDPM
20

PublishedasaconferencepaperatICLR2026
DACusesthefollowingprocedure:
|     |       |       | (cid:20) |            |           |          | (cid:17)(cid:21)1 |     |     |      |
| --- | ----- | ----- | -------- | ---------- | --------- | -------- | ----------------- | --- | --- | ---- |
|     |       |       |          | 1 (cid:16) | (cid:112) |          |                   |     |     |      |
|     | aˆi−1 | ←Clip | √        | ai−        | 1−αif     | (s,ai,i) |                   |     |     | (56) |
θ
αi
|     |      |     | √    |        |                 |     |     | −1        |     |      |
| --- | ---- | --- | ---- | ------ | --------------- | --- | --- | --------- | --- | ---- |
|     |      | βi  | αi−1 |        | (cid:112)       |     |     | (cid:112) |     |      |
|     | ai−1 |     |      | aˆi−1+ | 1−βi(1−αi−1)ai+ |     |     | βiεi,     | εi  |      |
|     |      | ←   |      |        |                 |     |     |           | ∼N  | (57) |
1−αi
whereaT andaˆi−1canbeinterpretedasanapproximationofthedenoisedaction(e.g.,inthe
∼N
DDIMsampler(Songetal.,2020)). Thisapproximateddenoisedactionisfirstclippedtobewithin
[−1,1]|A|andthenusedtoreconstructai−1usingtheclosed-formGaussianconditionalprobability
distributionofp(ai−1 |a0 =aˆi−1,aT =a)(e.g.,Eq. (7)inHoetal.(2020)). Inpractice,DACalso
(cid:112) βiasthestandarddeviationforthisconditionaldistributioninsteadofthecorrectoneβ˜i
| uses |     |     |     |     |     |     |     |     |     | =   |
| ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
√
| √1−αi−1βiasanapproximation. |     |     |     |                                                      |     |     |     |     |     | (cid:112) |
| --------------------------- | --- | --- | --- | ---------------------------------------------------- | --- | --- | --- | --- | --- | --------- |
|                             |     |     |     | Thisiswhyintheexpressionabovethemultiplierbeforeεiis |     |     |     |     |     | βi.       |
1−αi
Thecriticlosscannowbedefinedasfollows:
|     |     | L(ϕ)=E |     | (cid:2) (Q | (s,a)−r−Q | ϕ¯(s′,a′ | ∼π  | (·|s′)))2(cid:3) | ,   | (58) |
| --- | --- | ------ | --- | ---------- | --------- | -------- | --- | ---------------- | --- | ---- |
|     |     |        | z∼N |            | ϕ         |          |     | fθ               |     |      |
where π is the policy that generates actions using the procedure above in Equation (56) and
fθ
Equation(57). Inpractice,wealsouseK =10criticfunctionsandpessimistictargetvaluebackup
asdescribedinEquation(26)andthepolicyweusetointeractwiththeenvironmentisπ fθ .
CGQLisanovelbaselinebuiltontopoftheideaofclassifierguidance(Dhariwal&Nichol,2021).
Inparticular,wecombinethevelocityfieldofabehaviorcloningflowpolicyandthegradientfieldof
theQ-functiontoformanewvelocityfieldthatapproximatesthevelocityfieldthatgeneratesthe
optimalbehavior-constrainedactiondistribution.
Morespecifically,weimplementthisbaselinebyinterpretingQ (s,·)asthescoreoftheoptimal
ϕ
|     |     |     |     | logπ⋆(· |     | π⋆(· |     | eτQϕ(s,·)). |     |     |
| --- | --- | --- | --- | ------- | --- | ---- | --- | ----------- | --- | --- |
entropy-regularized distribution | s) (where | s) ∝ The corresponding
velocityfieldthatgeneratesthisdistributionofactionscanbeobtainedthroughasimpleconversion
(e.g.,followingEquation4.79fromLipmanetal.(2024)):
|     |     |     |     |           | (1−t)τ∇ | a Q(s,a,t)+a |     |     |     |      |
| --- | --- | --- | --- | --------- | ------- | ------------ | --- | --- | --- | ---- |
|     |     |     | v   | (s,a,t):= |         |              |     | ,   |     | (59) |
|     |     |     | ϕ   |           |         |              | t   |     |     |      |
where
|     |     |     |       |       | 1             |     | (cid:104)  | (cid:105) |     |      |
| --- | --- | --- | ----- | ----- | ------------- | --- | ---------- | --------- | --- | ---- |
|     |     |     | Q(s,a | ,t):= | logE          |     | eτQϕ(s,a1) | ,         |     | (60) |
|     |     |     |       | t     | τ a1∼P(a1|at) |     |            |           |     |      |
is an approximation of the score of the distribution over the noisy intermediate actions. In the
classifierguidanceliterature,thescoreofthenoisyexamplesisapproximatedbythescoreofthe
noise-freeexamplesatthenoisyexamples(Dhariwal&Nichol,2021). Inoursettingthistranslatesto
|     |     |     |         |       | (1−t)τ∇ | a Q | ϕ (s,a t | )+a t. |     |      |
| --- | --- | --- | ------- | ----- | ------- | --- | -------- | ------ | --- | ---- |
|     |     |     | fˆ (s,a | ,t):= |         |     |          |        |     | (61) |
|     |     |     | ϕ       | t     |         |     | t        |        |     |      |
Empirically,bothversions(f andfˆ )performsimilarlyandweoptforasimplerdesignfˆasitdoes
|     |     |     | ϕ   | ϕ   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
notrequirelearningorapproximatingQ(s,a,t)forallu∈[0,1]. Finally,weaddthevelocityfield
| definedbyQ | ϕ   | directlytothebehaviorcloningvelocityfieldtoformourpolicy: |     |     |     |     |     |     |     |     |
| ---------- | --- | --------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | --- |
+ϑfˆ
|     |     |     |     |     | f =f |     | ,   |     |     | (62) |
| --- | --- | --- | --- | --- | ---- | --- | --- | --- | --- | ---- |
|     |     |     |     |     | β    | ϕ   |     |     |     |      |
wheref β istrainedwiththestandardflow-matchingloss(i.e.,L(β)=L FM (β))andϑisacoefficient
thatmodulatestheinfluenceoftheguidancethatwefindtobehelpful(e.g.,ϑ<1oftenworksbetter
| thanϑ=1). | Thecriticlossusesπ |     |     | tobackupthetargetQ-value: |     |     |     |     |     |     |
| --------- | ------------------ | --- | --- | ------------------------- | --- | --- | --- | --- | --- | --- |
v
|     |     | L(ϕ)=E |     | (cid:2) |           | ϕ¯(s′,ODE(f(s′,·,·),z))2(cid:3) |     |     |     |      |
| --- | --- | ------ | --- | ------- | --------- | ------------------------------- | --- | --- | --- | ---- |
|     |     |        |     | (Q      | (s,a)−r−Q |                                 |     |     | .   | (63) |
|     |     |        | z∼N | ϕ       |           |                                 |     |     |     |      |
Inpractice,wealsouseK = 10criticfunctionsandpessimistictargetvaluebackupasdescribed
inEquation(26)andthepolicyweusetointeractwiththeenvironmentisπ (generatedfromthe
v
| summationoff |     | andfˆ | ).  |     |     |     |     |     |     |     |
| ------------ | --- | ----- | --- | --- | --- | --- | --- | --- | --- | --- |
β ϕ
21

PublishedasaconferencepaperatICLR2026
CGQL-MSE/Linex. Alternatively,wecanapproximateQ inEquation(60)morecloselywitha
t
| trainingobjective. |       | Inparticular,weexplorethefollowingtworegressionobjectives: |     |                  |                |         |                    |     |     |           |
| ------------------ | ----- | ---------------------------------------------------------- | --- | ---------------- | -------------- | ------- | ------------------ | --- | --- | --------- |
|                    |       |                                                            |     | (cid:20)(cid:16) |                |         | (cid:17)2 (cid:21) |     |     |           |
|                    |       | (ζ)=E                                                      |     | Qˆ               |                |         |                    |     |     |           |
| MSE:               | L MSE | t∼U[0,1],z∼N                                               |     |                  | ζ (s,a t ,t)−Q | ϕ (s,a) |                    |     |     | (64)      |
|                    |       |                                                            |     | (cid:104)        |                |         |                    |     |     | (cid:105) |
|                    |       | (ζ)=E                                                      |     |                  | (s,a)−Qˆ       |         | ,t)))+τQˆ          |     |     |           |
Linex: L Linex t∼U[0,1],z∼N exp(τ(Q ϕ ξ (s,a t ξ (s,a t ,t) (65)
wherea :=(1−t)z+ta. TheoptimalsolutionofQˆ inEquation(64)isnotexactlythesameas
| t   |     |     |     |     | ζ   |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
thedesiredQ inEquation(60)butconstitutesalower-boundduetoJensen’sinequality:
ϕ
|     |     |            |     |         | 1        |             | (cid:104)  |     | (cid:105) |      |
| --- | --- | ---------- | --- | ------- | -------- | ----------- | ---------- | --- | --------- | ---- |
|     | Q⋆  | (s,a ,t)=E |     | [Q (s,a | )]≤ logE |             | eτQϕ(s,at) |     | .         | (66) |
|     | MSE | t          | z,t | ϕ       | t τ      | a1∼P(a1|at) |            |     |           |      |
ThesecondobjectiveresemblestheclassicLinexobjective(Parsian&Kirmani,2002)wherethe
optimalsolutionofQˆ
inEquation(65)isthesameasthedesiredQinEquation(60):
ζ
|     |     |       |           | 1    |             | (cid:104)  |     | (cid:105) |     |      |
| --- | --- | ----- | --------- | ---- | ----------- | ---------- | --- | --------- | --- | ---- |
|     |     | Q⋆    | (s,a ,t)= | logE |             | eτQϕ(s,a1) |     | .         |     | (67) |
|     |     | Linex | t         |      | a1∼P(a1|at) |            |     |           |     |      |
τ
AdiscussiononthiscanbefoundinMyersetal.(2025). Forcompleteness,wealsoshowthisbelow.
| Withoutlossofgenerality,wejustneedtoshowthatexp(y)=E[exp(x)]= |     |     |     |     |     |     |     | (cid:82) |     |     |
| ------------------------------------------------------------- | --- | --- | --- | --- | --- | --- | --- | -------- | --- | --- |
p(x)exp(x)dxisthe
uniqueminimumforthefollowinglossfunction:
(cid:90)
|     |     |     | L(y)= | p(x)[exp(x−y)+y]dx |     |     |     |     |     | (68) |
| --- | --- | --- | ----- | ------------------ | --- | --- | --- | --- | --- | ---- |
Takingthefirstandsecondderivativeswithrespecttoygives
dL
|     |     |     |     | =−exp(−y)E[exp(x)]+1 |     |     |     |     |     | (69) |
| --- | --- | --- | --- | -------------------- | --- | --- | --- | --- | --- | ---- |
dy
d2L
=exp(−y)E[exp(x)]
(70)
dy2
d2L
SettingEquation(69)givesy = logE[exp(x)]atwhichthesecondderivativeis1(i.e., = 1).
dy2
(s,a)−Qˆ
Furthermore,topreventtheexponentialblowupofexp(Q (s,a ,t)),wefollowMyers
|     |     |     |     |     |     | ϕ   | ξ   | t   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
etal.(2025)touseaHuber-stylelossthatlocallybehaveslikeaLinexlossbutwithalinearpenalty
| whentheexponentialtermistoolarge. |     |        |          | Inparticular,weusethefollowingloss: |     |           |       |     |     |      |
| --------------------------------- | --- | ------ | -------- | ----------------------------------- | --- | --------- | ----- | --- | --- | ---- |
|                                   |     |        | (cid:40) | (cid:104)                           |     | (cid:105) |       |     |     |      |
|                                   |     |        |          | E exp(∆)+τQˆ                        |     | (s,a ,t)  | , ∆<5 |     |     |      |
|                                   |     |        |          |                                     | ξ   | t         |       |     |     |      |
|                                   |     | L      | (ζ)=     |                                     |     |           |       |     |     | (71) |
|                                   |     | Linex+ |          | E[∆],                               |     |           |       |     |     |      |
∆≥5
(s,a)−Qˆ
| where∆=τ(Q | ϕ   |     | ξ (s,a t ,t)). |     |     |     |     |     |     |     |
| ---------- | --- | --- | -------------- | --- | --- | --- | --- | --- | --- | --- |
Inpractice,however,boththeMSEandLinexobjectives(L ,L )canstillbeunstableand
|     |     |     |     |     |     | Linex+ | MSE+ |     |     |     |
| --- | --- | --- | --- | --- | --- | ------ | ---- | --- | --- | --- |
InsteadoflearningQˆ
exhibithighvariances. ζ andQ ϕ separately,wefinditisoftenbettertodirectly
(s,a,t):S×A×[0,1]→Rasfollows:
| learnbothoftheminasinglenetworkQ |        |         |                | ϕ   |                                 |     |     |     |     |     |
| -------------------------------- | ------ | ------- | -------------- | --- | ------------------------------- | --- | --- | --- | --- | --- |
|                                  | L(ϕ)=E | (cid:2) | (Q (s,a,1)−r−Q |     | ϕ¯(s′,ODE(f(s′,·,·),z))2(cid:3) |     |     | +   |     |     |
|                                  |        | z∼N     | ϕ              |     |                                 |     |     |     |     |     |
(72)
|     |     | ϱE  |              | (cid:2) |                     |     | ϕ¯(s,a,1))2(cid:3) |     |     |     |
| --- | --- | --- | ------------ | ------- | ------------------- | --- | ------------------ | --- | --- | --- |
|     |     |     | t∈U[0,1],z∼N | (Q      | ϕ (s,(1−t)z+ta,t)−Q |     |                    |     | ,   |     |
whereϱisthecoefficientthatbalancestheTDbackupforQ (s,a,1)andthenoisytargetregression
ϕ
forQ (s,a,t<1). WithQ (s,·,t),wecandefineourvelocityfield(whichisalsousedastheTD
| ϕ   |     | ϕ   |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
backupabove)as
|     |     |          |           |     |            | τ∇ Q | (s,a ,t)+a |     |     |      |
| --- | --- | -------- | --------- | --- | ---------- | ---- | ---------- | --- | --- | ---- |
|     | f   | :=f +ϑfˆ | , wherefˆ |     | (s,a ,t):= | a    | ϕ t        | t,  |     | (73) |
|     |     | β        | ϕ         | ϕ   | t          |      |            |     |     |      |
t
andϑagainmodulatestheguidancestrength.
3. Directlyusingthecriticvalue(i.e.,Q(s,a)).
FAWACisabaselineconsideredinFQL(Parketal.,2025c)whereitusesAWRtotraintheflow
policysimilartoQIPO(Zhangetal.,2025).
22

PublishedasaconferencepaperatICLR2026
Weimplementitbytrainingaflow-matchingpolicywiththeweightedflow-matchingloss:
|     |     | L     | (θ)=w˜(s,a)L |     | (θ)          |         |                              |     |     |     | (74) |
| --- | --- | ----- | ------------ | --- | ------------ | ------- | ---------------------------- | --- | --- | --- | ---- |
|     |     | FAWAC |              |     | FM           |         |                              |     |     |     |      |
|     |     |       |              |     |              | (cid:2) | (s,(1−t)z+ta,t)−z+a∥2(cid:3) |     |     |     |      |
|     |     |       | =w˜(s,a)E    |     |              | ∥f      |                              |     |     |     | (75) |
|     |     |       |              |     | t∼U[0,1],z∼N |         | θ                            |     |     | 2   |      |
|     |     |       | (cid:0)      |     |              | (cid:1) |                              |     |     |     |      |
wherew˜(s,a)=min eτ(Qϕ(s,a)−Vξ(s)),100.0 . Theinversetemperatureparameterτ controlshow
sharpthepriorregularizedoptimalpolicydistributionis.
ThecriticfunctionQ ϕ (s,a)istrainedwiththestandardTDbackupandthevaluefunctionV ξ (s)
regressestothesametarget:
|     |     |        |     | (cid:2)    |           |                                 | ϕ¯(s′,ODE(f(s′,·,·),z))2(cid:3) |     |     |     |      |
| --- | --- | ------ | --- | ---------- | --------- | ------------------------------- | ------------------------------- | --- | --- | --- | ---- |
|     |     | L(ϕ)=E |     | (Q         | (s,a)−r−Q |                                 |                                 |     |     |     | (76) |
|     |     |        |     | z∼N        | ϕ         |                                 |                                 |     |     |     |      |
|     |     | L(ξ)=E |     | (cid:2) (V | (s)−r−Q   | ϕ¯(s′,ODE(f(s′,·,·),z))2(cid:3) |                                 |     |     |     | (77) |
|     |     |        |     | z∼N        | ξ         |                                 |                                 |     |     |     |      |
ThesecondlinecanalsobealternativelyimplementedbyregressingtothecriticfunctionQ(s,a)
directly. Weimplementitinthisparticularwaybecausewecanre-usetheQ-targetcomputed.
Inpractice,wealsouseK =10criticfunctionsandpessimistictargetvaluebackupasdescribedin
| Equation(26)andthepolicyweusetointeractwiththeenvironmentisπ |     |     |     |     |     |     |     |     | fθ . |     |     |
| ------------------------------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- | --- |
4. Post-processing-based.
FEditisabaselinethatusesthepolicyeditfromarecentoffline-to-onlineRLmethodconceptually
similartoEXPO(Dongetal.,2025). WeimplementaGaussianeditpolicyontopofaBCflow
policyratherthanadiffusionpolicyusedinEXPO.EXPOalsousesthestandardsample-and-rank
trickwhereitsamplesmultipleactionsandranksthembasedonthevalue. Tokeepcomputational
costdownandcomparisonsfairtoothermethods,weonlyuseasingleeditedactionforbothvalue
backupandevaluation.
×RA×[0,1]→RA),
| Weimplementthisbaselinebytrainingaflow-matchingpolicy(i.e.,f |     |     |     |     |     |     |     |     | :S  |     |     |
| ------------------------------------------------------------ | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
θ
anda1-stepGaussianeditpolicy(i.e.,π :S×A→∆ )implementedwithanentropyregularized
|                                |       |         |     |       | ω                                       |      | A      |      |           |        |      |
| ------------------------------ | ----- | ------- | --- | ----- | --------------------------------------- | ---- | ------ | ---- | --------- | ------ | ---- |
| SACpolicy(Haarnojaetal.,2018). |       |         |     |       | Thelossfunctioncanbedescribedasfollows: |      |        |      |           |        |      |
|                                | L     | (θ,ω)=L |     | (θ)+L |                                         | (ω), | s.t. E | [H(π | (·|s))]≥H |        |      |
|                                | FEdit |         | FM  |       | Gaussian                                |      | s∼D    | ω    |           | target | (78) |
whereL isthestandardflow-matchinglossthatclonesthedatabehavior(i.e., Equation(17)),
FM
H isthetargetentropythattheGaussianpolicyisconstrainedtobeabove,and
target
|     |     |          |       |                   |     | (cid:104) |              |          |     | (cid:105) |      |
| --- | --- | -------- | ----- | ----------------- | --- | --------- | ------------ | -------- | --- | --------- | ---- |
|     |     | L        | (ω)=E |                   |     |           | −Q (s,Clip[σ | ·∆a+a˜]1 |     | )         | (79) |
|     |     | Gaussian |       | ∆a∼πω(·|s,a˜),z∼N |     |           | ϕ            | a        |     | −1        |      |
wherea˜=ODE(f (s,·,·),z)andClip[·]b isanelement-wiseclippingfunctionthatmakessurethe
|     |     | θ   |     |     | a   |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
actionsarewithinthevalidrange[−1,1].
Intuitively,theGaussianSACpolicyeditsthebehaviorflowpolicybymodifyingitsoutputaction
whereσ isthehyperparameterthatcontrolshowmuchtheoriginalbehavioractionscanbeedited.
a
ThecriticlossisthestandardTDbackup:
|     |        |     |                      |     | (cid:104)      |     |                  |     |       | (cid:105) |      |
| --- | ------ | --- | -------------------- | --- | -------------- | --- | ---------------- | --- | ----- | --------- | ---- |
|     | L(ϕ)=E |     |                      |     |                |     | ϕ¯(s′,Clip[a˜′+σ |     | ·∆a′] | 1 )2      |      |
|     |        |     | z∼N,∆a′∼πω(·|s′,a˜′) |     | (Q ϕ (s,a)−r−Q |     |                  |     | a     |           | (80) |
−1
|     |     | a˜′ |     | (s′,·,·),z). |     |     |     |     |     |     |     |
| --- | --- | --- | --- | ------------ | --- | --- | --- | --- | --- | --- | --- |
where again = ODE(f θ In practice, we also use K = 10 critic functions and
pessimistictargetvaluebackupasdescribedinEquation(26)andthepolicyweusetointeractwith
theenvironmentisacombinationoftheBCpolicyπ andtheGaussianeditpolicy. Wefirstsample
fθ
z ∼N andthenrunitthroughtheBCflowpolicytoobtainaninitialactiona˜←ODE(f (s,·,·),z)
θ
andthenboththeinitialactionandthestatearefedintotheeditpolicytogeneratethefinalaction
| a←a˜+σ | a   | ·∆awhere∆a∼π |     | ω (·|s,a˜). |     |     |     |     |     |     |     |
| ------ | --- | ------------ | --- | ----------- | --- | --- | --- | --- | --- | --- | --- |
DSRL(Wagenmakeretal.,2025)isarecentlyproposedmethodthatperformsRLdirectlyinthenoise-
spaceofapre-trainedexpressiveBCpolicy(flowordiffusion). Weusetheflow-matchingversionof
DSRLasourmethodisalsobasedonflow-matchingpolicies. TheoriginalDSRLimplementation
doesnotfine-tunetheBCpolicyduringonlinelearningwhileallourbaselinesdofine-tunetheBC
policyonline.Tomakethecomparisonfair,wemodifytheDSRLimplementationsuchthatitalsofine-
tunestheBCpolicy. Oneadditionalimplementationtrickthatallowsthismodificationtoworkwell
istheuseofatargetpolicynetworkforthenoise-spacepolicy. Ingeneral,wefindthatfine-tuningthe
BCpolicyyieldsbetteronlineperformance,soweadoptthisnewdesignofDSRLinourexperiments.
23

PublishedasaconferencepaperatICLR2026
|     |     |     |     |     |     |     | ×RA |     | RA), |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---- | --- |
More specifically, we train a flow-matching policy (i.e., f : S ×[0,1] → and a 1-
θ
stepGaussianeditpolicy(i.e.,π :S×A→∆ )implementedwithanentropyregularizedSAC
|                             |     |       | ω                                       |     | A         |        |           |     |        |      |
| --------------------------- | --- | ----- | --------------------------------------- | --- | --------- | ------ | --------- | --- | ------ | ---- |
| policy(Haarnojaetal.,2018). |     |       | Thelossfunctioncanbedescribedasfollows: |     |           |        |           |     |        |      |
| L (θ,ω)=L                   |     | (θ)+L |                                         |     | (ω), s.t. | E [H(π | (·|s))]≥H |     |        | (81) |
| DSRL                        |     | FM    | LatentGaussian                          |     |           | s∼D    | ω         |     | target |      |
whereL isthestandardflow-matchinglossthatclonesthedatabehavior(i.e., Equation(17)),
FM
H isthetargetentropythattheGaussianpolicyisconstrainedtobeabove,and
target
|     |     |     |                | (ω)=E |           | (cid:2) −Qz(s,z) | (cid:3) |     |     |      |
| --- | --- | --- | -------------- | ----- | --------- | ---------------- | ------- | --- | --- | ---- |
|     |     | L   | LatentGaussian |       | z∼πω(·|s) |                  |         |     |     | (82) |
ψ
whereQz(s,z)isadistilledcriticfunctioninthenoisespacethatisregressedtotheoriginalcritic
ψ
function,Q (s,a):
ϕ
|     |     | L(ψ)=E | (cid:2) | (Qz     |          | θ¯(s,·,·),z))2(cid:3) |     |     |     |      |
| --- | --- | ------ | ------- | ------- | -------- | --------------------- | --- | --- | --- | ---- |
|     |     |        |         | (s,z)−Q | (s,ODE(f |                       |     | .   |     | (83) |
|     |     |        | z∼N     | ψ       | ϕ        |                       |     |     |     |      |
Intuitively,DSRLdirectlylearnsapolicyinthenoisespacebyhill-climbingadistilledcriticthatalso
operatesinthenoisespace. Finally,thecriticlossfortheoriginalcriticfunctionintheactionspaceis
|     |        |            | (cid:2) |              |     |             | θ¯(s′,·,·),z))2(cid:3) |     |     |      |
| --- | ------ | ---------- | ------- | ------------ | --- | ----------- | ---------------------- | --- | --- | ---- |
|     | L(ϕ)=E |            |         | (Q (s,a)−r−Q |     | ϕ¯(s′,ODE(f |                        |     |     | (84) |
|     |        | z∼πω(·|s′) |         | ϕ            |     |             |                        |     |     |      |
WeuseK =10criticfunctionsandpessimistictargetvaluebackupasdescribedinEquation(26).
ThepolicyweusetointeractwiththeenvironmentisacombinationoftheBCpolicyπ andthe
fθ
Gaussiannoise-spacepolicy.Wefirstsamplez ∼π (·|s)andthenrunitthroughtheBCflowpolicy
ω
toobtainthefinalactiona←ODE(f θ (s,·,·),z). Oneimportantimplementationdetailforstability
intheoffline-to-onlinesettingistousethetargetnetworkfortheBCflowpolicyf θ¯(insteadoff ).
θ
Withoutit,DSRLcanbecomeunstablesometimeswhentheBCflowpolicychangestoofastonline.
IFQLisabaselineconsideredinFQL(Parketal.,2025c)asaflowcounterpartofimplicitdiffusion
Q-learning(IDQL)(Hansen-Estruchetal.,2023), whereIQL(Kostrikovetal.,2022)isusedfor
valuelearningandthepolicyextractionisdonebysamplingmultipleactionsfromabehaviorcloning
diffusionpolicyandselectingtheonethatmaximizestheQ-functionvalue.
Morespecifically,wetrainacriticfunctionQ (s,a)andavaluefunctionV (s)withimplicitvalue
|     |     |     |     |     | ϕ   |     |     | ξ   |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
backup:
|         |          |     | L(ϕ)=(Q                                  | (s,a)−r−V |              | (s′))2 |     |     |     |      |
| ------- | -------- | --- | ---------------------------------------- | --------- | ------------ | ------ | --- | --- | --- | ---- |
|         |          |     |                                          | ϕ         |              | ξ      |     |     |     | (85) |
|         |          |     | L(ξ)=F                                   | κ         | (Q ϕ¯(s,a)−V | (s))   |     |     |     | (86) |
|         |          |     |                                          | e xp      |              | ξ      |     |     |     |      |
| whereFκ | (u)=|κ−I |     | |u2istheexpectileregressionlossfunction. |           |              |        |     |     |     |      |
u<0
exp
Ontopofthat,wealsouseK =10criticfunctionsandpessimistictargetvaluebackupasdescribed
inEquation(26)fortrainingthevaluefunctionV (s). ToextractapolicyfromQ (s,a),IFQLuses
|     |     |     |     |     | ξ   |     |     |     | ϕ   |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
rejectionsamplingwithabasebehaviorcloningflowpolicythatistrainedwiththestandardflow-
Inparticular,theoutputactiona⋆forsisselectedasthefollowing:
matchingobjective.
a⋆
|     |     | ←argmax |     | Q(s,a | i ), | a 1 ,··· ,a N | ∼π fβ (·|s). |     |     | (87) |
| --- | --- | ------- | --- | ----- | ---- | ------------- | ------------ | --- | --- | ---- |
a1,···,aN
5. Gaussian.
RLPD(Balletal.,2023)isastrongoffline-to-onlineRLmethodthattrainsaSACagentfromscratch
onlinewitha50/50samplingscheme(i.e.,50%oftrainingexamplesinabatchcomefromtheoffline
datasetwhereastheother50%oftrainingexamplescomefromtheonlinereplaybuffer). Inaddition
tothestandardRLPDupdate,wealsoaddabehaviorcloning(BC)losswhichwefindtoimprove
theperformancefurther. WetuneovertheBCcoefficient(α)andreportthevalueweuseforeach
domaininTable5.
ReBRAC(Tarasovetal.,2024)isastrongofflineRLmethodthattrainsaTD3(Fujimotoetal.,2018)
agentwithbehaviorcloningloss. Inpractice,wefindtwohyperparameterstoimpactperformance
themost. Thefirsthyperparameterisαwhichcontrolsthestrengthofthebehaviorcloningloss. The
secondhyperparameterisσwhichcontrolsthemagnitudeoftheGaussiannoiseaddedintheTD3
policy. Wesettheactionnoiseclipto0.5andtheactordelayto2,followingtheoriginalpaper.
24

PublishedasaconferencepaperatICLR2026
Algorithm1LearningprocedureinQAM.
Input: (s,a,s′,r): off-policytransitiontuple,f : behaviorvelocityfield,f fine-tunedvelocity
|         |                   | β   |     | θ   |     |
| ------- | ----------------- | --- | --- | --- | --- |
| field,Q | : criticfunction. |     |     |     |     |
ϕ
(cid:2) (cid:3)2
Optimizeϕw.r.tL(ϕ)= Q (s,a)−r−γQ ϕ¯(s′,a′ ∼π (·|s′)) ▷TDbackup
ϕ θ
a={a ,a ,··· ,a }←SDE(f (s,·,·)) ▷Memory-lessSDE;Equation(24)
| 0         | h 1 θ           |     |                                   |     |     |
| --------- | --------------- | --- | --------------------------------- | --- | --- |
| g˜ 1 ←−τ∇ | a1 Q ϕ (s,a 1 ) |     | ▷Computethecritic’sactiongradient |     |     |
g˜ ,g˜ ,··· ,g˜ ←LeanAdj(f (s,·,·),g˜ ,a) ▷Leanadjointstates;Equation(25)
| 0 h | 1−h β | 1   |     |     |     |
| --- | ----- | --- | --- | --- | --- |
(cid:13) (cid:13)2
Optimizeθw.r.tL(θ)= (cid:80) (cid:13)2(fθ(s,at,t)−fβ(s,at,t)) +σ g˜(cid:13) ▷Adjointmatching;Equation(21)
|     | t(cid:13) σt |     | t t(cid:13) |     |     |
| --- | ------------ | --- | ----------- | --- | --- |
2
| Output: | f ,Q |     |     |     |     |
| ------- | ---- | --- | --- | --- | --- |
θ ϕ
| F PSEUDOCODE | AND HYPERPARAMETERS |     |     |     |     |
| ------------ | ------------------- | --- | --- | --- | --- |
Whilemostmethodsshareacommonsetofhyperparameters(Table4),forafaircomparison,most
methods need to be tuned for each domain. We include the domain-specific hyperparameters in
Table5andtheirtuningrangesinTable6. Topickthehyperparameterforeachdomainforeach
method, we first run a sweep over all hyperparameters in the range (specified by Table 6), or all
combinationsofthemiftherearemultiplehyperparametersinvolved. Thehyperparametertuning
runsuse4seedsforeachmethodforeachhyperparameterconfigurationforeachofthetwotasks
perdomain. Forlocomotiondomains,weusetask1(thedefaulttask)andtask4. Formanipulation
domains, we use task 2 (the default task) and task 4. We use task 4 in addition to the default
task recommended by OGBench because we often find the combination of these two covers the
characteristics of each domain better. We then use the combined performance of the two tuning
tasksperdomainpermethodtopickthehyperparameterconfiguration. WeincludetheminTable5.
Finally,forallourmainresults,werunallmethodsonallfivetasksforeachdomainon12newseeds
(differentfromthetuningseeds). Wepickthehyperparameterrangesuchthatthetotalnumberof
tuningrunsissimilaracrossmethods. Toachievethis,weusethefollowingstrategy: Formethods
wheremorethanonehyperparameterneedstobetuned,weuseacoarserhyperparameterrange. For
methodswherethereisonlyonehyperparameter,weuseamorefine-grainedsweep.
| G THEORETICAL | GUARANTEES |     |     |     |     |
| ------------- | ---------- | --- | --- | --- | --- |
Proposition1(ExtensionofProposition7inDomingo-Enrichetal.(2025)toPolicyOptimiza-
| tion.) TakeL | (θ)inEquation(14),thereisauniquef |     | suchthat |     |     |
| ------------ | --------------------------------- | --- | -------- | --- | --- |
|              | AM                                |     | θ        |     |     |
∂
|     |     | L =0, |     |     | (88) |
| --- | --- | ----- | --- | --- | ---- |
∂f AM
θ
andforalls∈supp(D),
(·|s)eτQϕ(s,a).
π (·|s)∝π (89)
θ β
Proof. OurproofmainlyrewritestheassumptionsandthestatementofProposition7ofDomingo-
Enrichetal.(2025)inournotationwithasimpleextrastepthatextendsittothestate-conditioned
version(e.g.,forpolicyoptimization).
Wefirstdefine(fromEquation27inDomingo-Enrichetal.(2025))theresidualvelocityfieldas
(cid:115)
2
|     | f (s,a ,t):= | (f  | (s,a ,t)−f | (s,a ,t)). | (90) |
| --- | ------------ | --- | ---------- | ---------- | ---- |
|     | res t        | −β˙ | θ t β      | t          |      |
β (β α˙ /α )
t t t t t
Whiletheoriginalresultshowedforamoregeneralcasewithafamilyofα,β(andlateronσ),inour
workweassume
|     | α(t)=t,   |     |     |     | (91) |
| --- | --------- | --- | --- | --- | ---- |
|     | β(t)=1−t, |     |     |     | (92) |
(cid:112)
|     | σ(t)= | 2(1−t)/t. |     |     | (93) |
| --- | ----- | --------- | --- | --- | ---- |
25

PublishedasaconferencepaperatICLR2026
Thisallowsustosimplifytheexpressionforf as
res
(cid:114)
2t
f (s,a ,t)= (f (s,a ,t)−f (s,a ,t)) (94)
res t 1−t θ t β t
Then,werestatethedefinitionofb(fromEquation27inDomingo-Enrichetal.(2025)):
α˙
b(s,a ,t)=2(f (s,a ,t)+f (s,a ,t))− ta −σ(t)f (s,a ,t) (95)
t β t θ t α t res t
t
=2(f (s,a ,t)+f (s,a ,t))−a /t−2f (s,a ,t) (96)
β t θ t t θ t
=2f (s,a ,t)−a /t (97)
β t t
Wecannowrewriteour‘lean’adjointstatedefinitionas
dg˜ =−g˜⊤∇ [b(s,a ,t)], g˜ =−τ∇ Q (s,a ) (98)
t t at t 1 a ϕ 1
whichcoincideswiththedefinitioninEquation38inDomingo-Enrichetal.(2025),withf =0and
g(·)=−τQ (s,·)). Now,wecanrewriteouradjointmatchingobjectiveas
ϕ
(cid:104) (cid:105)
L (θ):=E L˜ (f ,{a } ) (99)
AM s∼D,{at}t AM θ t t
where
(cid:90) 1
L˜ (s,f ,{a } ):= ∥f (s,a ,t)+σ(t)g˜∥dt
AM θ t t res t t
0
1(cid:90) 1 (cid:13) (cid:13) (cid:114) 2t (cid:13) (cid:13) 2
= (cid:13) f (s,a ,t)+σ(t)g˜(cid:13) dt (100)
2 (cid:13) 1−t θ t t(cid:13)
0 (cid:13) (cid:13)
2
1(cid:90) 1
= ∥2f (s,a ,t)/σ(t)+σ(t)g˜∥2dt
2 θ t t 2
0
ComparingL˜ (s,f ,{a } )tothedefinitioninEquation37inDomingo-Enrichetal.(2025),they
AM θ t t
aredifferentbyonlyafactorof2conditionedonafixeds. Thus,theircriticalpointsarethesame.
ByapplyingProposition7inDomingo-Enrichetal.(2025),wecanconcludethatforafixeds,the
onlycriticalpointofthefollowinglossfunction,
(cid:104) (cid:105)
E L˜ (s,f ,{a } ) , (101)
{at}t AM θ t t
isf⋆(s,a ,t),thevelocityfieldthatgeneratesthefollowingdistribution,
t
π⋆(·|s)∝π (·|s)exp(τQ (s,·)). (102)
β ϕ
(cid:104) (cid:105)
Finally, sinceL (θ)isalinearcombinationofE L˜ (s,f ,{a } ) overdifferents, the
AM {at}t AM θ t t
critical point of L (f ) is simply the Cartesian product over the critical points for each s ∈
AM θ
(cid:104) (cid:105)
supp(D). SincethereisonlyonecriticalpointforeachE L˜ (s,f ,{a } ) ,L (f )also
{at}t AM θ t t AM θ
hasonlyonecriticalpointandcoincideswithf⋆(s,a ,t). Thisconcludesthattheonlycriticalpoint
t
ofL (f )resultsinvelocityfieldsthatsatisfy
AM θ
π⋆(·|s)∝π (·|s)exp(τQ (s,·)), ∀s∈supp(D). (103)
β ϕ
26

PublishedasaconferencepaperatICLR2026
ReBRAC FBRAC BAM FQL FAWAC CGQL CGQL-M CGQL-L DAC QSM DSRL FEdit IFQL QAM QAM-F QAM-E
task1 9[97,899] [00,0] 9[88,093] 9[89,396] [36,9] 6[49,376] 5[49,663] 3[31,947] 8[83,892] 8[79,794] 6[53,271] 6[60,773] 4[27,154] 7[67,785] 8[80,589] 8[83,791]
task2 8[85,891] [00,0] 6[54,065] 8[83,689] [01,2] 7[64,379] 4[45,954] 5[47,155] 7[67,175] 7[71,885] 7[68,582] 6[64,770] 1[10,419] 8[76,083] 6[59,468] 8[78,185]
task3 9[97,899] 1[5,220] 9[92,496] 5[48,968] 4[32,048] 9[89,194] 9[87,093] 7[75,982] 9[97,899] [998,1900] 8[77,185] 6[52,577] 5[44,463] 8[86,993] 9[93,697] 9[92,496]
antmaze-large
task4 9[92,495] [00,0] 8[83,588] 5[41,468] 1[15,820] 7[74,883] 7[75,881] 7[73,680] 9[88,194] 9[88,194] 1[5,382] 2[20,836] 2[20,529] 6[52,981] 8[76,186] 7[63,076]
task5 9[94,596] [00,0] 8[86,891] 8[83,688] 2[16,228] 7[69,581] 8[76,084] 7[75,881] 9[90,294] 9[94,697] 6[65,973] 6[56,369] 4[33,555] 8[86,991] 8[86,789] 8[79,387]
agg. (5tasks) 9[94,495] [12,4] 8[82,485] 7[72,679] 1[15,719] 7[73,680] 7[68,173] 6[62,567] 8[86,890] 9[88,092] 6[56,166] 5[53,862] 3[32,639] 8[78,184] 8[81,384] 8[80,386]
task1 3[31,641] [00,0] [03,9] [00,0] [00,0] [02,8] [00,0] [00,0] 5[45,361] 6[49,273] [00,0] [00,0] [00,0] [57,9] 1[8,115] [00,0]
task2 7[68,378] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [24,6] [00,0] [01,2] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0]
task3 1[9,138] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [01,2] [00,1] [00,0] [00,0]
antmaze-giant
task4 7[59,484] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,1] 1[5,129] 1[3,107] [12,4] 3[25,443] [05,15] [00,0]
task5 8[85,992] [00,0] [01,3] [00,0] [00,0] [00,0] 2[6,420] 1[0,216] 2[6,457] 5[36,877] [12,3] [00,0] [02,5] 4[29,968] 4[25,361] [06,16]
agg. (5tasks) 5[53,760] [00,0] [01,2] [00,0] [00,0] [00,2] [14,8] [13,6] 1[11,620] 2[19,429] [13,4] [12,3] [01,2] 1[14,822] 1[8,126] [01,3]
task1 3[27,850] 2[21,630] 4[47,952] 3[21,449] 1[16,821] 3[27,034] [18,17] 5[52,559] 8[77,793] 8[83,892] 4[32,964] [00,0] 8[84,688] 4[30,049] 3[20,246] 2[13,743]
task2 9[80,198] 7[75,882] 6[62,976] 9[91,598] 4[40,448] 7[75,882] [998,1900] 9[91,395] 9[94,697] 9[94,698] 9[88,193] 3[30,948] 9[90,295] 9[96,799] 9[97,899] [998,1900]
task3 8[62,398] 2[20,835] 7[72,579] 9[95,698] 2[18,023] 7[65,887] [00,1] 6[38,285] 9[85,296] 9[92,597] 3[22,650] [00,0] 9[91,395] 9[93,698] 9[94,597] 6[53,880]
humanoidmaze-medium
task4 3[20,754] [13,5] 2[18,225] 1[4,246] [01,2] 2[19,328] [00,0] [12,3] 4[34,352] 3[23,139] [00,0] [00,0] 6[55,065] [03,6] [00,0] [00,0]
task5 9[94,698] 5[49,968] 8[79,386] [998,1900] 3[32,642] 8[88,991] 1[990,1000] [997,1800] 9[98,999] 9[97,899] 9[86,093] 6[61,874] 9[96,899] [998,1900] [998,1900] [998,1900]
agg. (5tasks) 6[65,973] 3[37,941] 6[58,062] 6[63,873] 2[22,426] 6[57,062] 4[40,243] 6[57,267] 8[81,385] 8[79,284] 5[48,357] 2[20,223] 8[85,687] 6[64,769] 6[62,568] 5[54,963]
task1 3[29,643] [00,0] [15,9] [58,11] [00,0] [12,4] [00,1] [12,4] [00,1] 1[7,102] 1[8,240] [68,9] 3[31,641] [36,9] [48,12] [26,13]
task2 [01,2] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0]
task3 3[23,241] [00,1] [36,9] 1[15,923] [01,1] 1[9,112] [24,6] 1[14,821] [00,0] 1[12,620] [01,2] [23,5] 5[50,559] 1[9,264] 1[14,923] [34,6]
humanoidmaze-large
task4 1[4,106] [00,0] [26,11] [69,13] [00,0] [45,6] [58,12] [24,6] [00,0] [12,3] [00,0] [01,2] [12,3] 1[12,620] 1[8,127] [00,0]
task5 [37,12] [00,0] 1[6,117] [59,13] [00,0] [35,6] 1[6,267] [69,11] [01,2] [02,4] [02,4] [01,3] 2[15,942] 1[11,926] 1[12,927] [00,0]
agg. (5tasks) 1[15,720] [00,0] [45,8] [79,11] [00,0] [45,5] [46,8] [56,8] [00,0] [56,7] [23,5] [23,3] 2[21,427] 1[9,114] 1[9,124] [12,3]
task1 9[96,899] 6[54,677] 1[1000,1000] [999,1900] 6[57,267] 7[73,985] 1[1000,1000] 1[1000,1000] 1[990,1000] 1[1000,1000] 1[1000,1000] 9[92,597] 9[91,395] 1[1000,1000] 1[1000,1000] 1[1000,1000]
task2 9[87,093] 8[73,087] [998,1900] 7[65,176] 1[11,518] 8[79,894] [998,1900] [997,1800] [998,1900] 7[74,882] 1[1000,1000] 9[95,798] 6[58,369] [997,1800] [999,1900] 9[97,899]
task3 5[42,159] 4[20,160] [997,1900] 9[96,798] 1[12,417] 2[20,327] 9[90,295] 9[88,194] 7[74,984] 9[96,798] 9[95,799] 6[53,168] 7[66,175] 1[990,1000] 9[92,598] 1[990,1000]
scene-sparse
task4 6[48,071] 4[26,972] 9[94,698] 9[90,294] 7[66,177] [00,1] [16,11] 8[71,696] [28,15] 9[89,294] 1[1000,1000] 3[28,543] 9[97,899] 1[990,1000] 9[86,399] 1[990,1000]
task5 2[11,743] 1[7,371] 9[95,697] 3[29,337] 2[22,733] [00,1] 7[60,484] 6[63,670] 5[41,362] 2[22,528] 1[1000,1000] 2[19,430] 9[93,597] 8[84,790] 8[82,893] 8[86,890]
agg. (5tasks) 6[61,569] 5[43,057] 9[97,899] 7[77,880] 3[35,841] 3[36,840] 7[72,476] 8[85,891] 6[65,870] 7[77,880] [999,1900] 6[60,265] 8[83,485] 9[96,798] 9[92,597] 9[96,798]
task1 [998,1900] [01,2] 2[9,467] [998,1900] [68,9] 8[77,794] 1[1000,1000] 9[95,899] [996,1800] [872,1900] [858,1300] 1[1000,1000] 1[1000,1000] [995,1800] [996,1800] 1[1000,1000]
task2 7[61,791] [00,0] [751,1500] 7[58,996] [12,4] 5[38,570] 1[1000,1000] 9[83,298] 6[43,689] 8[68,597] [858,1300] 1[1000,1000] 1[1000,1000] 1[1000,1000] 1[1000,1000] 1[1000,1000]
task3 8[81,589] [00,0] 7[54,898] [858,1300] [01,2] 2[17,433] 1[1000,1000] 8[79,794] 5[35,472] 1[5,385] [858,1300] 9[97,899] 1[1000,1000] 1[1000,1000] 1[1000,1000] 1[1000,1000]
puzzle-3x3-sparse
task4 6[45,277] [00,0] [980,1200] [862,1400] [01,2] 2[18,530] 1[1000,1000] 8[74,594] 7[66,278] 8[83,790] [858,1300] 9[94,799] 1[1000,1000] 1[1000,1000] 1[980,1000] 1[1000,1000]
task5 7[50,087] [01,2] [19,26] [26,9] [01,3] 4[37,758] 1[1000,1000] 8[80,896] 5[28,174] [29,19] 1[1000,1000] 1[990,1000] 1[1000,1000] 1[990,1000] 1[1000,1000] 1[1000,1000]
agg. (5tasks) 7[73,984] [00,1] 5[48,664] 7[60,078] [23,3] 4[39,855] 1[1000,1000] 9[83,096] 6[62,875] 5[52,763] 8[82,792] [998,1900] 1[1000,1000] 1[990,1000] [999,1900] 1[1000,1000]
task1 [00,0] 2[19,939] [00,0] 1[8,278] [00,0] 5[33,678] [00,0] [00,0] [00,0] [00,0] [00,0] 7[58,183] [00,0] [00,0] 2[12,028] 8[77,592]
task2 [00,0] 1[6,230] [00,0] [01,2] [00,1] 1[3,225] [00,0] [00,0] [00,0] [00,0] [01,2] 1[3,236] [01,1] [00,1] [15,9] [27,12]
task3 [00,0] 1[8,265] [00,0] [13,7] [00,0] 4[21,161] [00,0] [00,0] [00,0] [00,0] [00,0] 3[26,953] [00,1] [00,0] [13,5] 5[48,664]
puzzle-4x4-100M-sparse
task4 [00,0] [26,10] [00,1] [02,5] [00,0] 1[0,216] [00,0] [00,0] [00,0] [00,0] [00,0] 1[4,245] [00,0] [00,0] [14,9] 2[18,941]
task5 [00,0] 1[4,235] [00,0] [02,6] [00,1] [03,8] [00,0] [00,0] [00,0] [00,0] [00,0] 3[20,245] [00,0] [00,1] [02,3] 1[8,391]
agg. (5tasks) [00,0] 1[11,519] [00,0] [35,7] [00,0] 2[16,433] [00,0] [00,0] [00,0] [00,0] [00,0] 3[30,437] [00,0] [00,0] [56,8] 3[35,943]
task1 2[24,935] [00,0] 8[80,488] 8[77,186] [78,10] 5[51,560] 5[45,055] 6[58,267] 3[32,640] 8[75,085] 9[88,092] 7[73,781] 1[14,618] 8[80,589] 8[80,488] 8[86,992]
task2 [36,10] [00,0] 4[40,956] 4[40,652] [00,1] 3[32,946] 4[41,649] 5[46,258] 3[30,540] 2[25,933] 8[82,791] 2[21,834] 1[10,214] 7[72,986] 8[80,488] 7[71,783]
task3 [12,5] [00,0] 3[31,846] 4[35,249] [00,0] 4[36,450] 5[46,055] 5[49,256] 3[26,136] 3[29,338] 8[82,589] 4[36,452] 1[8,102] 5[47,461] 5[51,966] 5[47,562]
cube-double
task4 [01,2] [00,0] [58,12] 1[8,102] [00,0] 1[10,316] 1[8,113] 1[16,821] 1[13,618] [35,8] 3[27,237] 1[11,416] [24,6] 2[18,225] 1[16,821] 2[16,228]
task5 [24,7] [00,0] 5[46,664] 5[43,056] [00,1] 4[36,248] 4[44,852] 4[36,146] 5[51,661] 1[12,619] 7[72,680] 3[33,944] 1[8,114] 8[78,285] 8[79,182] 8[80,386]
agg. (5tasks) [89,10] [00,0] 4[44,750] 4[43,648] [22,2] 3[36,841] 4[39,143] 4[43,547] 3[33,536] 3[31,334] 7[72,476] 4[37,043] 1[10,112] 6[62,466] 6[63,567] 6[63,568]
task1 [24,5] [02,3] 1[8,149] 1[10,519] [00,1] 3[33,946] 4[34,046] 4[33,046] 2[17,431] 2[21,631] [37,10] 1[8,113] [12,2] 1[10,417] 1[9,114] 1[12,622]
task2 [00,0] [00,0] [00,1] [00,1] [00,0] [00,0] [00,0] [00,0] [00,1] [01,2] [00,0] [00,1] [00,0] [01,2] [00,0] [12,4]
task3 [00,0] [00,0] [13,5] [01,1] [00,0] [01,1] [00,1] [00,0] [00,0] [00,1] [00,1] [00,1] [00,0] [22,3] [02,3] [12,4]
cube-triple
task4 [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,1] [00,0] [00,1] [00,0] [00,1] [00,0] [12,3]
task5 [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0]
agg. (5tasks) [01,1] [00,1] [23,5] [23,4] [00,0] [78,9] [78,9] [78,9] [35,6] [56,6] [11,2] [22,3] [00,0] [33,4] [23,3] [45,6]
task1 3[23,548] [00,0] [00,1] 1[4,212] [00,0] [00,0] [22,3] [12,3] 1[3,225] 9[87,092] [69,12] 1[8,390] [58,11] 1[8,138] 6[54,779] 3[19,247]
task2 [16,12] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [01,1] [00,0] [01,1] [02,4] [00,0] [00,0] [01,2] [00,0]
task3 [13,4] [00,0] [00,0] [00,0] [00,0] [00,0] [00,1] [00,0] [00,0] [00,0] [01,2] [12,3] [12,5] [01,2] [13,5] [00,0]
cube-quadruple-100M
task4 [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [14,7] [00,0] [01,2] [00,0] [00,0] [00,0] [00,0]
task5 [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0] [00,0]
agg. (5tasks) [69,11] [00,0] [00,0] [12,5] [00,0] [00,0] [01,1] [00,1] [13,5] 1[18,920] [22,3] [35,7] [12,3] [23,4] 1[11,417] [46,9]
all agg. (50tasks) 4[39,041] 1[10,112] 3[34,536] 3[34,637] [88,9] 3[29,031] 3[34,535] 3[36,738] 3[35,638] 3[39,940] 3[38,839] 3[32,333] 3[34,435] 4[44,445] 4[45,546] 4[45,647]
Table2: Fullofflineresultsat1Mtrainingsteps(12seeds).
27

PublishedasaconferencepaperatICLR2026
antmaze-large-navigate-singletask-task1 antmaze-large-navigate-singletask-task2 antmaze-large-navigate-singletask-task3 antmaze-large-navigate-singletask-task4 antmaze-large-navigate-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
antmaze-giant-navigate-singletask-task1 antmaze-giant-navigate-singletask-task2 antmaze-giant-navigate-singletask-task3 antmaze-giant-navigate-singletask-task4 antmaze-giant-navigate-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
humanoidmaze-medium-navigate-singletask-task1 humanoidmaze-medium-navigate-singletask-task2 humanoidmaze-medium-navigate-singletask-task3 humanoidmaze-medium-navigate-singletask-task4 humanoidmaze-medium-navigate-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
humanoidmaze-large-navigate-singletask-task1 humanoidmaze-large-navigate-singletask-task2 humanoidmaze-large-navigate-singletask-task3 humanoidmaze-large-navigate-singletask-task4 humanoidmaze-large-navigate-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
scene-play-sparse-singletask-task1 scene-play-sparse-singletask-task2 scene-play-sparse-singletask-task3 scene-play-sparse-singletask-task4 scene-play-sparse-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
puzzle-3x3-play-sparse-singletask-task1 puzzle-3x3-play-sparse-singletask-task2 puzzle-3x3-play-sparse-singletask-task3 puzzle-3x3-play-sparse-singletask-task4 puzzle-3x3-play-sparse-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
puzzle-4x4-play-100M-sparse-singletask-task1 puzzle-4x4-play-100M-sparse-singletask-task2 puzzle-4x4-play-100M-sparse-singletask-task3 puzzle-4x4-play-100M-sparse-singletask-task4 puzzle-4x4-play-100M-sparse-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-double-play-singletask-task1 cube-double-play-singletask-task2 cube-double-play-singletask-task3 cube-double-play-singletask-task4 cube-double-play-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-triple-play-singletask-task1 cube-triple-play-singletask-task2 cube-triple-play-singletask-task3 cube-triple-play-singletask-task4 cube-triple-play-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-quadruple-100M-singletask-task1 cube-quadruple-100M-singletask-task2 cube-quadruple-100M-singletask-task3 cube-quadruple-100M-singletask-task4 cube-quadruple-100M-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
Training Steps (×104)
erocS
QAM QAM-FQL QAM-EDIT BAM FBRAC FQL CGQL CGQL-MSE CGQL-Linex DSRL FEdit IFQL FAWAC QSM DAC RLPD ReBRAC
Figure5: Fulltrainingcurvesforourmainresults(12seeds).
28

PublishedasaconferencepaperatICLR2026
antmaze-large-navigate-singletask-task1 - Gradient Clipping antmaze-large-navigate-singletask-task1 - Flow Steps (T) antmaze-large-navigate-singletask-task1 - Critic Ensemble Size (K) antmaze-large-navigate-singletask-task1 - Temperature ()
| 100 |     | 100 | 100     | 100 |     |
| --- | --- | --- | ------- | --- | --- |
| 75  |     | 75  | T=30 75 | 75  |     |
T=20
| 50  |     | 50  | T=10 (ours) 50 | 50  | 10× |
| --- | --- | --- | -------------- | --- | --- |
T=3 3×
| 25  |                      | 25  | T=1 25 | 25          | 1× (ours) |
| --- | -------------------- | --- | ------ | ----------- | --------- |
|     | without clipping     |     |        | K=2         | 0.3×      |
|     | with clipping (ours) |     |        | K=10 (ours) | 0.1×      |
| 0   |                      | 0   | 0      | 0           |           |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
antmaze-giant-navigate-singletask-task1 - Gradient Clipping antmaze-giant-navigate-singletask-task1 - Flow Steps (T) antmaze-giant-navigate-singletask-task1 - Critic Ensemble Size (K) antmaze-giant-navigate-singletask-task1 - Temperature ()
| 100 without clipping |     | 100 T=30       | 100 K=2     | 100 10×      |     |
| -------------------- | --- | -------------- | ----------- | ------------ | --- |
| with clipping (ours) |     | T=20           | K=10 (ours) | 3×           |     |
| 75                   |     | 75 T=10 (ours) | 75          | 75 1× (ours) |     |
T=3 0.3×
| 50  |     | 50 T=1 | 50  | 50 0.1× |     |
| --- | --- | ------ | --- | ------- | --- |
| 25  |     | 25     | 25  | 25      |     |
| 0   |     | 0      | 0   | 0       |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
humanoidmaze-medium-navigate-singletask-task1 - Gradient Clipping humanoidmaze-medium-navigate-singletask-task1 - Flow Steps (T) humanoidmaze-medium-navigate-singletask-task1 - Critic Ensemble Size (K) humanoidmaze-medium-navigate-singletask-task1 - Temperature ()
| 100 without clipping |     | 100 T=30           | 100 K=2     | 100 10×      |     |
| -------------------- | --- | ------------------ | ----------- | ------------ | --- |
| with clipping (ours) |     | T=20               | K=10 (ours) | 3×           |     |
| 75                   |     | 75 T=10 (ours) T=3 | 75          | 75 1× (ours) |     |
T=1 0.3× 0.1×
| 50  |     | 50  | 50  | 50  |     |
| --- | --- | --- | --- | --- | --- |
| 25  |     | 25  | 25  | 25  |     |
| 0   |     | 0   | 0   | 0   |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
humanoidmaze-large-navigate-singletask-task1 - Gradient Clipping humanoidmaze-large-navigate-singletask-task1 - Flow Steps (T) humanoidmaze-large-navigate-singletask-task1 - Critic Ensemble Size (K) humanoidmaze-large-navigate-singletask-task1 - Temperature ()
| 100 | without clipping     | 100 T=30       | 100 | K=2 100 10×    |     |
| --- | -------------------- | -------------- | --- | -------------- | --- |
|     | with clipping (ours) | T=20           |     | K=10 (ours) 3× |     |
| 75  |                      | 75 T=10 (ours) | 75  | 75 1× (ours)   |     |
T=3 0.3×
| 50  |     | 50 T=1 | 50  | 50 0.1× |     |
| --- | --- | ------ | --- | ------- | --- |
| 25  |     | 25     | 25  | 25      |     |
| 0   |     | 0      | 0   | 0       |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
scene-play-sparse-singletask-task2 - Flow Steps (T) scene-play-sparse-singletask-task2 - Critic Ensemble Size (K) scene-play-sparse-singletask-task2 - Temperature ()
scene-play-sparse-singletask-task2 - Gradient Clipping
| 100 |                      | 100 | 100                | 100         |           |
| --- | -------------------- | --- | ------------------ | ----------- | --------- |
| 75  |                      | 75  | T=30 75            | 75          | 10×       |
|     |                      |     | T=20               |             | 3×        |
| 50  |                      | 50  | T=10 (ours) T=3 50 | 50          | 1× (ours) |
|     |                      |     | T=1                |             | 0.3×      |
| 25  | without clipping     | 25  | 25                 | K=2 25      | 0.1×      |
|     | with clipping (ours) |     |                    | K=10 (ours) |           |
| 0   |                      | 0   | 0                  | 0           |           |
erocS 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
puzzle-3x3-play-sparse-singletask-task2 - Gradient Clipping puzzle-3x3-play-sparse-singletask-task2 - Flow Steps (T) puzzle-3x3-play-sparse-singletask-task2 - Critic Ensemble Size (K) puzzle-3x3-play-sparse-singletask-task2 - Temperature ()
| 100 |     | 100 | 100     | 100 |     |
| --- | --- | --- | ------- | --- | --- |
| 75  |     | 75  | 75      | 75  |     |
| 50  |     | 50  | T=30 50 | 50  | 10× |
T=20 3×
| 25  |                      | 25  | T=10 (ours) 25 | 25            | 1× (ours) |
| --- | -------------------- | --- | -------------- | ------------- | --------- |
|     | without clipping     |     | T=3            | K=2           | 0.3×      |
| 0   | with clipping (ours) | 0   | T=1 0          | K=10 (ours) 0 | 0.1×      |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
puzzle-4x4-play-100M-sparse-singletask-task2 - Gradient Clipping puzzle-4x4-play-100M-sparse-singletask-task2 - Flow Steps (T) puzzle-4x4-play-100M-sparse-singletask-task2 - Critic Ensemble Size (K) puzzle-4x4-play-100M-sparse-singletask-task2 - Temperature ()
| 100 without clipping |     | 100 T=30       | 100 K=2     | 100 10×      |     |
| -------------------- | --- | -------------- | ----------- | ------------ | --- |
| with clipping (ours) |     | T=20           | K=10 (ours) | 3×           |     |
| 75                   |     | 75 T=10 (ours) | 75          | 75 1× (ours) |     |
T=3 0.3×
| 50  |     | 50 T=1 | 50  | 50 0.1× |     |
| --- | --- | ------ | --- | ------- | --- |
| 25  |     | 25     | 25  | 25      |     |
| 0   |     | 0      | 0   | 0       |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-double-play-singletask-task2 - Gradient Clipping cube-double-play-singletask-task2 - Flow Steps (T) cube-double-play-singletask-task2 - Critic Ensemble Size (K) cube-double-play-singletask-task2 - Temperature ()
| 100 |     | 100 | 100 K=2 | 100 |     |
| --- | --- | --- | ------- | --- | --- |
without clipping with clipping (ours) K=10 (ours) 10× 3×
| 75  |     | 75  | T=30 75 | 75 1× (ours) |     |
| --- | --- | --- | ------- | ------------ | --- |
T=20 0.3×
| 50  |     | 50  | T=10 (ours) 50 | 50 0.1× |     |
| --- | --- | --- | -------------- | ------- | --- |
T=3
| 25  |     | 25  | T=1 25 | 25  |     |
| --- | --- | --- | ------ | --- | --- |
| 0   |     | 0   | 0      | 0   |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-triple-play-singletask-task2 - Gradient Clipping cube-triple-play-singletask-task2 - Flow Steps (T) cube-triple-play-singletask-task2 - Critic Ensemble Size (K) cube-triple-play-singletask-task2 - Temperature ()
| 100 without clipping |     | 100 T=30       | 100 K=2     | 100 10×      |     |
| -------------------- | --- | -------------- | ----------- | ------------ | --- |
| with clipping (ours) |     | T=20           | K=10 (ours) | 3×           |     |
| 75                   |     | 75 T=10 (ours) | 75          | 75 1× (ours) |     |
T=3 0.3×
| 50  |     | 50 T=1 | 50  | 50 0.1× |     |
| --- | --- | ------ | --- | ------- | --- |
| 25  |     | 25     | 25  | 25      |     |
| 0   |     | 0      | 0   | 0       |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-quadruple-play-100M-singletask-task2 - Gradient Clipping cube-quadruple-play-100M-singletask-task2 - Flow Steps (T) cube-quadruple-play-100M-singletask-task2 - Critic Ensemble Size (K) cube-quadruple-play-100M-singletask-task2 - Temperature ()
| 100                  |     | 100              | 100         | 100          |     |
| -------------------- | --- | ---------------- | ----------- | ------------ | --- |
| without clipping     |     | T=30             | K=2         | 10×          |     |
| with clipping (ours) |     | T=20 T=10 (ours) | K=10 (ours) | 3×           |     |
| 75                   |     | 75 T=3           | 75          | 75 1× (ours) |     |
T=1 0.3× 0.1×
| 50  |     | 50  | 50  | 50  |     |
| --- | --- | --- | --- | --- | --- |
| 25  |     | 25  | 25  | 25  |     |
| 0   |     | 0   | 0   | 0   |     |
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
Training Steps (×104)
Figure6: FullsensitivityresultsforQAM-E(12seeds).
29

PublishedasaconferencepaperatICLR2026
|     |     | QAM-E | BAM | FQL | DSRL | FEdit | QSM ReBRAC |     |
| --- | --- | ----- | --- | --- | ---- | ----- | ---------- | --- |
humanoidmaze-medium-stitch-singletask-task1 humanoidmaze-medium-stitch-singletask-task2 humanoidmaze-medium-stitch-singletask-task3 humanoidmaze-medium-stitch-singletask-task4 humanoidmaze-medium-stitch-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
antmaze-large-stitch-singletask-task1 antmaze-large-stitch-singletask-task2 antmaze-large-stitch-singletask-task3 antmaze-large-stitch-singletask-task4 antmaze-large-stitch-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
scene-noisy-singletask-task1 scene-noisy-singletask-task2 scene-noisy-singletask-task3 scene-noisy-singletask-task4 scene-noisy-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
erocS
puzzle-3x3-noisy-singletask-task1 puzzle-3x3-noisy-singletask-task2 puzzle-3x3-noisy-singletask-task3 puzzle-3x3-noisy-singletask-task4 puzzle-3x3-noisy-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-double-noisy-singletask-task1 cube-double-noisy-singletask-task2 cube-double-noisy-singletask-task3 cube-double-noisy-singletask-task4 cube-double-noisy-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
cube-triple-noisy-singletask-task1 cube-triple-noisy-singletask-task2 cube-triple-noisy-singletask-task3 cube-triple-noisy-singletask-task4 cube-triple-noisy-singletask-task5
100
75
50
25
0
0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150 0 25 50 75 100 125 150
Training Steps (×104)
|     | Figure7:              | Fulltrainingcurvesfordataqualityanalysis(12seeds). |             |     |               |      |                    |     |
| --- | --------------------- | -------------------------------------------------- | ----------- | --- | ------------- | ---- | ------------------ | --- |
|     | Tasks                 |                                                    | DatasetSize |     | EpisodeLength |      | ActionDimension(A) |     |
|     | cube-double-*         |                                                    |             | 1M  |               | 500  |                    | 5   |
|     | cube-triple-*         |                                                    |             | 3M  |               | 1000 |                    | 5   |
|     | cube-quadruple-100M-* |                                                    | 100M        |     |               | 1000 |                    | 5   |
|     | antmaze-large-*       |                                                    |             | 1M  |               | 1000 |                    | 8   |
|     | antmaze-giant-*       |                                                    |             | 1M  |               | 1000 |                    | 8   |
|     | humanoidmaze-medium-* |                                                    |             | 2M  |               | 2000 |                    | 21  |
|     |                       |                                                    |             | 2M  |               | 2000 |                    | 21  |
humanoidmaze-large-*
|                          | scene-sparse-*      |     |         | 1M              |     | 750 |     | 5   |
| ------------------------ | ------------------- | --- | ------- | --------------- | --- | --- | --- | --- |
|                          | puzzle-3x3-sparse-* |     |         | 1M              |     | 500 |     | 5   |
| puzzle-4x4-100M-sparse-* |                     |     | 100M    |                 |     | 500 |     | 5   |
|                          |                     |     | Table3: | Domainmetadata. |     |     |     |     |
30

PublishedasaconferencepaperatICLR2026
Figure 8: OGBench domains. In this paper, we primarily focus on evaluating our method on
someofthehardestdomainsonOGBench(Parketal.,2025a). cube-{triple, quadruple}(left)
requiresarobotarmtomanipulateupto3/4cubesfromaninitialarrangementtoagoalarrangement.
antmaze-giant(right)requiresanantrobotagenttonavigatefromonelocationtoanotherlocation.
Allofthesedomainsarelong-horizonbydesignandaredifficulttosolvefromofflinedataalone. The
offlinedatasetsinthesedomainscontaindiversemulti-modalbehaviorsthatcanonlybeaccurately
capturedbyexpressivegenerativemodelslikeflow/diffusionpolicies.
| Parameter |     |     | Value |     |     |
| --------- | --- | --- | ----- | --- | --- |
| Batchsize |     |     | 256   |     |     |
0.99for{puzzle/scene/cube/antmaze-large}-*
Discountfactor(γ)
0.995for{humanoidmaze/antmaze-giant}-*
| Optimizer    |     |     | Adam   |     |     |
| ------------ | --- | --- | ------ | --- | --- |
| Learningrate |     |     | 3×10−4 |     |     |
Targetnetworkupdaterate(λ) 5×10−3
| Criticensemblesize(K) |     |     | 10  |     |     |
| --------------------- | --- | --- | --- | --- | --- |
0.5for{puzzle/scene/cube/antmaze}-*
Critictargetpessimisticcoefficient(ρ)
0forhumanoidmaze-*
| UTDratio             |     |     | 1   |     |     |
| -------------------- | --- | --- | --- | --- | --- |
| Numberofflowsteps(T) |     |     | 10  |     |     |
106;exceptRLPD(0)
Numberofofflinetrainingsteps
Numberofonlineenvironmentsteps 0.5×106
| Networkwidth |     |     | 512           |     |     |
| ------------ | --- | --- | ------------- | --- | --- |
| Networkdepth |     |     | 4hiddenlayers |     |     |
Optimizergradientmaxnormclipping 1forQSM,DAC,BAMandQAM*. Noclippingforothers.
Table4: Commonhyperparameters.
Domains RLPD ReBRAC FAWAC QSM DAC FBRAC FQL DSRL FEdit IFQL CGQL CGQL-M CGQL-L BAM QAM QAM-E QAM-F
| α (α,σ) | τ (τ,η) η | α α σz σa | τ (ϑ,τ) (ϑ,ϱ,τ) | (ϑ,ϱ,τ) τ | τ (τ,σa) (τ,α) |
| ------- | --------- | --------- | --------------- | --------- | -------------- |
scene-sparse-* 0.3 (0.03,0) 6.4 (3,30) 1 100 300 0.4 0.2 0.9 (10,0.1) (10,0.1,0.1) (10,0.1,0.1) 3 1 (1,0) (1,300)
puzzle-3x3-sparse-* 0.01 (0.1,0) 0.8 (3,30) 1 0.3 300 1 0.2 0.95 (10,0.1) (10,0.1,0.1) (10,0.001,0.1) 10 3 (1,0.1) (3,∞)
puzzle-4x4-100M-sparse-* 0 (0.01,0.2) 0.8 (10,1) 1 0.3 1 1 0.8 0.9 (10,0.1) (10,0.001,1) (10,0.001,1) 30 30 (0.1,0.9) (3,3)
cube-double-* 0.1 (0.01,0) 0.8 (3,10) 3 0.1 300 1 0.2 0.9 (10,0.01) (10,0.001,0.01) (10,0.001,0.01) 3 1 (1,0) (1,∞)
cube-triple-* 0 (0.01,0.2) 0.8 (3,3) 0.3 0.03 30 1.4 0.3 0.95 (10,0.1) (10,0.001,0.1) (10,0.001,0.1) 30 3 (3,0.1) (10,300)
cube-quadruple-100M-* 0 (0.01,0.2) 0.8 (1,10) 1 1 100 1.4 0.4 0.95 (10,0.1) (10,0.1,0.01) (10,0.1,0.01) 10 1 (3,0.1) (0.3,30)
antmaze-large-* 0 (0.01,0) 6.4 (30,30) 0.3 0.1 3 0.8 0.2 0.9 (10,0.1) (10,0.1,0.1) (10,0.001,0.1) 30 10 (1,0.1) (3,30)
antmaze-giant-* 0.01 (0.01,0) 0.8 (30,30) 0.3 0.1 3 1.2 0.3 0.8 (10,0.1) (10,0.001,0.1) (10,0.001,0.1) 10 3 (10,0.1) (3,30)
humanoidmaze-medium-* 0.03 (0.01,0) 6.4 (10,30) 1 30 30 0.6 0.5 0.7 (10,0.01) (10,0.1,0.1) (10,0.1,0.1) 10 3 (3,0.1) (1,30)
humanoidmaze-large-* 0 (0.01,0.1) 0.8 (10,30) 0.3 10 30 0.8 0.1 0.8 (10,0.01) (10,0.1,0.1) (10,0.1,0.1) 10 3 (3,0.1) (0.3,30)
Table5: Domain-specifichyperparameters. Thebesthyperparameterconfigurationobtainedfrom
ourtuningruns. Weusethesamehyperparameterconfigurationforalltasksineachdomain.
31

PublishedasaconferencepaperatICLR2026
Method Hyperparameter(s) SweepRange
RLPD α {0,0.003,0.01,0.03,0.1,0.3,1,3,10,30}
ReBRAC (α,σ) ({0.01,0.03,0.1,0.3,1},{0,0.1,0.2})
FBRAC α {0.03,0.1,0.3,1.0,3.0,10.0,30.0,100.0}
CGQL (ϑ,τ) ({0.01,0.1,1},{0.1,1,10})
CGQL-{M,L} (ϑ,τ,ϱ) ({0.01,0.1,1},{0.1,1,10},{0.001,0.1})
FQL α {0.3,1,3,10,30,100,300,1000}
DSRL σ {0.1,0.2,0.4,0.6,0.8,1,1.2,1.4}
z
FEdit σ {0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8}
a
FAWAC τ {0.1,0.2,0.4,0.8,1.6,3.2,6.4,12.8}
IFQL κ {0.5,0.6,0.7,0.8,0.9,0.95}
DAC η {0.1,0.3,1,3.0,10,30,100,300}
QSM (τ,η) ({1.0,3.0,10.0,30},{1,3,10,30})
BAM τ {0.1,0.3,1,3,10,30}
QAM τ {0.1,0.3,1,3,10,30}
QAM-E (τ,σ ) ({0.1,0.3,1,3,10},{0,0.1,0.5,0.9})
a
QAM-F (τ,α) ({0.1,0.3,1,3,10},{3,30,300,∞})
Table6: Domain-specifichyperparametertuningrange. ForQAM-F,α=∞isequivalenttothe
originalQAM.Similarly,forQAM-E,σ =0 isequivalenttotheoriginalQAM.Formethodswithmore
a
thanonehyperparameter,wetuneallpossiblecombinationswithinthespecifiedsweepranges. For
example,forCGQL,wesweepoverall3×3 = 9configurationswith3possiblevaluesofϑand3
possiblevaluesofτ.
Method TrainingSpeed(milliseconds/step) ParameterCount
ReBRAC 2.97 9226271
FBRAC 4.54 9237535
CGQL 9.62 9242655
CGQL-{M,L} 10.40 9242655
FQL 3.58 10082868
DSRL 5.63 18474580
FEdit 3.77 10093642
FAWAC 3.44 10065952
IFQL 2.66 10065952
DAC, QSM 4.44 10320447
BAM 5.52 10083380
QAM 5.83 10083380
QAM-E 6.61 10939487
QAM-F 6.36 10928713
Table7: Trainingspeedandparametercountforeachmethodoncube-triple.
32
