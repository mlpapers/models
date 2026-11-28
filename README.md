# Modeling

<a id="machine-learning-and-statistical-models"></a>

Different models can fit the same observations yet imply different mechanisms or predictions. This review examines how observation assumptions, imposed structure and learned components affect what a model can explain or predict. Forecasting, ensembles and causal effects have separate reviews.

🔒 Full text at this link requires payment or institutional access. Unmarked links may be unchecked.

## Modeling goals

- **The two cultures** - Breiman contrasts assumed stochastic data models with algorithms assessed by predictive accuracy. He argues for testing predictions and using a wider range of models instead of relying on goodness of fit within an assumed family. [Breiman 2001](<https://doi.org/10.1214/ss/1009213726> "Statistical Modeling: The Two Cultures (with comments and a rejoinder by the author); Statist. Sci.").
- **Explanation and prediction** - Shmueli shows how explanatory and predictive goals change variable selection, fitting and validation. An underspecified model can predict better than a correctly specified one. Predictive accuracy does not establish a causal explanation. [Shmueli 2010](<https://arxiv.org/abs/1101.0891v1> "To Explain or to Predict?; Statist. Sci.").

## Observation models

### Linear and generalized linear models

- **Least squares and ridge** - Least squares minimizes squared prediction errors; ridge adds a squared-coefficient penalty to stabilize fits with correlated predictors. [docs](<https://scikit-learn.org/stable/modules/linear_model.html>).
- **Generalized linear models** - Connects an exponential-family response mean to a linear predictor through a link function. Unifies models fitted by iteratively weighted linear regression. [Nelder and Wedderburn 1972](<https://www.maths.usyd.edu.au/u/jchan/GLM/Nelder1972GLM.pdf> "Generalized Linear Models; JRSS A").
- **Generalized linear mixed models** - Adds random effects to GLMs for correlated observations and overdispersion. Breslow-Clayton develops approximate inference using penalized quasi-likelihood. [Breslow and Clayton 1993](<https://doi.org/10.1080/01621459.1993.10594284> "Approximate Inference in Generalized Linear Mixed Models; JASA").
- **Lasso** - Constrains the sum of absolute regression coefficients, shrinking some exactly to zero. Combines estimation and variable selection. [Tibshirani 1996](<https://doi.org/10.1111/j.2517-6161.1996.tb02080.x> "Regression Shrinkage and Selection Via the Lasso; JRSS B").
- **Logistic regression** - Models binary class probability through a logistic link applied to a linear score. The documented implementation also supports multiclass classification and regularization. [docs](<https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression>).
- **Elastic net** - Combines L1 and L2 penalties, allowing sparse coefficients while retaining ridge-style shrinkage. A useful alternative to lasso for correlated predictors. [Zou and Hastie 2005](<https://doi.org/10.1111/j.1467-9868.2005.00503.x> "Regularization and Variable Selection Via the Elastic Net; JRSS B"); [docs](<https://scikit-learn.org/stable/modules/linear_model.html#elastic-net>).
- **Tests as linear models** - Worked connections between regression, t-tests, correlation and ANOVA. Rank-based analogues are also discussed; some equivalences are approximate. [Lindeløv 2019](<https://lindeloev.github.io/tests-as-linear/> "Common statistical tests are linear models (or: how to teach stats); online article").

<a id="probabilistic-prediction-survival-and-treatment-effects"></a>

### Survival analysis

- **Kaplan-Meier** - Estimates a survival curve from incomplete lifetime observations using a product-limit estimator. Independent censoring is a substantive assumption, explicitly discussed in the paper. [Kaplan and Meier 1958](<https://doi.org/10.1080/01621459.1958.10501452> "Nonparametric Estimation from Incomplete Observations; JASA").
- **Cox regression** - Models covariate effects as multipliers of an unspecified baseline hazard. Handles censored event times without choosing a parametric baseline distribution. [Cox 1972](<https://doi.org/10.1111/j.2517-6161.1972.tb00899.x> "Regression Models and Life-Tables; JRSS B").
    - **DeepSurv** - Uses a neural network for the risk function in a Cox proportional-hazards model, allowing nonlinear covariate interactions in survival prediction. [Katzman et al. 2018](<https://arxiv.org/abs/1606.00931> "DeepSurv: Personalized Treatment Recommender System Using A Cox Proportional Hazards Deep Neural Network; BMC Med Res Methodol").
- **Distributional ensembles** - See [Ensemble Learning](https://mlpapers.org/ensemble-learning/#distributional-prediction-and-statistical-estimation) for quantile regression forests and NGBoost.
- **Treatment effects** - See [Causal Inference](https://mlpapers.org/causal-inference/#treatment-effect-estimation-with-machine-learning) for heterogeneous effects and meta-learners.
- **Survival model selection** - Across 49 datasets, choosing deep and tree models by integrated Brier score improves probability estimates with little ranking loss versus C-index selection. Heavy censoring masks miscalibration in D-calibration and X-CAL. [Dening et al. 2026](<https://arxiv.org/abs/2611.24837v1> "What Survival Benchmarks Don't Tell You: Impact of Model Selection and Dataset Regimes; arXiv").

## Flexible predictors

### Additive models and adaptive splines

- **Generalized additive models** - Replaces a GLM's linear predictor terms with smooth functions of individual inputs. Local scoring extends additive regression to different response distributions. [Hastie and Tibshirani 1986](<https://doi.org/10.1214/ss/1177013604> "Generalized Additive Models; Statist. Sci.").
- **MARS** - Builds regression models from products of spline basis functions, selecting their number, variables and knot locations from data. Separates additive contributions from interactions. [Friedman 1991](<https://doi.org/10.1214/aos/1176347963> "Multivariate Adaptive Regression Splines; Ann. Statist.").
- **Intelligible classification and regression** - Studies additive models whose individual feature contributions can be plotted, comparing fitting methods and the accuracy cost of restricting interactions. [Lou et al. 2012](<https://www.cs.cornell.edu/~yinlou/papers/lou-kdd12.pdf> "Intelligible models for classification and regression; KDD").
- **GAMs with autoregressive terms** - Combines nonlinear covariate terms with autoregression for serially correlated outcomes. Demonstrated on temperature and daily mortality. [Yang et al. 2012](<https://link.springer.com/article/10.1186/1471-2288-12-165> "Using a generalized additive model with autoregressive terms to study the effects of daily temperature on mortality; BMC Med Res Methodol").
- **GA2M** - Extends additive models with selected pairwise interactions. FAST ranks candidate feature pairs, keeping explanations as one- and two-dimensional functions. [Lou et al. 2013](<https://www.cs.cornell.edu/~yinlou/papers/lou-kdd13.pdf> "Accurate intelligible models with pairwise interactions; KDD").
- **Intelligible healthcare models** - Pneumonia and readmission case studies use additive models with pairwise interactions to expose unexpected learned associations and revise models. [Caruana et al. 2015](<https://www.microsoft.com/en-us/research/publication/intelligible-models-healthcare-predicting-pneumonia-risk-hospital-30-day-readmission/> "Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission; KDD").
- **Neural Additive Models** - Jointly trains a separate neural network for each input feature, then combines their outputs linearly. Learns flexible univariate shapes while preserving additive structure. [Agarwal et al. 2021](<https://arxiv.org/abs/2004.13912> "Neural Additive Models: Interpretable Machine Learning with Neural Nets; NeurIPS").
- **How trustworthy are GAMs?** - Shows that similarly accurate GAMs can learn conflicting feature shapes. Compares inductive biases, sparsity and behavior on rare subpopulations; accuracy alone does not validate an explanation. [Chang et al. 2021](<https://arxiv.org/abs/2006.06466> "How Interpretable and Trustworthy are GAMs?; KDD").

<a id="observation-protocols"></a>
<a id="compression-of-tabular-models"></a>

### Trees and tabular prediction

- **CART** - Recursively partitions feature space into regions with simple predictions. Depth and pruning control complexity; individual trees can be unstable under changes to training data. [docs](<https://scikit-learn.org/stable/modules/tree.html>).
- **Bayesian additive regression trees** - Represents a response as a sum of trees with a regularization prior that keeps individual trees weak. Bayesian backfitting samples the model and its predictive uncertainty. [Chipman et al. 2010](<https://arxiv.org/abs/0806.3286> "BART: Bayesian additive regression trees; Ann. Appl. Stat.").
- **TabPFN: original classifier** - Pretrains a transformer on synthetic classification tasks. At inference, labeled training rows provide context for predictions without updating the model weights; the original scope is small tabular datasets. [Hollmann et al. 2023](<https://arxiv.org/abs/2207.01848> "TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second; ICLR").
    - **TabPFN: classification and regression** - Extends prior-data-fitted tabular prediction to regression, categorical inputs and missing values. A pretrained transformer performs in-context prediction from labeled examples. [Hollmann et al. 2025](<https://www.nature.com/articles/s41586-024-08328-6> "Accurate predictions on small data with a tabular foundation model; Nature").
- **TabICL** - Combines representations of table rows with a transformer for in-context classification. Synthetic-task pretraining supports prediction on new tables without task-specific weight updates. [Qu et al. 2025](<https://arxiv.org/abs/2502.05564> "TabICL: A Tabular Foundation Model for In-Context Learning on Large Data; ICML").
- **Repeated measurements** - At low noise, repeats can harm new-input prediction. IID priors linking inputs and responses count repeats as fresh input evidence even with exact inference; TabPFN-v3's row-count-dependent attention adds harm. Averaging often helps with many repeats. [Liu et al. 2026](<https://arxiv.org/abs/2610.16801v1> "When Repeated Measurements Hurt Tabular Foundation Models; arXiv").
- **Tabular-model compression** - Fits affine replacements to target-table activations. Across eight models and 171 classification datasets, halving depth costs at most 0.002 median AUROC per model; single-block regression deteriorates more sharply. [Cannistraci and Vogt 2026](<https://arxiv.org/abs/2610.13253v1> "Tabular Foundation Models Are Effectively Shallow; arXiv").
- **Tabular ensembles** - See [Ensemble Learning](https://mlpapers.org/ensemble-learning/) for random forests, XGBoost, CatBoost and TabM.

### Local and conditional-independence classifiers

- **Nearest-neighbor classification** - Predicts from nearby labeled examples. Cover and Hart bound asymptotic one-neighbor error by twice Bayes error under their assumptions; this is neither a finite-sample guarantee nor a guarantee for an arbitrary learned distance. [Cover and Hart 1967](<https://isl.stanford.edu/~cover/papers/transIT/0021cove.pdf> "Nearest neighbor pattern classification; IEEE Trans. Inform. Theory").
- **Naive Bayes** - Multiplies class-conditional feature probabilities under an independence model. Domingos and Pazzani show that correct class decisions can survive some dependence violations even when estimated probabilities are inaccurate. [Domingos and Pazzani 1997](<https://link.springer.com/article/10.1023/A:1007413511361> "On the Optimality of the Simple Bayesian Classifier under Zero-One Loss; Mach. Learn.").

### Support-vector methods

- **Support-vector networks** - Constructs a linear decision surface in a nonlinear feature space and extends the approach to nonseparable training data. A foundation for kernel-based classification. [Cortes and Vapnik 1995](<https://link.springer.com/article/10.1007/BF00994018> "Support-vector networks; Mach. Learn.").
- **SVM implementations** - Linear and kernel classification, regression and outlier detection. Decision scores are not probabilities; probability estimation adds a separate fitting step. [docs](<https://scikit-learn.org/stable/modules/svm.html>).

<a id="classical-forecasting-and-latent-states"></a>

## State-space and sequence models

- **Kalman filtering** - Formulates linear filtering through state transitions and recursive error-covariance updates. Treats stationary and nonstationary prediction problems in a common framework. [Kalman 1960](<https://doi.org/10.1115/1.3662552> "A New Approach to Linear Filtering and Prediction Problems; Journal of Basic Engineering").
- **Sequence alignment** - See [Audio and Speech](https://mlpapers.org/audio/#alignment-and-speech-recognition) for dynamic time warping and spoken-word alignment.
- **Hidden Markov models** - Rabiner reviews Markov models with hidden states and probabilistic observations, with applications to speech recognition. A reference for the model's statistical structure and inference problems. [Rabiner 1989](<https://doi.org/10.1109/5.18626> "A tutorial on hidden Markov models and selected applications in speech recognition; Proc. IEEE").
    - **Infinite HMM** - Uses Dirichlet processes to extend HMMs to countably many possible hidden states, integrating out transition parameters rather than fixing a finite state count in advance. [Beal et al. 2001](<https://papers.nips.cc/paper/1956-the-infinite-hidden-markov-model.pdf> "The Infinite Hidden Markov Model; NeurIPS").

## Mechanistic and learned components

### Dynamical and mechanistic models

- **SIR epidemic dynamics** - Models infection and removal in a susceptible population under simplifying assumptions about contact and immunity. Epidemics can end while susceptible individuals remain. [Kermack and McKendrick 1927](<https://doi.org/10.1098/rspa.1927.0118> "A contribution to the mathematical theory of epidemics; Proc. R. Soc. A").
- **Predator-prey inference** - Fits Lotka-Volterra differential equations with a statistical observation model to lynx-hare pelt counts. Demonstrates Bayesian parameter inference and posterior predictive checks. [docs](<https://mc-stan.org/learn-stan/case-studies/lotka-volterra-predator-prey.html>).
- **Lorenz dynamics** - Studies a deterministic nonlinear convection model whose nearby initial states can diverge. Connects nonperiodic dynamics to limits of long-range prediction. [Lorenz 1963](<https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2> "Deterministic Nonperiodic Flow; J. Atmos. Sci.").
- **Bass diffusion** - Models initial product adoption using innovative and imitative behavior: purchase timing depends on previous buyers. The original study tests the model on consumer durables. [Bass 1969](<https://doi.org/10.1287/mnsc.15.5.215> "A New Product Growth for Model Consumer Durables; Management Science").
    - **Bass model retrospective** - Reviews the origins, applications and extensions of the product-diffusion model, identifying subsequent research directions. [Bass 2004](<https://doi.org/10.1287/mnsc.1040.0300> "Comments on “A New Product Growth for Model Consumer Durables The Bass Model”; Management Science").
- **Simple discrete dynamics** - Shows how simple first-order nonlinear difference equations can produce stable equilibria, cycles or irregular fluctuations. A foundation for studying deterministic complexity. [May 1976 🔒](<https://www.nature.com/articles/261459a0> "Simple mathematical models with very complicated dynamics; Nature").
- **DICE** - Describes an integrated climate-economy model for dynamic optimization of climate policy. Documents the structure and assumptions behind its cost-benefit analysis. [Nordhaus 1992](<https://elischolar.library.yale.edu/cowles-discussion-paper-series/1252/> "The ‘Dice’ Model: Background and Structure of a Dynamic Integrated Climate-Economy Model of the Economics of Global Warming; Cowles discussion paper").

### Calibration and model discrepancy

- **Bayesian calibration** - Fits simulator parameters to physical observations while accounting for their remaining uncertainty. A discrepancy term represents systematic differences between the simulator and reality that adjusting parameters alone cannot remove. [Kennedy and O'Hagan 2001](<https://doi.org/10.1111/1467-9868.00294> "Bayesian calibration of computer models; JRSS B").
    - **Model discrepancy and identifiability** - Ignoring simulator error can bias parameters and overstate certainty. Adding a discrepancy function can improve predictions without identifying physical parameters. Recovering them requires informative assumptions about the discrepancy. [Brynjarsdóttir and O'Hagan 2014 🔒](<https://doi.org/10.1088/0266-5611/30/11/114007> "Learning about physical parameters: the importance of model discrepancy; Inverse Problems").
- **Hybrid scientific models** - See [Scientific ML](https://mlpapers.org/scientific-machine-learning/#problems-and-mathematical-structure) for learned components constrained by physical models, and [Symbolic Regression](https://mlpapers.org/symbolic-regression/#sparse-dynamical-system-identification) for discovering dynamical equations.

## Software

- **rpart** - R implementation of recursive partitioning for classification, regression and survival trees, based on CART. [code](<https://cran.r-project.org/web/packages/rpart/>).
- **party** - R toolbox for conditional-inference trees, forests and model-based recursive partitioning. Supports response types including censored and multivariate outcomes. [code](<https://cran.r-project.org/web/packages/party/>).
- **mgcv** - R implementation of generalized additive and additive mixed models, with smoothing-parameter estimation and several response-distribution families. [code](<https://cran.r-project.org/web/packages/mgcv/index.html>).

<a id="neural-forecasting"></a>
<a id="forecasting"></a>
<a id="evaluation-and-software"></a>
<a id="evaluation"></a>

## Related topics

- [Neural Networks](https://mlpapers.org/neural-nets/)
- [Ensemble Learning](https://mlpapers.org/ensemble-learning/)
- [Bayesian Networks](https://mlpapers.org/bayesian-nets/)
- [Interpretability](https://mlpapers.org/interpretability/)
- [Optimization](https://mlpapers.org/optimization/)
- [Clustering](https://mlpapers.org/clustering/)
- [Time Series Forecasting](https://mlpapers.org/time-series-forecasting/)
- [Evaluation](https://mlpapers.org/evaluation/)
- [Causal Inference](https://mlpapers.org/causal-inference/)
- [Scientific ML](https://mlpapers.org/scientific-machine-learning/)
- [Symbolic Regression](https://mlpapers.org/symbolic-regression/)
