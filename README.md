<div align="center">

# 🎨 The Visual ML Handbook

### Machine learning, drawn first, then derived, then built from scratch

A free textbook in Jupyter notebooks: **24 chapters** across foundations, supervised, unsupervised and reinforcement learning.<br/>From linear regression to **GPT-2**, **random forests**, **EM**, **anomaly detection** and **recommender systems**: every idea starts with a picture, every formula is derived line by line, and every algorithm is written from scratch and checked against scikit-learn, SciPy, PyTorch or Hugging Face.

[![Notebooks run](https://github.com/yadavithirwani/visual-ml-handbook/actions/workflows/notebooks.yml/badge.svg)](https://github.com/yadavithirwani/visual-ml-handbook/actions/workflows/notebooks.yml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](#-quickstart)
[![NumPy](https://img.shields.io/badge/built_from_scratch-NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](notebooks/)
[![PyTorch](https://img.shields.io/badge/GPT--2_in-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](notebooks/01_supervised/11_transformers_gpt2.ipynb)
[![scikit-learn](https://img.shields.io/badge/checked_with-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](notebooks/)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-ff69b4?style=for-the-badge)](CONTRIBUTING.md)

<img src="assets/attention_it_animal.png" width="720" alt="Attention from the word 'it' lands mostly on 'animal' in 'the animal didn't cross the street because it was tired'"/>
<br/><sub>S11 · where the word "it" looks: 67% of its attention lands on "animal"</sub>

</div>

---

## ✨ Why this exists

I learn best by *seeing* things. Most ML material starts with equations; this handbook starts with an everyday picture, then earns the equations, then writes the code you could reproduce on a whiteboard.

Every concept in Parts 1–3 opens with a **🧠 Picture it** analogy before any maths. A sample:

| Ch. | Concept | The picture |
|---|---|---|
| S1 | Least squares | every point tied to the line with a spring; squared stretch = stored energy |
| S2 | Gradient descent / momentum | a hiker in fog feeling the slope / a heavy ball that stops zigzagging |
| S3 | Cross-entropy | a surprise meter: confident mistakes are the most surprising |
| S4 | Lasso vs ridge | a diamond's corners stick out on the axes; a circle has none |
| S5 | Curse of dimensionality | in 100-D an orange is almost all peel |
| S6 | Decision trees | a game of 20 questions |
| S7 | Random forests | a crowd guessing sweets in a jar: errors cancel only if nobody copies |
| S8 | Gradient boosting | golf: each putt aims at the distance that's left |
| S9 | SVM / kernel trick | the widest road between two neighbourhoods / lifting the tablecloth |
| S10 | Backpropagation | tracing blame back along an assembly line |
| S11 | Attention | a library lookup: your query is matched against every book's key, and you read a blend of the values |
| S11 | Positional encoding | clock hands spinning at different speeds |
| U3 | DBSCAN | crowds at a festival, seen from a drone |
| U4 | EM | guessing which coin made each toss, then re-estimating the coins |
| U5 | Isolation forest | 20 questions to corner someone |
| U6 | Matrix factorisation | every film and every viewer gets a few hidden taste dials |
| R1 | Value iteration | news of the treasure spreading backwards, one square per sweep |
| R2 | Exploration | ten new restaurants in a new city |
| R3 | Policy gradient / PPO | darts with a coach who says "better or worse than usual" / a leash on each update |

Then every notebook:
- 📐 **derives the maths** line by line, with numbered equations you can cite and study from a printout
- 🧱 **builds it from scratch** in readable NumPy (or PyTorch for GPT-2)
- ✅ **proves it's right**: the from-scratch version is checked against the library (same tree splits, same support vectors, GPT-2 logits within 1e-7)
- 💥 **breaks it on purpose**: bad learning rates, leakage, collapsing covariances, masking outliers
- 🏢 **meets messy real data**: client-style extracts, imbalance, cold start, alert budgets, explaining results to a non-technical client
- 🎯 ends with an **interview corner** (questions + write-it-from-memory code) and ✍️ exercises
- 🔌 runs **offline on a CPU laptop**; CI executes all of them on every push

## 🗺️ The path

The handbook reads like a textbook, in four parts.

```mermaid
flowchart TB
    subgraph P0["Part 0 · Foundations"]
        direction LR
        F1["F1 · Math toolkit"] ~~~ F2["F2 · Messy real-world data"] ~~~ F3["F3 · Evaluation metrics"]
    end
    subgraph P1["Part 1 · Supervised learning"]
        direction TB
        subgraph LIN["linear models"]
            direction LR
            S1["S1 · Linear regression"] --> S2["S2 · Gradient descent"] --> S3["S3 · Logistic regression"] --> S4["S4 · Regularisation"]
        end
        subgraph OTHER["neighbours, probabilities, margins"]
            direction LR
            S5["S5 · k-NN & naive Bayes"] ~~~ S9["S9 · SVM"]
        end
        subgraph TREES["trees & ensembles"]
            direction LR
            S6["S6 · Decision trees"] --> S7["S7 · Random forests"] --> S8["S8 · Gradient boosting"]
        end
        subgraph DEEP["deep learning"]
            direction LR
            S10["S10 · Neural networks"] --> S11["S11 · Transformers & GPT-2"]
            S10 --> S12["S12 · TinyNet in PyTorch"]
        end
        LIN --> OTHER --> TREES --> DEEP
    end
    subgraph P2["Part 2 · Unsupervised learning"]
        direction TB
        subgraph CL["clustering"]
            direction LR
            U1["U1 · K-means"] --> U3["U3 · Hierarchical & DBSCAN"] --> U4["U4 · Gaussian mixtures & EM"]
        end
        subgraph DR["structure & applications"]
            direction LR
            U2["U2 · PCA"] --> U5["U5 · Anomaly detection"] ~~~ U6["U6 · Recommender systems"]
        end
        CL --> DR
    end
    subgraph P3["Part 3 · Reinforcement learning"]
        direction LR
        R1["R1 · MDPs & dynamic programming"] --> R2["R2 · Bandits, Q-learning & SARSA"] --> R3["R3 · Policy gradients, PPO & RLHF"]
    end
    P0 --> P1 --> P2 --> P3
```

Read it top to bottom: each part is split into tracks, and arrows inside a track show what each chapter builds on. Every chapter is linked in the tables below.

**New to ML?** F1 → S1 → S2 → S3 → S10 → S11 is the shortest path from a straight line to GPT-2. **Working with client data?** Start with F2 and F3, then S7. **Preparing for interviews?** Use the [interview map](#-interview-mode) further down, and every notebook's interview corner.

### Part 0 · Foundations

| # | Notebook | Inside |
|---|---|---|
| F1 | [**The math toolkit**](notebooks/00_foundations/01_math_toolkit.ipynb) | vectors, matrices, eigen/SVD, gradients, chain rule, matrix calculus, probability, MLE, Bayes, convexity |
| F2 | [**Real-world data is messy**](notebooks/00_foundations/02_real_world_data.ipynb) | a messy client extract: parsing, duplicates, sentinels, MCAR/MAR/MNAR, **leakage**, time splits, pipelines |
| F3 | [**Evaluation metrics**](notebooks/00_foundations/03_evaluation_metrics.ipynb) | precision vs recall explained to a client, cost-based thresholds, ROC/PR from scratch, AUC proof, calibration |

### Part 1 · Supervised learning

| # | Notebook | Inside |
|---|---|---|
| S1 | [**Linear regression**](notebooks/01_supervised/01_linear_regression.ipynb) | normal equation derived, projection geometry, coefficient variance, VIF, residual diagnostics |
| S2 | [**Gradient descent**](notebooks/01_supervised/02_gradient_descent.ipynb) | convergence proof, condition number, SGD, momentum, Adam (matches PyTorch), Rosenbrock race |
| S3 | [**Logistic regression**](notebooks/01_supervised/03_logistic_regression.ipynb) | cross-entropy from MLE, gradient & Hessian derived, Newton/IRLS, odds ratios, softmax |
| S4 | [**Regularisation & bias–variance**](notebooks/01_supervised/04_regularization_bias_variance.ipynb) | bias–variance proof + simulation, ridge via SVD, lasso by coordinate descent, CV, learning curves |
| S5 | [**k-NN & naive Bayes**](notebooks/01_supervised/05_knn_and_naive_bayes.ipynb) | curse of dimensionality quantified, Gaussian NB, a spam filter with Laplace smoothing |
| S6 | [**Decision trees**](notebooks/01_supervised/06_decision_trees.ipynb) | entropy & Gini derived, CART from scratch, cost-complexity pruning |
| S7 | [**Random forests, end to end**](notebooks/01_supervised/07_random_forests.ipynb) | why averaging works, OOB, every hyperparameter, tuning, importance traps, a messy churn project |
| S8 | [**Gradient boosting**](notebooks/01_supervised/08_gradient_boosting.ipynb) | functional gradient descent, **XGBoost gain formula derived** and built, early stopping, monotonic constraints |
| S9 | [**Support vector machines**](notebooks/01_supervised/09_svm.ipynb) | margin, hinge loss, the dual via KKT, kernel trick, kernel SVM from scratch |
| S10 | [**Build your own neural network**](notebooks/01_supervised/10_neural_networks.ipynb) | ReLU, backprop as a table, gradient checking, a NumPy net learning the moons |
| S11 | [**Transformers & GPT-2 from scratch**](notebooks/01_supervised/11_transformers_gpt2.ipynb) | *Attention Is All You Need* explained with pictures: BPE, positional clocks, √d_k derived, multi-head, GPT-2 in ~100 lines (logits match Hugging Face), a tiny GPT trained on a laptop |
| S12 | [**TinyNet in PyTorch**](notebooks/01_supervised/12_tinynet_pytorch.ipynb) | check every gradient against NumPy, spot a scaling mistake, compare GD and Adam on two moons |

### Part 2 · Unsupervised learning

| # | Notebook | Inside |
|---|---|---|
| U1 | [**K-means clustering**](notebooks/02_unsupervised/01_kmeans_clustering.ipynb) | assign → move → repeat, the elbow, where k-means fails (and DBSCAN) |
| U2 | [**PCA**](notebooks/02_unsupervised/02_pca.ipynb) | shadows of data, components as new axes, 64-D digits in 2-D |
| U3 | [**Hierarchical clustering & DBSCAN**](notebooks/02_unsupervised/03_hierarchical_and_dbscan.ipynb) | linkages and Ward's cost derived, agglomerative + DBSCAN from scratch (match SciPy / sklearn), dendrograms, k-distance ε, silhouette, a customer-segmentation workflow with stability checks |
| U4 | [**Gaussian mixtures & EM**](notebooks/02_unsupervised/04_gaussian_mixtures_em.ipynb) | EM derived line by line, why it never goes downhill (Jensen / ELBO), GMM from scratch, k-means as a limit, BIC parameter counting, singular-covariance collapse |
| U5 | [**Anomaly detection**](notebooks/02_unsupervised/05_anomaly_detection.ipynb) | robust z (the 1.4826 derived), Mahalanobis & χ², isolation forest and LOF from scratch, PCA reconstruction, alert budgets, contextual time-series alerts |
| U6 | [**Recommender systems**](notebooks/02_unsupervised/06_recommender_systems.ipynb) | the half-empty ratings grid, item-kNN, matrix factorisation (SGD & ALS derived), NDCG, BPR for clicks, cold start, production pipelines |

### Part 3 · Reinforcement learning

| # | Notebook | Inside |
|---|---|---|
| R1 | [**MDPs & dynamic programming**](notebooks/03_reinforcement/01_mdp_dynamic_programming.ipynb) | Bellman equations derived, value & policy iteration from scratch, the contraction proof, the policy improvement theorem, a slippery warehouse, and an inventory MDP that rediscovers the (s, S) restocking rule |
| R2 | [**Bandits, Q-learning & SARSA**](notebooks/03_reinforcement/02_q_learning_sarsa.ipynb) | ε-greedy, UCB (from Hoeffding) and Thompson sampling vs a classic A/B test, TD learning, SARSA vs Q-learning on the cliff walk (checked against DP), expected SARSA, DQN in equations |
| R3 | [**Policy gradients, PPO & RLHF**](notebooks/03_reinforcement/03_policy_gradients.ipynb) | the log-derivative trick, baselines proved unbiased and measured, REINFORCE balancing a cart-pole simulated in NumPy, actor-critic, PPO's clipped objective, how RLHF / GRPO / DPO train LLMs |

## 🖼️ A few pages

<table>
<tr>
<td align="center"><img src="assets/em_steps.png" width="820" alt="EM iterations for a Gaussian mixture"/><br/><sub>U4 · EM finding three Gaussians; blended colours are points the model is unsure about, and the likelihood never goes down</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/mdp_slip.png" width="820" alt="Optimal warehouse policies at 0, 20 and 50 percent slip"/><br/><sub>R1 · the same map at 0%, 20% and 50% slip: the optimal robot moves away from the dock edge, and at 50% it learns to push into the wall</sub></td>
</tr>
</table>
<table>
<tr>
<td align="center"><img src="assets/dbscan.png" width="410" alt="DBSCAN on two moons with noise, and the k-distance plot"/><br/><sub>U3 · DBSCAN: core, border and noise points; choosing ε at the elbow</sub></td>
<td align="center"><img src="assets/svm_kernel.png" width="410" alt="Rings become separable after lifting to 3-D"/><br/><sub>S9 · the kernel trick: lift the rings and a flat plane separates them</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/isolation_forest.png" width="410" alt="Isolation forest anomaly score map"/><br/><sub>U5 · isolation forest: loners take fewer questions to isolate</sub></td>
<td align="center"><img src="assets/kmeans.gif" width="300" alt="k-means iterations"/> <img src="assets/neural_net.gif" width="300" alt="neural network decision boundary forming"/><br/><sub>U1 · k-means · S10 · a NumPy network learning</sub></td>
</tr>
</table>

## 🎤 Interview mode

Asked to code or derive one of these without an AI assistant? Here's where each is built, line by line:

| "Write / derive …" | Where |
|---|---|
| linear regression's normal equation, and why gradient descent converges | S1, S2 |
| logistic regression's gradient and Hessian; Newton's method | S3 |
| ridge, lasso (coordinate descent), the bias–variance decomposition | S4 |
| a decision tree (Gini / entropy splits), a random forest with OOB scoring | S6, S7 |
| gradient boosting and XGBoost's gain formula | S8 |
| the SVM dual and the kernel trick | S9 |
| backprop for a small network | S10 |
| scaled dot-product attention, multi-head attention, **GPT-2** | S11 |
| precision vs recall, ROC/PR AUC, choosing a threshold by cost | F3 |
| **k-means**, hierarchical clustering, **DBSCAN**, silhouette | U1, U3 |
| PCA via SVD | U2 |
| **EM for a Gaussian mixture**, and why it converges | U4 |
| isolation forest, LOF, Mahalanobis distance | U5 |
| matrix factorisation (SGD and ALS), BPR, NDCG | U6 |
| the Bellman equations, value iteration, why it converges | R1 |
| Thompson sampling / UCB vs an A/B test; Q-learning vs SARSA | R2 |
| the policy gradient, PPO's clipped loss, RLHF / GRPO / DPO | R3 |


## 🚀 Quickstart

```bash
git clone https://github.com/yadavithirwani/visual-ml-handbook.git
cd visual-ml-handbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Or just read them on GitHub: every notebook is saved with its plots. GPT-2's weight-loading cell uses `transformers` if it's installed and skips gracefully if not.

## 🤝 Contribute (yes, you, even as a beginner)

This handbook is meant to grow. **You don't need to be an expert**: the best explanations often come from someone who struggled with the idea last week.

- 😵 **Stuck on something?** [Open a "stuck on a concept" issue](../../issues/new?template=stuck-on-a-concept.yml). Your confusion is the most useful bug report there is: good questions become new pictures and sections, credited to you.
- 🐞 **Spotted a typo or a confusing sentence?** [Fix it](../../issues/new?template=fix.yml) or open a PR directly.
- 📓 **Want to write a notebook?** Copy [`notebooks/_TEMPLATE.ipynb`](notebooks/_TEMPLATE.ipynb) and pick one from the wishlist. [CONTRIBUTING.md](CONTRIBUTING.md) explains everything in five minutes.

### 📌 Wishlist: notebooks waiting for an author

| Topic | The picture that makes it click |
|---|---|
| t-SNE & UMAP | why digits separate when PCA can't |
| Convolutional neural networks | a filter sliding over an image, lighting up on edges |
| Time-series forecasting basics | lags, seasonality, and the "don't peek at the future" rule |
| Bias & fairness | same accuracy, very different error rates per group |
| NLP 1: text as numbers | bag-of-words & TF-IDF: a document becomes a bar chart of its words |
| NLP 2: word embeddings | word2vec: king − man + woman lands next to queen |
| NLP 3: RNNs & LSTMs | a conveyor belt with a memory gate, and why it forgets, which is what attention (S11) fixes |

## 🔗 Related

- 🤖 [**agentic-ai-handbook**](https://github.com/yadavithirwani/agentic-ai-handbook): the same hands-on style for LLM agents (LangGraph, Pydantic AI, MCP, coding agents, evals)
- 🧭 [**eval-atlas**](https://github.com/yadavithirwani/eval-atlas): how to evaluate any ML or AI system, open for contributions
- 🧮 [**feature-forge**](https://github.com/yadavithirwani/feature-forge): reusable, leak-free feature engineering for real projects

## 📄 License

MIT. Use the notebooks in classes, study groups and workshops; a link back is appreciated.

<div align="center"><sub>If a picture here made something click for you, a ⭐ helps the next learner find it.</sub></div>
