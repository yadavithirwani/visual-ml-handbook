<div align="center">

# 🎨 The Visual ML Handbook

### Machine learning from zero, one picture at a time

Supervised, unsupervised and reinforcement learning, from **gradient descent** to **random forests** to **your own neural network**.<br/>Every idea is drawn, derived step by step, built from scratch, then checked against scikit-learn.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](#-quickstart)
[![NumPy](https://img.shields.io/badge/built_from_scratch-NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](notebooks/)
[![scikit-learn](https://img.shields.io/badge/checked_with-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](notebooks/)
[![Beginner friendly](https://img.shields.io/badge/level-beginner_friendly-2ea44f?style=for-the-badge)](#%EF%B8%8F-the-path)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-ff69b4?style=for-the-badge)](CONTRIBUTING.md)

<img src="assets/gradient_descent.gif" width="560" alt="Gradient descent walking down a loss surface while the fitted line improves"/>

</div>

---

## ✨ Why this exists

I learn best by *seeing* things. Most ML material starts with equations; this handbook starts with a picture, an everyday analogy ("a hiker in fog", "a game of 20 questions", "a teapot's shadow"), and code small enough to read in one sitting. The maths comes after, once you already know what it's describing.

Every notebook:
- 🖼️ **shows before it tells**: plots, animations-in-panels, and "watch it learn" snapshots
- 🧱 **builds it from scratch** in NumPy, then checks the answer against scikit-learn
- 💥 **breaks it on purpose**: too-big learning rates, overfitting, bad starts, so you learn the failure modes
- 🎯 ends with a **recap table** and ✍️ **try-it exercises**
- 📐 **goes to the maths**: every formula derived line by line, deep enough to study from a printout
- 🔌 runs **offline on a laptop**: no GPU, no downloads, no API keys

## 🗺️ The path

The handbook reads like a textbook, in four parts. Each notebook derives the maths step by step (numbered equations you can cite), builds the algorithm from scratch in readable NumPy, checks it against scikit-learn or PyTorch, then covers hyperparameters, messy real-world data and an **interview corner** with write-it-from-memory code.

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

### Part 2 · Unsupervised learning

| # | Notebook | Inside |
|---|---|---|
| U1 | [**K-means clustering**](notebooks/02_unsupervised/01_kmeans_clustering.ipynb) | assign → move → repeat, the elbow, where k-means fails (and DBSCAN) |
| U2 | [**PCA**](notebooks/02_unsupervised/02_pca.ipynb) | shadows of data, components as new axes, 64-D digits in 2-D |
| U3 | [**Hierarchical clustering & DBSCAN**](notebooks/02_unsupervised/03_hierarchical_and_dbscan.ipynb) | linkages and Ward's cost derived, agglomerative + DBSCAN from scratch (match SciPy / sklearn), dendrograms, k-distance ε, silhouette, a customer-segmentation workflow with stability checks |
| U4 | [**Gaussian mixtures & EM**](notebooks/02_unsupervised/04_gaussian_mixtures_em.ipynb) | EM derived line by line, why it never goes downhill (Jensen / ELBO), GMM from scratch, k-means as a limit, BIC parameter counting, singular-covariance collapse |
| U5 | [**Anomaly detection**](notebooks/02_unsupervised/05_anomaly_detection.ipynb) | robust z (the 1.4826 derived), Mahalanobis & χ², isolation forest and LOF from scratch, PCA reconstruction, alert budgets, contextual time-series alerts |
| U6 | [**Recommender systems**](notebooks/02_unsupervised/06_recommender_systems.ipynb) | the half-empty ratings grid, item-kNN, matrix factorisation (SGD & ALS derived), NDCG, BPR for clicks, cold start, production pipelines |

### Part 3 · Reinforcement learning *(coming)*

MDPs and the Bellman equations, value & policy iteration, Q-learning, policy gradients.

<table>
<tr>
<td align="center"><img src="assets/kmeans.gif" width="330" alt="k-means iterations"/><br/><sub>U1 · k-means finding three groups</sub></td>
<td align="center"><img src="assets/neural_net.gif" width="340" alt="neural network decision boundary forming"/><br/><sub>S10 · a 16-neuron NumPy network learning</sub></td>
</tr>
</table>

```mermaid
flowchart LR
    F1[F1 Math] --> S1[S1 Linear regression]
    F2[F2 Messy data] --> S7
    F3[F3 Metrics] --> S3
    S1 --> S2[S2 Gradient descent] --> S3[S3 Logistic regression] --> S4[S4 Regularisation]
    S4 --> S6[S6 Trees] --> S7[S7 Random forests] --> S8[S8 Boosting]
    S3 --> S9[S9 SVM]
    S2 --> S10[S10 Neural nets] --> S11[S11 Transformers & GPT-2]
    U2 --> U6[U6 Recommenders]
    F1 --> U2[U2 PCA]
    S2 --> U1[U1 K-means]
```

**New to ML?** F1 → S1 → S2 → S3 → S10 is the shortest path to neural networks. **Preparing for interviews?** Every notebook ends with an interview corner.

## 🚀 Quickstart

```bash
git clone https://github.com/yadavithirwani/visual-ml-handbook.git
cd visual-ml-handbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Or just read them on GitHub: every notebook is saved with its plots.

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
| Your network in PyTorch | S10 in 10 lines, with autograd |
| Time-series forecasting basics | lags, seasonality, and the "don't peek at the future" rule |
| Bias & fairness | same accuracy, very different error rates per group |

## 🔗 Related

- 🤖 [**agentic-ai-handbook**](https://github.com/yadavithirwani/agentic-ai-handbook): the same hands-on style for LLM agents (LangGraph, Pydantic AI, MCP, coding agents, evals)
- 🧭 [**eval-atlas**](https://github.com/yadavithirwani/eval-atlas): how to evaluate any ML or AI system, open for contributions
- 🧮 [**feature-forge**](https://github.com/yadavithirwani/feature-forge): reusable, leak-free feature engineering for real projects

## 📄 License

MIT. Use the notebooks in classes, study groups and workshops; a link back is appreciated.

<div align="center"><sub>If a picture here made something click for you, a ⭐ helps the next learner find it.</sub></div>
