<div align="center">

# 🎨 The Visual ML Handbook

### Machine learning from zero, one picture at a time

From **gradient descent** to **PCA** to **building your own neural network in NumPy**.<br/>Every idea is drawn before it's derived, built from scratch, then checked against scikit-learn.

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
- 🔌 runs **offline in under a minute**: no GPU, no downloads, no API keys

## 🗺️ The path

| # | Notebook | You'll see | Time |
|---|---|---|---|
| 01 | [**Your first model: fitting a line**](notebooks/01_your_first_model.ipynb) | Models as formulas with knobs, residuals, MSE, **the loss landscape** | 20 min |
| 02 | [**Gradient descent**](notebooks/02_gradient_descent.ipynb) | Learning rates that crawl / work / explode, **why feature scaling matters**, SGD & mini-batches, momentum | 30 min |
| 03 | [**Logistic regression**](notebooks/03_logistic_regression.ipynb) | Sigmoid, cross-entropy vs MSE, **a decision boundary swinging into place**, probability maps | 25 min |
| 04 | [**Overfitting & regularisation**](notebooks/04_overfitting_and_regularization.ipynb) | The U-shaped curve, ridge vs lasso, learning curves, **cross-validation** | 25 min |
| 05 | [**Trees & ensembles**](notebooks/05_trees_and_ensembles.ipynb) | Gini impurity, random forests voting, **gradient boosting tree by tree** | 30 min |
| 06 | [**Measuring models**](notebooks/06_measuring_models.ipynb) | The accuracy trap, confusion matrix, **precision vs recall vs threshold**, ROC & PR curves | 20 min |
| 07 | [**K-means clustering**](notebooks/07_kmeans_clustering.ipynb) | Assign → move → repeat, the elbow, **where k-means fails** (and DBSCAN) | 20 min |
| 08 | [**PCA**](notebooks/08_pca.ipynb) | Shadows of data, principal components as new axes, **64-D digits in 2-D**, compression | 30 min |
| 09 | [**Build your own neural network**](notebooks/09_build_a_neural_network.ipynb) | ReLU, backprop as a table, **gradient checking**, a NumPy net learning the moons | 40 min |

<table>
<tr>
<td align="center"><img src="assets/kmeans.gif" width="330" alt="k-means iterations"/><br/><sub>07 · k-means finding three groups</sub></td>
<td align="center"><img src="assets/neural_net.gif" width="340" alt="neural network decision boundary forming"/><br/><sub>09 · a 16-neuron NumPy network learning</sub></td>
</tr>
</table>

```mermaid
flowchart LR
    A[01 Fit a line] --> B[02 Gradient descent]
    B --> C[03 Logistic regression]
    C --> D[04 Overfitting]
    D --> E[05 Trees & ensembles]
    D --> F[06 Measuring models]
    B --> G[07 K-means]
    G --> H[08 PCA]
    C --> I[09 Your own neural network]
    B --> I
```

**New to ML?** Go 01 → 02 → 03 → 09 for the shortest path to neural networks, then come back for the rest.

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
| Support vector machines | the widest street between two classes |
| Naive Bayes | spam words as evidence piling up |
| k-nearest neighbours | "you are the average of your 5 closest friends" |
| t-SNE & UMAP | why digits separate when PCA can't |
| Convolutional neural networks | a filter sliding over an image, lighting up on edges |
| Your network in PyTorch | notebook 09 in 10 lines, with autograd |
| Attention & Transformers | a heatmap of which words look at which |
| Time-series forecasting basics | lags, seasonality, and the "don't peek at the future" rule |
| Recommender systems | matrix factorisation as filling in a ratings grid |
| Bias & fairness | same accuracy, very different error rates per group |

## 🔗 Related

- 🤖 [**agentic-ai-handbook**](https://github.com/yadavithirwani/agentic-ai-handbook): the same hands-on style for LLM agents (LangGraph, Pydantic AI, MCP, coding agents, evals)
- 🧭 [**eval-atlas**](https://github.com/yadavithirwani/eval-atlas): how to evaluate any ML or AI system, open for contributions
- 🧮 [**feature-forge**](https://github.com/yadavithirwani/feature-forge): reusable, leak-free feature engineering for real projects

## 📄 License

MIT. Use the notebooks in classes, study groups and workshops; a link back is appreciated.

<div align="center"><sub>If a picture here made something click for you, a ⭐ helps the next learner find it.</sub></div>
