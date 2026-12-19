# Contributing to the Visual ML Handbook

Thank you for being here! 💛 This project exists to make ML *click* for beginners, and **beginners are the best people to help with that**. If something confused you, you know exactly where an explanation needs a better picture.

## Five ways to help (smallest first)

1. **⭐ Star and share** the repo with a study group or a friend learning ML.
2. **😵 Ask a question.** Open a [*stuck on a concept*](../../issues/new?template=stuck-on-a-concept.yml) issue. No question is too basic. Questions that confuse more than one person get turned into new sections, credited to you.
3. **🐞 Fix something.** Typos, a wrong number, an unclear sentence, a plot that's hard to read. Small PRs are very welcome.
4. **🖼️ Add a picture** to an existing notebook where you wish there had been one.
5. **📓 Write a notebook** from the [wishlist](README.md#-wishlist-notebooks-waiting-for-an-author) (or propose your own with the [*propose a notebook*](../../issues/new?template=new-notebook.yml) issue).

Never made a pull request before? Perfect first project. GitHub's guide [*Contributing to a project*](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project) walks you through it, and you're welcome to open a draft PR early and ask for help.

## Writing a notebook: the house style

Start from [`notebooks/_TEMPLATE.ipynb`](notebooks/_TEMPLATE.ipynb). Every notebook follows the same rhythm:

1. **The big idea** in one or two sentences, with an everyday analogy.
2. **A picture first.** Every new concept gets a plot before (or instead of) an equation.
3. **Build it from scratch** in NumPy, as small as possible, with comments on the lines beginners trip on.
4. **Check it with a library** (scikit-learn, etc.) so readers trust both versions.
5. **Break it on purpose.** Show a failure case visually and what people use instead.
6. **🎯 Recap** (a "word → plain meaning" table works well) and **✍️ Try it** (3 small exercises).

### Technical rules (CI checks the first one)

- The notebook **runs top to bottom** in a fresh kernel in **under ~1 minute** on a laptop CPU.
- Start with the standard setup cell (`from viz import *`, `style()`, `rng = np.random.default_rng(0)`) so colours, fonts and randomness match across notebooks.
- Use the colours from `viz.py` (`BLUE`, `ORANGE`, `AQUA` for classes; `SEQ` for "more/less" maps). They're picked to be colour-blind safe, so please don't add new ones.
- **No downloads.** Use generated data or scikit-learn's bundled datasets (`load_digits`, `load_breast_cancer`, `make_moons`, ...).
- **Save the notebook with its outputs**, so people can read it on GitHub without running anything.
- Name it `NN_short_topic.ipynb`, add a row to the README table, and link "Next:" at the bottom of the previous notebook.

### Writing tips

- Short sentences. Explain every symbol the first time it appears.
- Prefer "you" and "we" over "one".
- Plot titles should *say the finding* ("Training error always falls. Test error falls, then rises.") not just name the axes.
- A "🤔 Common confusion" box is the most loved part of many notebooks. Add one wherever you once got confused.

## Running locally

```bash
pip install -r requirements.txt
jupyter lab notebooks/
# before opening a PR, check everything still runs:
jupyter nbconvert --to notebook --execute --output-dir /tmp/out notebooks/*.ipynb
```

## Be kind

Everyone here is learning, including the maintainers. Be patient with questions, generous in reviews, and assume good intent. Harassment of any kind isn't tolerated.

After your first merged PR, add yourself to [CONTRIBUTORS.md](CONTRIBUTORS.md). 🎉
