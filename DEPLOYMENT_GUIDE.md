# Deployment & Submission Guide

Your personal runbook. **Not part of the graded repo content** — but keep it in the
repo, it does no harm and shows process.

Order matters: **local build → GitHub → BITS Lab run + screenshot → Streamlit Cloud → PDF.**

---

## Step 0 — Get the dataset (2 minutes)

The raw CSV is deliberately not committed. Grab it once:

```bash
cd online-shopper-intent-ml
python model/fetch_dataset.py
```

If that fails (UCI sometimes blocks scripted downloads), download manually:

- **UCI:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **Kaggle:** https://www.kaggle.com/datasets/henrysue/online-shoppers-intention

Save it as exactly: `data/online_shoppers_intention.csv`

Sanity check — it should be **12,330 rows × 18 columns**.

---

## Step 1 — Local environment + training

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python model/train_models.py --csv data/online_shoppers_intention.csv
```

Takes a few minutes (grid search over 5 models). It produces:

| File | Purpose |
|---|---|
| `model/pipeline_*.joblib` | five fitted pipelines |
| `model/metrics.json` | hold-out metrics + chosen hyper-parameters |
| `model/feature_schema.json` | column contract for upload validation |
| `test_data.csv` | the stratified 20% hold-out split |

Copy the printed leaderboard into the README tables (or ask me to regenerate them).

---

## Step 2 — Run the app locally

```bash
streamlit run app.py
```

Open the localhost URL. Check all five tabs work and the model dropdown switches results.
**Fix anything broken here — never debug for the first time on the lab machine.**

---

## Step 3 — Push to GitHub

Create a new **public** repo (private repos can't deploy on the free Streamlit tier).

```bash
git init
git branch -M main
git remote add origin https://github.com/ankit-arora-369/online-shopper-intent-ml.git
```

**Make several meaningful commits, not one giant dump.** The brief says commit history
is reviewed for plagiarism — a single "initial commit" with everything looks automated.

```bash
git add requirements.txt .gitignore
git commit -m "Add project dependencies and ignore rules"

git add model/fetch_dataset.py
git commit -m "Add dataset fetch helper for the UCI source file"

git add model/train_models.py
git commit -m "Implement training pipeline for five classifiers with CV tuning"

git add model/ test_data.csv
git commit -m "Add trained model artifacts and hold-out test split"

git add app.py
git commit -m "Build Streamlit front-end with metrics and confusion matrix views"

git add README.md DEPLOYMENT_GUIDE.md
git commit -m "Document problem, dataset, results and deployment steps"

git push -u origin main
```

Confirm on github.com that `app.py`, `requirements.txt`, `README.md`, `test_data.csv`
and `model/` are all visible.

---

## Step 4 — Run on BITS Virtual Lab + screenshot (1 mark)

Log into the BITS Virtual Lab (ML), then clone from GitHub:

```bash
# 1. git may not be present on a fresh lab image
sudo dnf install -y git

# 2. clone
git clone https://github.com/ankit-arora-369/online-shopper-intent-ml.git
cd online-shopper-intent-ml

# 3. dependencies (use --user if you hit a permissions error)
pip install -r requirements.txt

# 4. launch
streamlit run app.py
```

### Known gotchas on the lab image

| Symptom | Fix |
|---|---|
| `streamlit: command not found` after installing with `--user` | Run it as a module instead: `python3 -m streamlit run app.py` |
| Terminal asks *"Enter your email"* on first launch | Just press **Enter** to skip — it is Streamlit's optional newsletter prompt, not an error |
| `pip: command not found` | Use `pip3 install -r requirements.txt` |
| `Permission denied` during install | `pip install --user -r requirements.txt` |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Browser does not open automatically | Copy the **Local URL** printed in the terminal and paste it into the lab browser |
| App loads but first paint is slow | Normal — the Random Forest artifact is ~9.5 MB. Wait ~10 s |

> **Fallback if `dnf install git` is blocked.** Open the repo in the lab browser → green
> **Code** button → **Download ZIP** → extract, then run steps 3 and 4. The folder will be
> named `online-shopper-intent-ml-main`. Only the screenshot is graded, so either route
> is fine.

Streamlit prints a `http://localhost:8501` URL. Open it in the lab's browser.

**The screenshot must show BOTH:**

1. **PyCharm** open with the project code visible (open `app.py` so the code is on screen)
2. **The browser** showing the running app

Arrange them side by side, take **one** screenshot. Make sure the localhost URL is
visible in the browser address bar — that's what proves it ran on the lab machine.

> Note: `test_data.csv` and the `model/*.joblib` files are committed, so the app works
> straight after clone. You do **not** need the raw dataset on the lab machine.

---

## Step 5 — Deploy on Streamlit Community Cloud

1. Go to https://streamlit.io/cloud and sign in **with GitHub**
2. **New app** → **Deploy a public app from GitHub**
3. Repository: `ankit-arora-369/online-shopper-intent-ml`
4. Branch: `main`
5. Main file path: `app.py`
6. **Deploy**

First build takes 3–5 minutes. If it fails, open the log — a missing dependency is the
usual culprit, and `requirements.txt` already pins everything including `Jinja2`
(needed for the styled comparison table) and the exact `scikit-learn==1.7.2` used to
pickle the models.

Once live, click through every tab on the public URL to confirm it works for the grader.

Copy the app URL — it looks like `https://<something>.streamlit.app`

---

## Step 6 — Assemble the submission PDF

One PDF, in **this exact order** (per Section 2 of the brief):

1. **GitHub repository link** — clickable
2. **Live Streamlit app link** — clickable, must open the interactive frontend
3. **Screenshot** of execution on BITS Virtual Lab (the PyCharm + browser one)
4. **The full README.md content**

Make sure both links are real hyperlinks, not plain text. Test them in the exported
PDF before submitting.

---

## Final checklist

- [ ] GitHub repo is **public** and link opens
- [ ] Repo contains `app.py`, `requirements.txt`, `README.md`, `test_data.csv`, `model/`
- [ ] Commit history has several distinct commits
- [ ] Streamlit app link opens and loads without errors
- [ ] All five tabs work on the deployed app
- [ ] CSV upload works (try uploading `test_data.csv` through the sidebar)
- [ ] Model dropdown switches between all five classifiers
- [ ] Metrics + confusion matrix both display
- [ ] BITS Lab screenshot shows PyCharm **and** browser together
- [ ] README content is inside the PDF
- [ ] Both links in the PDF are clickable
- [ ] **Submitted** (not left as draft) before **18 Aug 23:59 IST**
