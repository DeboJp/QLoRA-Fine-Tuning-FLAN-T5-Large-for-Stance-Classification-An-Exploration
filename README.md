# QLoRA Fine-Tuning FLAN-T5-Large for Stance Classification: An Exploration

![Flan-T5-Large-for-Classification](Visualizations/FlanT5L.png)
Batched QLoRA fine-tuning of FLAN-T5-Large for three-way stance classification, with systematic evaluation of clustering, embedding probes, and full model inference
<br>
<br>

> **Disclosure**: To protect data licensing/privacy, **no raw datasets, CSVs, or code artifacts** are shared. This document reports methodology, engineering constraints, and empirical outcomes. All plots are illustrative snapshots from the experiments.

---

## 0. Motivation & Framing

The project investigated whether **qLoRA fine-tuning of FLAN-T5L** could make the model more effective for a **three-way stance classification** task (*against*, *in-favor*, *neutral-or-unclear*).  

Our working hypotheses:  
1. Fine-tuning would **reshape the embedding space**, making class boundaries more distinct.  
2. If the representation became more separable, **unsupervised clustering** might reveal label structure.  
3. Even if clustering failed, **downstream probes** on top of embeddings could capture class differences more efficiently than prompting.  
4. Direct inference from a fine-tuned model might still outperform all probing approaches.  



---

## 1. Problem Framing & Data

Task: sentence-level stance detection with three semantically close labels, where **neutral/unclear** is inherently ambiguous and overlaps both polarities.

Data: a balanced, deduplicated training subset (~23% of total; ≈ equal class counts), plus stratified held-out splits to mimic real-world skew. A much larger out-of-sample corpus (~5×) was used to sanity-check external validity.

Preprocessing: conservative sanitization (lowercasing; stripping URLs/emails/phones; emoji removal). We tested stricter variants (letters-only, letters+apostrophes/hyphens). **Aggressive stripping degraded accuracy** due to loss of negation and stance cues; baseline cleaning was retained.

---

## 2. Infrastructure & Constraints

### Compute & memory
- **Colab GPUs** with strict time limits (2h) were the main training environment.  
- Inference had to be pushed to **CPU**, where we implemented a batching strategy (10k samples per batch) to scale to **~1M+ examples** without exhausting RAM.  
- To fit large models under GPU memory ceilings, we explored **8-bit quantization** and partial layer freezing. Quantization degraded accuracy slightly, but was **essential to keep the moving** due to limited resources.  

### Engineering strategies
- We wrote helpers to handle **batched inference** and accumulate metrics incrementally.  
- We cached **encoder outputs** to disk (`.npz` files) to avoid recomputing embeddings each time.  
- Evaluation losses were sometimes skipped (too slow in Colab); instead, **training loss trends and downstream probe performance** became our main diagnostic(not ideal).  

---

## 3. Prompting vs Fine-Tuning(FT)

We first tested the **base FLAN-T5 with prompt tuning**. Prompt tweaks occasionally shifted metrics by +1–2 f1 macro points, but often caused *neutral* to collapse into the majority classes.  

When attempting to finetune we realized, model was too massive to fully fit on GPU for a base test with fully fine-tuned model.

Thus we moved to **qLoRA adapters**; Parameter-Efficient Fine-Tuning(PEFT):  
- The best qLoRA-FT models produced **+0.15 F-score improvement** over the base prompted model.  
- The gains were most pronounced on *neutral*, which remained hard but became at least partially recoverable.  
- The best results came from **“overfit-looking” runs**: models where we chose hyperparameters to perfectly fit the small balanced training set, which actually generalized better downstream.  
    - Hyper-Parameters Most Played with: `LoRa_dropout`, `rank`, `alpha`,`learning_rate`,`epochs`,`decay`,`warmup`,`count_of_unfrozen_layers`, `optimizer`.


**Takeaway**: qLoRA fine-tuning provided a decisive improvement over prompt engineering.

---

## 4. Clustering Diagnostics

One of our central hypotheses was that fine-tuning might make the encoder’s latent space **naturally clusterable**. We put this to the test with multiple diagnostics.

- **KMeans** clustering across k=2…10.  
- **Inertia (Elbow)**, **Silhouette scores**, and **Adjusted Rand Index (ARI)** against ground truth labels.  
- Visualizations with **PCA** (2D) and **t-SNE** (2D and 3D).  

**Findings:**  
- Pre-FT embeddings: **ARI ≈ 0.01**, indistinguishable from random.  
- Post-FT: ARI crept up to **~0.07–0.11**. Better, but still far from useful.  
- Elbow and silhouette curves gave no decisive “k”.  
- PCA/t-SNE: class manifolds overlapped heavily, even in 3D.  

We even tried **overlaying true labels vs cluster IDs** to see if some alignment emerged — it didn’t.  

**Conclusion:**  
Fine-tuning did improve the space, but **unsupervised clustering would not viable** for this task.  

**Figures**:  
- PCA projections (true labels vs cluster IDs).  
    <p align="center">
    <img src="Visualizations/PCA projection True Label.png" alt="PCA" width="250"/>
    <img src="Visualizations/PCA Projection Cluster.png" alt="PCA+Cluster" width="250"/>
    </p>
- t-SNE 2D/3D (true vs predicted clusters).  
  <p align="center">
    <img src="Visualizations/t-SNE True Labels.png" alt="t-SNE" width="250"/>
    <img src="Visualizations/t-SNE Cluster Projections.png" alt="t-SNE + Cluster" width="250"/>
    <img src="Visualizations/t-SNE True Labels 3D.png" alt="t-SNE" width="280"/>
    </p>   
- Elbow, Silhouette, and ARI vs k curves.  
  <p align="center">
    <img src="Visualizations/Elbow, clusters vs sum of sq distance.png" alt="Elbow Graph" width="250"/>
    <img src="Visualizations/silhouette score vs Clusters k.png" alt="silhouette" width="250"/>
    <img src="Visualizations/Adjusted Rand Index (ARI) vs Clusters k.png" alt="Adjusted Rand Index(ARI)" width="250"/>
    </p> 

---

## 5. Probing the Encoder

Since clustering was unpromising, we evaluated how **supervised probes** performed on just Flan-T5L's frozen embeddings.

### Models tested
- **Logistic Regression**: established a linear probe baseline.  
- **MLP with one hidden layer**: tested non-linear recoverability with minimal complexity.  
- **XGBoost**: gradient-boosted trees as a non-linear, non-neural benchmark.  
- **RandomForest**: performance was broadly similar to XGBoost, with no consistent advantage either way.

### Results
- Logistic regression improved from ~0.58 (base embeddings) to ~0.62 (post-FT).  
- MLP, RandomForest, and XGBoost probes both plateaued around **~0.73 accuracy / ~0.71 macro-F1**.  
- Attempts to enhance probes —  
  - Adding **cluster IDs** or **distances to centroids** as features,  
  - Running **PCA denoising** before classification,  
  - or stacking probes in ensembles —  
  all gave **negligible gains**.  

### Sanitization experiments
- **Baseline cleaning** (lowercasing, strip URLs/emails/emojis) worked best.  
- Stricter variants — *letters only* or *letters+apostrophes/hyphens* — slightly reduced performance, with the assumption that it erased cues like **negations** or compound stance markers (*“pro-vaccine”*).  

**Figures**:  
- Confusion matrices for MLP, XGBoost, RandomForest and FT model (showing *neutral* overlap).  
  <p align="center">
    <img src="Visualizations/confusion_mlp_test.png" alt="MLP/NN" width="250"/>
    <img src="Visualizations/confusion_xgb_test.png" alt="XGBOOST" width="250"/>
    <img src="Visualizations/confusion_rf_test.png" alt="RandomForest" width="250"/>
    <img src="Visualizations/confusion_ft_test.png" alt="QLORA Fine-Tuned" width="250"/>
    </p>   
- Bar chart comparing performance across probes vs the FT model.  
    <p align="center">
    <img src="Visualizations/model_comparison_TEST_only.png" alt="Model Compaisons" width="500"/>
    </p>

**Takeaway:**  
Post-FT embeddings are **not linearly separable**, but **non-linear probes** can partially recover class structure. Still, they cap out around ~71%, similar but short of the FT model.

---

## 6. Direct qLoRA-FT Inference

Finally, we evaluated **the QLoRA fine-tuned whole model itself as a classifier**, rather than just as an embedding generator.

- On the held-out test set: **~72% accuracy**.  
- On a much larger set simulating real-world corpus (~5× scale of test): **~80.4% accuracy**.  

This outperformed all probing strategies. The FT model’s decoder captured nuances that embeddings alone did not encode in a separable way.  

---

## 7. Engineering Insights

This project was as much about **engineering around constraints** as it was about modeling.

- **Quantization** (8-bit) was critical to fit LoRA-FLAN-T5L on smaller GPUs. While accuracy dipped, quantization enabled iterative development. LoRA itself was not enough to fit on GPU.  
- **Batching strategies** on CPU made large-scale inference tractable (~1M items, without blowing memory). Inference was seemingly faster on local CPU as well vs. gCollab's cloud gpu, when compared. **Batched Fine-Tuning** also made the project progress significantly faster.
- **Caching embeddings** saved countless reruns; this + controled reused helper functions for sanitizations,batching, inference, etc. also guaranteed experimental control when comparing probes and results.
- **Overfitting as strategy**: paradoxically, the models that fit the balanced training set “too well” generalized best downstream, likely because the imbalance in the real world mirrored the balanced training distribution less closely.  

---

## 8. Summary of Findings

1. **qLoRA FT beats prompting** by a wide margin (+0.15 F-score).  
2. **Clustering fails**: no natural k, ARI remained low, t-SNE messy even after FT.  
3. **Probes work but plateau**: MLP/XGBoost stabilize around 0.71 acc / 0.69 macro-F1.  
4. **Sanitization matters**: conservative preprocessing is best; aggressive stripping harms stance cues.  
5. **Direct qLoRA-FT inference is best**: 72% on test, ~80.4% on external set.  
6. **Neutral class** remains the bottleneck; ambiguous, overlapping semantics drag macro-F1.  

---

## 9. Looking Ahead

The work leaves several open doors:  
- **Contrastive objectives** (e.g. supervised contrastive, SimCSE-style) to explicitly cluster embeddings.  
- **Ensembles** combining FT model predictions with non-linear probes for robustness. 
- **Full Fine-Tuning and LoRA** how much better would the model perform if not quantized and fully trained, as well on a much larget data set. 
- Deeper error analysis on *neutral* examples to see if data quality, label ambiguity, or model limits are the cause.  

---

## 10. Visual Guide

Recommended figures to include for GitHub readers:  

1. Exploration Pipeline sketch (sanitization → encoder → embeddings+probes vs FT inference).  
   <p align="center">
    <img src="pipeline_qLoRA_full.svg" alt="Exploration Pipeline" width=100%/>
    </p>  
2. PCA/t-SNE plots (showing weak cluster structure pre vs post FT).  
   <p align="center">
    <img src="Visualizations/k3 Cluster on base Flan-T5-Large.png" alt="PCA+Cluster" width="250"/>
    <img src="Visualizations/k3 Cluster on FT Flan-T5-Large.png" alt="PCA+Cluster+FT" width="250"/>
    </p>  
3. Clustering diagnostics (elbow, silhouette, ARI vs k).  
    <p align="center">
    <img src="Visualizations/Elbow, clusters vs sum of sq distance.png" alt="Elbow Graph" width="250"/>
    <img src="Visualizations/silhouette score vs Clusters k.png" alt="silhouette" width="250"/>
    <img src="Visualizations/Adjusted Rand Index (ARI) vs Clusters k.png" alt="Adjusted Rand Index(ARI)" width="250"/>
    </p> 
4. Confusion matrices (MLP, XGBoost, FT).  
    <p align="center">
    <img src="Visualizations/confusion_mlp_test.png" alt="MLP/NN" width="250"/>
    <img src="Visualizations/confusion_xgb_test.png" alt="XGBOOST" width="250"/>
    <img src="Visualizations/confusion_rf_test.png" alt="RandomForest" width="250"/>
    <img src="Visualizations/confusion_ft_test.png" alt="QLORA Fine-Tuned" width="250"/>
    </p>   
5. Performance comparison chart (LogReg vs MLP vs XGBoost vs FT).  
   <p align="center">
    <img src="Visualizations/model_comparison_TEST_only_ALL.png" alt="Model Compaisons All" width="500"/>
    </p>

---

## Closing Reflection

Throughout this project we were **interrogating the model space from multiple angles**. We tried clustering, dimensionality reduction, probes, sanitization strategies, quantization hacks, batching pipelines, playing with weights and hyperparameters and direct fine-tuning. Some ideas failed outright, but each dead end clarified where the model’s strengths and limits lie, for Stance Classification at least.  

qLoRA fine-tuning on a small balanced set can deliver **substantial downstream gains** and scale gracefully to larger real-world corpora, even when unsupervised diagnostics suggest the representation space is still messy.

---
*Author: [Debo Jyoti Paul](https://github.com/DeboJP)*  
*Image Credits: Flan T5 - Fabio Matricardi*