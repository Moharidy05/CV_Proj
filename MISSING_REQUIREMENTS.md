# Missing Requirements & Compliance Tracker (`ProjectDescriptionFall2026.pdf`)

Status audit of remaining project requirements and Deliverable 2 proof across Parts A–E.

| # | Gap / Requirement | Status | Resolution & Evidence |
| :-: | :--- | :--- | :--- |
| **1** | **Part E training proof, logs, and timings** (`train_raw.py` & `train_segmented.py` previously did not log epoch history, train time, or val inference time) | **Closed** | Both scripts updated (`src/part_e_pet_recognition/train_{raw,segmented}.py`) and retrained on CUDA (`RTX 3050`). Saved `train_log.txt`, `train_log_{raw,segmented}.txt`, `training_history.csv`, `eval_summary_{raw,segmented}.json`, and updated `pet_cls_{raw,segmented}_val_predictions.csv` in `outputs/part_e_badr_sabry/`. |
| **2** | **Part A & Part B standalone validation inference times** (previously not logged separately from epoch training time) | **Closed** | Measured on CUDA across all `3,453` val images without retraining and saved to `outputs/part_a_abdelrahman_yasser/eval_timing.json` (`137.96 s` total / `39.95 ms/img`; `10.54 s` GPU fwd / `3.05 ms/img`) and `outputs/part_b_yousef/eval_timing.json` (`138.85 s` total / `40.21 ms/img`; `21.85 s` GPU fwd / `6.33 ms/img`). |
| **3** | **Deliverable 2 — Original IDE / notebook training screenshots** | **Partial (manual owner action)** | Saved real logs/histories/curves exist for every part (A–E), and `outputs/part_d_a_saif_hendy/trainingTerminalLog.png` exists for Part D-a. Original IDE/terminal screenshots are still missing for Parts A, B, C, and D-b (do not fabricate fake screenshots). |
| **4** | **Predicted-mask training / evaluation alignment for Part E-segmented and Part D-b** | **Closed** | Added optional `pred_mask_dir` to `FineGrainedDataset` (`src/data/datasets.py`). Cached Part B predicted 4-class masks (`5,833` pet imgs in `91.07 s`) and retrained **Part E-segmented** on predicted masks (`89.43%` val acc vs. `88.57%` raw). Kept Ahmed's submitted **Part D-b** weights intact and measured exact GT-mask vs. Part-B-predicted-mask transfer on `2,293` unseen birds (`92.93%` vs. `92.50%` 5-way 5-shot, `-0.43%` delta) in `outputs/part_d_b_ahmed/eval_pred_mask_comparison.json`. |

---

## Deliverable 2 — Training Proof Audit by Part

| Part | Owner | Saved Proof Currently in `outputs/` | Manual Action Needed |
| :--- | :--- | :--- | :--- |
| **Part A** | Abdelrahman Yasser | `training_history.csv`, `training_summary.json`, `eval_timing.json`, `part_a_val_predictions.csv`, confusion matrix & sample figures | Drop original Colab/IDE terminal screenshot into `outputs/part_a_abdelrahman_yasser/` if available; otherwise present CSV logs & figures to TA. |
| **Part B** | Yousef | `training_history.csv`, `eval_timing.json`, `training_curves.png`, 12 val samples | Drop original IDE/terminal screenshot into `outputs/part_b_yousef/` if available; otherwise present CSV history & curves to TA. |
| **Part C** | Saif Hendy | `train_log.txt`, `training_history.csv`, `training_curves.png`, `eval/best/test_metrics.json`, 24 test samples | Drop original IDE/terminal screenshot into `outputs/part_c_saif_hendy/` if available; otherwise present `train_log.txt` & curves to TA. |
| **Part D-a** | Saif Hendy | `train_log.txt`, `history_stage{1,2}.csv`, `curves_stage{1,2}.png`, `val_{internal,official}_metrics.json`, **`trainingTerminalLog.png`** | **Complete** — no action needed. |
| **Part D-b** | Ahmed | `training_history.csv`, `eval_summary.json`, `training_curves.png`, `eval_pred_mask_comparison.json` | Drop original IDE/terminal screenshot into `outputs/part_d_b_ahmed/` if available; otherwise present CSV history & curves to TA. |
| **Part E** | Badr Sabry | **`train_log.txt`**, `train_log_{raw,segmented}.txt`, **`training_history.csv`**, `eval_summary_{raw,segmented}.json`, updated `pet_cls_{raw,segmented}_val_predictions.csv` | Complete run logs & timings now recorded; optionally drop a terminal screenshot into `outputs/part_e_badr_sabry/` if desired for Deliverable 2. |
