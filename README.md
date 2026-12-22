# MLB On-Base Probability｜逐球預測打席上壘機率

楊竣凱 Chun-Kai Yang · 國立中央大學資訊工程學系 · 國科會大專生研究計畫

在投手投出下一球前，打者在這個打席最終上壘的機率是多少？本研究用 MLB Statcast 逐球資料，檢驗球數、先前投球與投打歷史能提供多少資訊，並比較四種模型的機率誤差與運算成本。

**主要發現**　在 2023 年的 201,305 個打席中，隨機森林的 Brier 分數最低。XGBoost 的 Brier 僅高出 0.00017，最終擬合耗時約為隨機森林的 1/44，因此選作推論範例。若優先考慮機率誤差，隨機森林仍值得保留。

![四模型的測試誤差、排序能力、校準與耗時](results/comparison.png)

## 實驗結果

測試集含 771,870 球。每個打席的每球權重為 1 / 該打席球數，讓長短打席對整體指標的總權重相同。四個模型共用 97 項特徵。圖中各面板使用各自的刻度，請以數字判斷差距。

| 模型 | Brier ↓ | Log Loss ↓ | ROC AUC ↑ | ECE ↓ | 擬合秒數 ↓ | 整批預測秒數 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.20824** | **0.60524** | 0.60948 | **0.00351** | 112.876 | 2.003 |
| XGBoost | 0.20840 | 0.60586 | 0.60949 | 0.00605 | **2.570** | **0.071** |
| HistGradientBoosting | 0.20840 | 0.60598 | **0.60964** | 0.00652 | 9.855 | 1.033 |
| Logistic Regression | 0.20914 | 0.60908 | 0.60860 | 0.00865 | 4.805 | 0.204 |

[完整精度與超參數](results/model_comparison.csv) · [分情境結果](results/test_segment_metrics.csv) · [參數搜尋](results/hyperparameter_search_results.csv)

耗時取自原實驗單次紀錄，未含資料處理與搜尋成本，不能直接推算線上單筆延遲。四個模型的 AUC 均約 0.61，排序能力有限，未檢定微小差異的統計顯著性。

### 哪些特徵最有用？

從 141 項候選特徵保留 97 項。[消融實驗](results/feature_ablation_results.csv)中，移除 16 項投球序列特徵使驗證 Log Loss 從 0.59982 升至 0.60154，影響最大。移除獨熱編碼特徵反而降低約 0.00030，值得在新球季驗證精簡模型。

### 機率是否可信？

![XGBoost 原始機率的校準曲線](results/calibration.png)

將機率分成十個區間，逐區比較平均預測與實際上壘比例，再按權重平均絕對差。XGBoost 的 ECE 約為 0.61 個百分點，個別區間的偏差可能更大。[分箱資料](results/calibration_curve_data.csv)包含原始與 Platt 校準結果。原研究曾參考測試表現決定採用原始機率，後續應以未使用的新球季獨立確認選擇。

## 從逐球紀錄建立樣本

1. 以 game_pk 和 at_bat_number 辨識打席，按時間及 pitch_number 排序。安打、保送（含故意保送）及觸身球記為成功。失誤上壘記為失敗，排除未列入事件清單的打席。完整定義見 [訓練程式](training/mlb.py)。
2. 同打席各球共用最終標籤。輸入使用當前球數、壘包狀態、比分與歷史投打資料。以落後一期的統計與滾動窗口避免直接使用當次結果。評估情境允許使用測試季中已結束的打席。
3. 以 2021 年訓練、2022 年上半年驗證選模，合併兩段資料重訓。2022 年下半年供校準，2023 年測試。原始檔另含 2024 年資料，未納入本次切分。

## 重現流程

### 1．建立環境

在專案根目錄以 Python 3.13 執行。以下版本對應本次檢查環境，原實驗未保存完整環境鎖檔。

~~~bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS 或 Linux 改用 source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

### 2．不用原始資料即可重畫圖表與試跑模型

~~~bash
python compare.py
python predict.py
~~~

第一行讀取 results 內的 CSV，重算並核對 ECE，輸出 comparison.png 和 calibration.png。第二行以缺少球員歷史的合成樣本測試模型載入及推論，輸出只用來檢查流程。若有已完成特徵工程的 CSV，可執行 `python predict.py features.csv`，欄名須符合 [final_features](model_feature_manifest.json)，程式會按模型順序排列。

### 3．從原始資料重訓

本機原始快照共 3,032,788 筆，約 326 MB，未隨專案發布。將原檔放在 `training/mlb_statcast_data.parquet`。若自行從 [Baseball Savant](https://baseballsavant.mlb.com/statcast_search) 匯出，請按月份取得 2021–2023 全部逐球紀錄，合併並保留訓練程式 columns_to_keep 的 37 欄，將 game_date 轉為無時區 timestamp[ns] 後存為 Parquet。資料修訂、篩選範圍與版本差異可能改變結果。只有相同快照才能核對原檔雜湊。

~~~bash
python check_data.py
python -X utf8 training/mlb.py
python compare.py training
~~~

檢查程式會列出筆數、必要欄位數及 SHA-256。原檔會顯示 Original snapshot。訓練含 20 次 XGBoost 搜尋與其他模型的參數比較，請預留記憶體與時間。若校準圖視窗出現，關閉後程式會繼續。新結果寫入 training，原始基準保存在 results，根目錄的推論模型維持原版本。

**驗證範圍**　本次整理已核對原始檔與欄位、重畫圖表、重算 ECE，並測試 97 欄模型推論。表格採用既有實驗紀錄，尚未從頭重跑完整訓練。
