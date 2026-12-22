"""Run the bundled booster on a feature CSV or a synthetic smoke-test row."""
import json
from pathlib import Path
import sys
import pandas as pd
import xgboost as xgb

root = Path(__file__).parent
names = json.loads((root/"model_feature_manifest.json").read_text(encoding="utf8"))["final_features"]
model = xgb.Booster()
model.load_model(root/"xgb_obp_model.json")
if len(sys.argv)>1:
    data = pd.read_csv(sys.argv[1])[names]
else:
    print("Synthetic input with missing history. For integration testing only.")
    data = pd.DataFrame([dict(balls=0,strikes=0,inning=1,outs_when_up=0,score_diff=0,runners_on_base=0)]).reindex(columns=names)
print(pd.Series(model.predict(xgb.DMatrix(data)),name="raw_probability").to_csv(index=False))
