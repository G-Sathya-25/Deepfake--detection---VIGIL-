# Run this ONCE in Colab (after the setup cell that defines PROJECT, vf_v2, vf_core).
# It re-scores the held-out TEST videos with the saved model and writes web_metrics.json
# (accuracy, precision, recall, F1, AUC, and the exact confusion matrix) for the web dashboard and PDF.
import json, numpy as np, pandas as pd, torch, torchvision, torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

THRESHOLD = 0.5
dev = "cuda" if torch.cuda.is_available() else "cpu"
te = pd.read_csv(f"{PROJECT}/metadata_v2_splits.csv")
te = te[te.split == "test"].reset_index(drop=True)

net = torchvision.models.efficientnet_b0(weights=None); net.classifier[1] = nn.Linear(1280, 2)
net.load_state_dict(torch.load(f"{PROJECT}/v2_forgery_best.pt", map_location=dev)); net = net.to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

scores = []
for r in te.itertuples():
    z = np.load(f"{PROJECT}/features_v2/{r.compression}__{r.label}__{r.video_id}.npz")
    x = torch.from_numpy(np.stack(vf_v2.load_jpgs(z))).permute(0, 3, 1, 2).float().div(255).to(dev)
    with torch.no_grad():
        scores.append(net((x - mean) / std).softmax(1)[:, 1].mean().item())
scores = np.array(scores)
y = (te.label == "FAKE").values.astype(int)
q = scores > THRESHOLD                      # same rule as used when test_metrics_v2.json was written

compression_acc = json.load(open(f"{PROJECT}/test_metrics_v2.json"))["compression"]["dct_only"]["test_acc"]
W = dict(threshold=THRESHOLD, n=int(len(y)),
         accuracy=accuracy_score(y, q), precision=precision_score(y, q, zero_division=0),
         recall=recall_score(y, q, zero_division=0), f1=f1_score(y, q, zero_division=0),
         roc_auc=roc_auc_score(y, scores), compression_accuracy=compression_acc,
         confusion_matrix=confusion_matrix(y, q, labels=[0, 1]).tolist())    # [[TN, FP], [FN, TP]]
json.dump(W, open(f"{PROJECT}/web_metrics.json", "w"), indent=2, default=float)
print(json.dumps(W, indent=2, default=float))
print("Check: accuracy should match forgery_at_0_5 in test_metrics_v2.json (about 0.9284, n = 852).")
