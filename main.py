import os
import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
import joblib

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *

from tqdm import tqdm

from PIL import ImageFile, Image
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

device = torch.device("cpu")
torch.set_num_threads(8)

print("Device:", device)

DATASET_PATH = "."
IMG_SIZE = 128
BATCH_SIZE = 256

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

train_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH,"train"),
    transform=transform
)

test_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH,"test"),
    transform=transform
)

print("Train:",len(train_dataset))
print("Test:",len(test_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = timm.create_model(
    "efficientnet_b0",
    pretrained=True,
    num_classes=0
)

model = model.to(device)
model.eval()

print("Feature size:",model.num_features)

def extract_features(loader):

    features=[]
    labels=[]

    with torch.no_grad():

        for images,targets in tqdm(loader):

            images=images.to(device)

            feats=model(images)

            features.append(feats.cpu().numpy())
            labels.append(targets.numpy())

    features=np.concatenate(features)
    labels=np.concatenate(labels)

    return features,labels

print("\nExtracting train features...")

X_train,y_train = extract_features(train_loader)

print("\nExtracting test features...")

X_test,y_test = extract_features(test_loader)

print("Feature matrix:",X_train.shape)

print("\nTraining classifier...")

clf = LogisticRegression(max_iter=1000)

clf.fit(X_train,y_train)

joblib.dump(clf,"classifier.pkl")
print("Model saved: classifier.pkl")

preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test,preds)
precision = precision_score(y_test,preds)
recall = recall_score(y_test,preds)
f1 = f1_score(y_test,preds)
roc_auc = roc_auc_score(y_test,probs)
balanced = balanced_accuracy_score(y_test,preds)
mcc = matthews_corrcoef(y_test,preds)

print("\n===== METRICS =====")

print("Accuracy:",accuracy)
print("Precision:",precision)
print("Recall:",recall)
print("F1:",f1)
print("ROC-AUC:",roc_auc)
print("Balanced Accuracy:",balanced)
print("MCC:",mcc)

print("\nClassification Report\n")
print(classification_report(y_test,preds))

cm = confusion_matrix(y_test,preds)

plt.figure(figsize=(6,6))
plt.imshow(cm,cmap="Blues")

for i in range(2):
    for j in range(2):
        plt.text(j,i,cm[i,j],ha="center",va="center",fontsize=14)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")

plt.savefig("confusion_matrix.png")
plt.show()

fpr,tpr,_ = roc_curve(y_test,probs)

plt.figure()
plt.plot(fpr,tpr,label=f"AUC={roc_auc:.3f}")
plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")
plt.legend()

plt.savefig("roc_curve.png")
plt.show()

precision_curve,recall_curve,_ = precision_recall_curve(y_test,probs)
pr_auc = auc(recall_curve,precision_curve)

plt.figure()

plt.plot(recall_curve,precision_curve,label=f"PR AUC={pr_auc:.3f}")

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision Recall Curve")
plt.legend()

plt.savefig("pr_curve.png")
plt.show()

plt.figure()

plt.hist(probs[y_test==0],bins=50,alpha=0.6,label="Real")
plt.hist(probs[y_test==1],bins=50,alpha=0.6,label="Fake")

plt.title("Prediction Probability Distribution")
plt.xlabel("Probability")
plt.ylabel("Count")

plt.legend()

plt.savefig("prob_distribution.png")
plt.show()

plt.figure()

labels=["Real","Fake"]
counts=[np.sum(preds==0),np.sum(preds==1)]

plt.bar(labels,counts)

plt.title("Prediction Distribution")

plt.savefig("prediction_distribution.png")
plt.show()

importance = np.abs(clf.coef_[0])

plt.figure(figsize=(10,4))
plt.plot(importance)

plt.title("Feature Importance (EfficientNet embeddings)")

plt.savefig("feature_importance.png")
plt.show()