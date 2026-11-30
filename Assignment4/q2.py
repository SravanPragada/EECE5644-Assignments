import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

img = plt.imread("42049.jpg")[:, :, :3].astype(float)
H, W, _ = img.shape

rows, cols = np.mgrid[0:H, 0:W]
raw = np.column_stack([rows.ravel(), cols.ravel(), img.reshape(-1, 3)])
X_full = (raw - raw.min(axis=0)) / (raw.max(axis=0) - raw.min(axis=0))

step = 8
X = X_full.reshape(H, W, 5)[::step, ::step].reshape(-1, 5)
print("image:", H, "x", W, "=", H * W, "pixels   pixels used for fitting:", len(X))

kf = KFold(n_splits=10, shuffle=True, random_state=2065)
M_list = list(range(1, 11)) + [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80]
cv_ll = []
for M in M_list:
    fold_ll = []
    for tr, va in kf.split(X):
        gmm = GaussianMixture(n_components=M, covariance_type="full", max_iter=500,
                              n_init=2, random_state=2065).fit(X[tr])
        fold_ll.append(gmm.score(X[va]))
    cv_ll.append(np.mean(fold_ll))
    print("M =", M, " average validation log-likelihood =", round(cv_ll[-1], 4), flush=True)
cv_ll = np.array(cv_ll)
best_M = M_list[int(np.argmax(cv_ll))]
print("best M =", best_M)

gmm = GaussianMixture(n_components=best_M, covariance_type="full", max_iter=500,
                      n_init=5, random_state=2065).fit(X)
labels = gmm.predict(X_full).reshape(H, W)
order = np.argsort(gmm.means_[:, 2:].mean(axis=1))
rank = np.empty(best_M, int)
rank[order] = np.arange(best_M)
gray = rank[labels] * 255.0 / (best_M - 1)
print("segments used:", len(np.unique(labels)))

plt.figure(figsize=(8, 4.5))
plt.plot(M_list, cv_ll, "o-")
plt.plot(best_M, cv_ll[M_list.index(best_M)], "r*", markersize=15, label=f"best M = {best_M}")
plt.xlabel("number of GMM components M")
plt.ylabel("average validation log-likelihood")
plt.title("GMM model order selection (10-fold CV)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("q2_cv.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].imshow(img.astype(np.uint8))
axes[0].set_title("Original image (BSDS300 #42049)")
axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
axes[1].set_title(f"GMM segmentation, M = {best_M}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("q2_segmentation.png", dpi=150)
plt.show()
