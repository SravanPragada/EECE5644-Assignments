import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0e, expit
from scipy.optimize import minimize, check_grad, brentq
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold

rng = np.random.default_rng(2065)
r_neg, r_pos, sigma = 2.0, 4.0, 1.0


def generate(N):
    y = rng.choice([-1, 1], N)
    theta = rng.uniform(-np.pi, np.pi, N)
    radius = np.where(y == -1, r_neg, r_pos)
    X = radius[:, None] * np.column_stack([np.cos(theta), np.sin(theta)]) + sigma * rng.normal(size=(N, 2))
    return X, y


Xtr, ytr = generate(1000)
Xte, yte = generate(10000)


def log_pdf_radius(rho, rad):
    z = rad * rho / sigma**2
    return -(rho**2 + rad**2) / (2 * sigma**2) + np.log(i0e(z)) + z


def optimal_predict(X):
    rho = np.linalg.norm(X, axis=1)
    return np.where(log_pdf_radius(rho, r_pos) > log_pdf_radius(rho, r_neg), 1, -1)


rho_star = brentq(lambda p: log_pdf_radius(p, r_pos) - log_pdf_radius(p, r_neg), 2.0, 4.0)
perr_opt = np.mean(optimal_predict(Xte) != yte)
print("optimal boundary radius =", round(rho_star, 4), " optimal test P(error) =", perr_opt)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2065)
folds = list(skf.split(Xtr, ytr))

C_list = np.logspace(-2, 3, 11)
width_list = np.logspace(-1, 1, 11)
svm_cv = np.zeros((len(width_list), len(C_list)))
for i, s in enumerate(width_list):
    for j, C in enumerate(C_list):
        errs = []
        for tr, va in folds:
            clf = SVC(kernel="rbf", C=C, gamma=1 / (2 * s**2)).fit(Xtr[tr], ytr[tr])
            errs.append(np.mean(clf.predict(Xtr[va]) != ytr[va]))
        svm_cv[i, j] = np.mean(errs)
bi, bj = np.unravel_index(np.argmin(svm_cv), svm_cv.shape)
best_width, best_C = width_list[bi], C_list[bj]
print("SVM best kernel width =", round(best_width, 4), " best C =", round(best_C, 4),
      " CV P(error) =", round(svm_cv[bi, bj], 4))

print("SVM CV P(error) vs C at best width:", np.round(svm_cv[bi, :], 4))
print("SVM CV P(error) vs width at best C:", np.round(svm_cv[:, bj], 4))

svm = SVC(kernel="rbf", C=best_C, gamma=1 / (2 * best_width**2)).fit(Xtr, ytr)
perr_svm = np.mean(svm.predict(Xte) != yte)
print("SVM test P(error) =", perr_svm, " support vectors =", svm.n_support_.sum())


def unpack(w, P):
    W1 = w[:2 * P].reshape(2, P)
    b1 = w[2 * P:3 * P]
    w2 = w[3 * P:4 * P]
    b2 = w[4 * P]
    return W1, b1, w2, b2


def forward(w, X, P):
    W1, b1, w2, b2 = unpack(w, P)
    a = X @ W1 + b1
    h = a**2
    s = h @ w2 + b2
    return a, h, s


def loss_grad(w, X, t, P):
    W1, b1, w2, b2 = unpack(w, P)
    a, h, s = forward(w, X, P)
    N = len(X)
    loss = np.mean(np.logaddexp(0, s) - t * s)
    ds = (expit(s) - t) / N
    gw2 = h.T @ ds
    gb2 = ds.sum()
    da = np.outer(ds, w2) * 2 * a
    gW1 = X.T @ da
    gb1 = da.sum(axis=0)
    return loss, np.concatenate([gW1.ravel(), gb1, gw2, [gb2]])


def train_mlp(X, y, P, restarts):
    t = (y == 1).astype(float)
    best_w, best_loss = None, np.inf
    for _ in range(restarts):
        w0 = rng.normal(0, 0.5, 4 * P + 1)
        res = minimize(loss_grad, w0, args=(X, t, P), jac=True, method="L-BFGS-B",
                       options={"maxiter": 1000})
        if res.fun < best_loss:
            best_loss, best_w = res.fun, res.x
    return best_w, best_loss


def mlp_predict(w, X, P):
    return np.where(forward(w, X, P)[2] > 0, 1, -1)


t_chk = (ytr[:200] == 1).astype(float)
w_chk = rng.normal(0, 0.5, 4 * 3 + 1)
print("gradient check error =", check_grad(lambda w: loss_grad(w, Xtr[:200], t_chk, 3)[0],
                                           lambda w: loss_grad(w, Xtr[:200], t_chk, 3)[1], w_chk))

P_list = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
mlp_cv = []
for P in P_list:
    errs = []
    for tr, va in folds:
        w, _ = train_mlp(Xtr[tr], ytr[tr], P, restarts=3)
        errs.append(np.mean(mlp_predict(w, Xtr[va], P) != ytr[va]))
    mlp_cv.append(np.mean(errs))
mlp_cv = np.array(mlp_cv)
best_P = P_list[int(np.argmin(mlp_cv))]
print("MLP CV P(error) per P:", np.round(mlp_cv, 4), "-> best P =", best_P)

w_mlp, loss_mlp = train_mlp(Xtr, ytr, best_P, restarts=10)
perr_mlp = np.mean(mlp_predict(w_mlp, Xte, best_P) != yte)
print("MLP final train loss =", round(loss_mlp, 4), " MLP test P(error) =", perr_mlp)

plt.figure(figsize=(7, 5.5))
plt.imshow(svm_cv, origin="lower", aspect="auto", cmap="viridis",
           extent=[np.log10(C_list[0]), np.log10(C_list[-1]), np.log10(width_list[0]), np.log10(width_list[-1])])
plt.colorbar(label="10-fold CV P(error)")
plt.plot(np.log10(best_C), np.log10(best_width), "r*", markersize=15,
         label=f"best: C = {best_C:.3g}, width = {best_width:.3g}")
plt.xlabel("log10(C)")
plt.ylabel("log10(kernel width)")
plt.title("SVM hyperparameter selection")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("q1_svm_cv.png", dpi=150)

plt.figure(figsize=(7, 4.5))
plt.plot(P_list, mlp_cv, "o-")
plt.plot(best_P, mlp_cv[P_list.index(best_P)], "r*", markersize=15, label=f"best P = {best_P}")
plt.axhline(perr_opt, color="gray", linestyle="--", label="optimal classifier (test)")
plt.xlabel("number of hidden perceptrons P")
plt.ylabel("10-fold CV P(error)")
plt.title("MLP hyperparameter selection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("q1_mlp_cv.png", dpi=150)

g = np.linspace(-8, 8, 400)
G1, G2 = np.meshgrid(g, g)
grid = np.column_stack([G1.ravel(), G2.ravel()])
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, name, pred, Z, pe in [
        (axes[0], "SVM", svm.predict(Xte), svm.decision_function(grid), perr_svm),
        (axes[1], "MLP", mlp_predict(w_mlp, Xte, best_P), forward(w_mlp, grid, best_P)[2], perr_mlp)]:
    ok = pred == yte
    ax.scatter(Xte[ok & (yte == -1), 0], Xte[ok & (yte == -1), 1], s=2, c="tab:blue", label="class -1, correct")
    ax.scatter(Xte[ok & (yte == 1), 0], Xte[ok & (yte == 1), 1], s=2, c="tab:green", label="class +1, correct")
    ax.scatter(Xte[~ok, 0], Xte[~ok, 1], s=2, c="tab:red", label="misclassified")
    ax.contour(G1, G2, Z.reshape(G1.shape), levels=[0], colors="k", linewidths=2)
    circ = np.linspace(0, 2 * np.pi, 300)
    ax.plot(rho_star * np.cos(circ), rho_star * np.sin(circ), "m--", linewidth=2)
    ax.plot([], [], "k-", label=f"{name} boundary")
    ax.plot([], [], "m--", label="optimal boundary")
    ax.set_title(f"{name} on test data, P(error) = {pe:.4f}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.legend(loc="upper right", fontsize=8, markerscale=4)
plt.tight_layout()
plt.savefig("q1_test.png", dpi=150)
plt.show()
