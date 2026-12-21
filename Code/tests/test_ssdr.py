"""Unit tests proving SSDR mathematical identifiability, numerical stability, and invariance."""

import warnings
import numpy as np
import pytest
import torch
import torch.nn as nn

from ssdr import (
    BSplineBasis,
    BetaBinomialHead,
    CumulativeLinkHead,
    CyclicBSplineBasis,
    MultimodalSSDR,
    OnlineOrthogonalizationCell,
    PostHocOrthogonalizer,
    SSDRDeepEnsemble,
    TensorProductBasis,
    ThinPlateSplineBasis,
    ZOIBHead,
    build_tabular_mlp,
    compute_brier,
    compute_crps_beta_binomial,
    compute_crps_empirical,
    compute_crps_zoib,
    compute_ece,
    compute_interval_coverage,
    compute_nll_ordinal,
    compute_qwk,
    compute_rps,
    solve_dro_lambda,
)


def test_ono_orthogonality_and_rank_deficiency_gradients():
    torch.manual_seed(42)
    cell = OnlineOrthogonalizationCell(include_intercept=True)
    cell.train()

    X = torch.randn(32, 6)
    X[:, 4] = X[:, 0] * 2.0  # exact linear dependence
    X[:, 5] = 0.0  # zero column
    U_hat = torch.randn(32, 12, requires_grad=True)

    U_tilde = cell(X, U_hat)
    ortho_err = (X.T @ U_tilde).abs().max().item()
    intercept_err = U_tilde.mean(dim=0).abs().max().item()
    assert ortho_err < 1e-5, f"Orthogonality violated: {ortho_err}"
    assert intercept_err < 1e-5, f"Intercept orthogonality violated: {intercept_err}"

    loss = U_tilde.pow(2).mean()
    loss.backward()
    assert U_hat.grad is not None and torch.isfinite(U_hat.grad).all()


def test_ono_small_batch_collapse_warning():
    torch.manual_seed(3)
    cell = OnlineOrthogonalizationCell(warn_on_collapse=True)
    cell.train()
    X = torch.randn(4, 6)
    U_hat = torch.randn(4, 8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        U_tilde = cell(X, U_hat)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert torch.isfinite(U_tilde).all()


def test_ono_test_time_batch_invariance():
    torch.manual_seed(7)
    img_enc = nn.Linear(10, 8)
    model = MultimodalSSDR(
        n_struct_features=4,
        unstruct_latent_dim=8,
        dist_family="cumulative_link",
        ortho_mode="ono_svd_float32",
        image_encoder=img_enc,
    )
    model.eval()

    X = torch.randn(32, 4)
    img = torch.randn(32, 10)
    eta_batch = model(X, image=img)["eta"]
    eta_single = model(X[:1], image=img[:1])["eta"]
    assert torch.allclose(eta_batch[:1], eta_single, atol=1e-6)


def test_ono_and_heads_under_cpu_bfloat16_autocast():
    torch.manual_seed(9)
    cell = OnlineOrthogonalizationCell(include_intercept=True)
    cell.train()
    X = torch.randn(32, 5)
    U = torch.randn(32, 8, requires_grad=True)

    zoib = ZOIBHead()
    etas_z = torch.randn(8, 4, requires_grad=True)
    y_z = torch.tensor([0.0, 1.0, 0.2, 0.5, 0.8, 0.0, 0.99, 0.01])

    bb = BetaBinomialHead()
    etas_b = torch.randn(8, 2, requires_grad=True)
    m = torch.tensor([10, 10, 20, 20, 15, 15, 30, 30])
    y_b = torch.tensor([0, 10, 5, 19, 0, 7, 30, 12])

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        U_tilde = cell(X, U)
        assert U_tilde.dtype == torch.float32
        loss_z = zoib.nll(etas_z, y_z)
        loss_b = bb.nll(etas_b, y_b, m)
        assert loss_z.dtype == torch.float32 and torch.isfinite(loss_z)
        assert loss_b.dtype == torch.float32 and torch.isfinite(loss_b)
    (U_tilde.pow(2).mean() + loss_z + loss_b).backward()
    assert torch.isfinite(U.grad).all()
    assert torch.isfinite(etas_z.grad).all()
    assert torch.isfinite(etas_b.grad).all()


def test_pho_exact_decomposition_k1_and_k4_and_model_fit_pho():
    torch.manual_seed(11)
    N, P = 128, 5
    X_train = torch.randn(N, P)
    beta_hat = torch.randn(P)
    true_leak = torch.tensor([1.5, -0.8, 0.4, 0.0, 2.0])
    zeta_train = X_train @ true_leak + torch.randn(N) * 0.2

    # K = 1
    pho = PostHocOrthogonalizer(n_struct=P, n_params=1)
    for start in range(0, N, 32):
        pho.update(X_train[start : start + 32], zeta_train[start : start + 32])
    pho.solve()

    eta_total, eta_str, eta_unstr = pho.decompose(X_train, beta_hat, zeta_train)
    assert torch.allclose(eta_total, X_train @ beta_hat + zeta_train, atol=1e-5)
    assert (X_train.T @ eta_unstr).abs().max().item() < 1e-4

    # Out-of-sample single-item invariance (b=1 vs b=32)
    X_test = torch.randn(32, P)
    zeta_test = torch.randn(32)
    t_all, s_all, u_all = pho.decompose(X_test, beta_hat, zeta_test)
    t_one, s_one, u_one = pho.decompose(X_test[:1], beta_hat, zeta_test[:1])
    assert torch.allclose(t_all[:1], t_one, atol=1e-6)
    assert torch.allclose(s_all[:1], s_one, atol=1e-6)
    assert torch.allclose(u_all[:1], u_one, atol=1e-6)

    # K = 4 (ZOIB) with per-parameter 3D penalty matrix
    zeta_k4 = X_train @ torch.randn(P, 4) + torch.randn(N, 4) * 0.1
    beta_k4 = torch.randn(P, 4)
    pho4 = PostHocOrthogonalizer(n_struct=P, n_params=4)
    for start in range(0, N, 32):
        pho4.update(X_train[start : start + 32], zeta_k4[start : start + 32])
    pho4.solve()
    tot4, str4, unstr4 = pho4.decompose(X_train, beta_k4, zeta_k4)
    assert tot4.shape == (N, 4)
    assert torch.allclose(tot4, X_train @ beta_k4 + zeta_k4, atol=1e-5)
    assert (X_train.T @ unstr4).abs().max().item() < 1e-4

    # PHOGAM 3D penalty shape check
    pen3d = torch.eye(P).unsqueeze(0).repeat(4, 1, 1) * torch.tensor([0.0, 1.0, 5.0, 10.0]).view(4, 1, 1)
    alpha3d = pho4.solve(penalty_matrix=pen3d)
    assert alpha3d.shape == (P, 4) and torch.isfinite(alpha3d).all()

    # End-to-end MultimodalSSDR.fit_pho idempotence & exact total prediction preservation
    model = MultimodalSSDR(
        n_struct_features=P,
        unstruct_latent_dim=8,
        dist_family="zoib",
        ortho_mode="pho_phogam",
        tabular_mlp=build_tabular_mlp(P, hidden_dims=(16,), latent_dim=8, dropout=0.0),
    )
    model.eval()
    raw_eta = model(X_train, x_tab_dnn=X_train)["eta"].detach()
    batches = [
        {"x_struct": X_train[s : s + 32], "x_tab_dnn": X_train[s : s + 32]}
        for s in range(0, N, 32)
    ]
    model.fit_pho(batches)
    out_pho1 = model(X_train, x_tab_dnn=X_train)
    assert torch.allclose(out_pho1["eta"], raw_eta, atol=1e-5)
    assert (X_train.T @ out_pho1["eta_unstr"]).abs().max().item() < 1e-4
    assert out_pho1["eta_unstr"].mean(dim=0).abs().max().item() < 1e-4

    # Calling fit_pho again is idempotent (no double shifting)
    model.fit_pho(batches)
    out_pho2 = model(X_train, x_tab_dnn=X_train)
    assert torch.allclose(out_pho2["eta_str"], out_pho1["eta_str"], atol=1e-5)
    assert torch.allclose(out_pho2["eta_unstr"], out_pho1["eta_unstr"], atol=1e-5)

    # Test-batch invariance b=1 vs b=32
    out_single = model(X_train[:1], x_tab_dnn=X_train[:1])
    assert torch.allclose(out_pho1["eta"][:1], out_single["eta"], atol=1e-6)
    assert torch.allclose(out_pho1["eta_str"][:1], out_single["eta_str"], atol=1e-6)


def test_bspline_cyclic_tps_tensor_and_dro():
    rng = np.random.default_rng(42)

    # Large-magnitude covariate tests standardization conditioning inside linear nullspace
    z = rng.uniform(2000.0, 2030.0, size=200)
    basis = BSplineBasis(n_basis=10, degree=3, orthogonalize_against_linear=True)
    B, S = basis.fit_transform(z)
    assert B.shape == (200, 8)
    assert np.abs(B.mean(axis=0)).max() < 1e-5
    z_centered = z - z.mean()
    assert np.abs((z_centered[:, None] * B).mean(axis=0)).max() < 1e-4

    lam, eff_df = solve_dro_lambda(B, S, target_df=4.0)
    assert lam > 0.0
    assert abs(eff_df - 4.0) < 1e-3

    # Cyclic spline exact periodicity: f(0) == f(365)
    doy = rng.uniform(0.0, 365.0, size=180)
    cb = CyclicBSplineBasis(n_basis=8, degree=3, period=365.0)
    Bc, Sc = cb.fit_transform(doy)
    assert Bc.shape == (180, 7)
    assert np.abs(Bc.mean(axis=0)).max() < 1e-5
    b_start = cb.transform(np.array([0.0, 12.5]))
    b_wrap = cb.transform(np.array([365.0, 377.5]))
    assert np.allclose(b_start, b_wrap, atol=1e-5)
    assert np.all(np.linalg.eigvalsh(Sc) >= -1e-6)

    # 2D Thin-Plate Spline (e.g., Perambalur lat/lon)
    coords = rng.uniform([10.90, 78.67], [11.50, 79.50], size=(120, 2))
    tps = ThinPlateSplineBasis(n_basis=10, orthogonalize_against_linear=True)
    Bt, St = tps.fit_transform(coords)
    assert Bt.shape[0] == 120 and Bt.shape[1] >= 7
    assert np.abs(Bt.mean(axis=0)).max() < 1e-5
    assert np.all(np.linalg.eigvalsh(St) >= -1e-5)
    lam_t, eff_df_t = solve_dro_lambda(Bt, St, target_df=4.0)
    assert lam_t > 0.0 and abs(eff_df_t - 4.0) < 1e-2
    assert tps.transform(coords[:5]).shape == (5, Bt.shape[1])

    # Tensor-product basis (lat x lon)
    tp = TensorProductBasis(
        BSplineBasis(n_basis=6, degree=3, orthogonalize_against_linear=True),
        BSplineBasis(n_basis=6, degree=3, orthogonalize_against_linear=True),
    )
    Btp, Stp = tp.fit_transform(coords[:, 0], coords[:, 1])
    assert Btp.shape == (120, 16)
    assert Stp.shape == (16, 16)
    assert np.all(np.linalg.eigvalsh(Stp) >= -1e-5)
    assert tp.transform(coords[:3, 0], coords[:3, 1]).shape == (3, 16)


def test_cumulative_link_head_monotonic_extreme_and_scoring():
    head = CumulativeLinkHead(num_classes=5)
    eta = torch.randn(16, 1, requires_grad=True)
    y = torch.randint(0, 5, (16,))
    cuts = head.cutpoints()
    assert torch.all(cuts[1:] > cuts[:-1])

    probs = head.predict_probs(eta)
    assert torch.all(probs > 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(16), atol=1e-5)

    loss = head.nll(eta, y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(eta.grad).all()

    # Extreme logits stay finite
    ext_eta = torch.tensor([[-50.0], [0.0], [50.0]])
    ext_probs = head.predict_probs(ext_eta)
    assert torch.isfinite(ext_probs).all()
    assert torch.allclose(ext_probs.sum(dim=1), torch.ones(3), atol=1e-5)
    assert head.sample(ext_eta, n_samples=4).shape == (3, 4)

    # Proper scoring rules sanity
    p_np = probs.detach().numpy()
    y_np = y.numpy()
    assert compute_nll_ordinal(p_np, y_np) == pytest.approx(loss.item(), rel=1e-4)
    perfect = np.eye(5)[[0, 1, 2, 3, 4]]
    assert compute_rps(perfect, np.array([0, 1, 2, 3, 4])) == pytest.approx(0.0)
    assert compute_brier(perfect, np.array([0, 1, 2, 3, 4])) == pytest.approx(0.0)
    assert compute_qwk(np.array([0, 1, 2, 3, 4]), np.array([0, 1, 2, 3, 4]), 5) == pytest.approx(1.0)
    ece, bins = compute_ece(perfect, np.array([0, 1, 2, 3, 4]), n_bins=5)
    assert ece == pytest.approx(0.0) and len(bins) >= 1
    assert compute_rps(p_np, y_np) >= 0.0
    assert compute_brier(p_np, y_np) >= 0.0


def test_zoib_head_boundaries_sharp_phi_and_crps():
    head = ZOIBHead()
    etas = torch.randn(12, 4, requires_grad=True)
    y = torch.tensor([0.0, 0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0, 1.0, 0.1, 0.4, 0.8])
    loss = head.nll(etas, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(etas.grad).all()
    stats = head.summary_stats(etas)
    assert torch.all((stats["mean"] >= 0.0) & (stats["mean"] <= 1.0))
    assert torch.all(stats["variance"] >= 0.0)
    assert head.sample(etas, n_samples=5).shape == (12, 5)

    # Sharp precision phi > 100 must remain stable (not capped at phi=6)
    sharp_etas = torch.tensor([[0.0, 200.0, -5.0, 0.0], [0.5, 450.0, -5.0, 0.0]], requires_grad=True)
    sharp_p = head.params(sharp_etas)
    assert torch.all(sharp_p["phi"] > 100.0)
    sharp_loss = head.nll(sharp_etas, torch.tensor([0.5, 0.62]))
    sharp_loss.backward()
    assert torch.isfinite(sharp_loss) and torch.isfinite(sharp_etas.grad).all()

    # CRPS sanity: sharp centered prediction beats flat prediction
    y_eval = np.array([0.0, 0.5, 1.0])
    crps_sharp = compute_crps_zoib(
        mu=np.array([0.5, 0.5, 0.5]),
        phi=np.array([100.0, 100.0, 100.0]),
        alpha=np.array([0.99, 0.01, 0.99]),
        gamma=np.array([0.01, 0.5, 0.99]),
        y_true=y_eval,
    )
    crps_flat = compute_crps_zoib(
        mu=np.array([0.5, 0.5, 0.5]),
        phi=np.array([2.0, 2.0, 2.0]),
        alpha=np.array([0.1, 0.1, 0.1]),
        gamma=np.array([0.5, 0.5, 0.5]),
        y_true=y_eval,
    )
    assert 0.0 <= crps_sharp < crps_flat

    # Empirical CRPS & interval coverage checks
    torch.manual_seed(0)
    samples = head.sample(etas, n_samples=200).numpy()
    assert compute_crps_empirical(samples, y.numpy()) >= 0.0
    cov = compute_interval_coverage(np.array([0.1, 0.4]), np.array([0.3, 0.6]), np.array([0.2, 0.9]))
    assert cov["coverage"] == pytest.approx(0.5)
    assert cov["mean_width"] == pytest.approx(0.2)


def test_beta_binomial_head_stability_stats_and_crps():
    head = BetaBinomialHead()
    etas = torch.randn(8, 2, requires_grad=True)
    m = torch.tensor([10, 10, 20, 20, 15, 15, 30, 0])
    y = torch.tensor([0, 10, 5, 19, 0, 7, 30, 0])
    loss = head.nll(etas, y, m)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(etas.grad).all()

    stats = head.summary_stats(etas, total_trials=m)
    assert torch.all((stats["mean"] >= 0.0) & (stats["mean"] <= m.float()))
    assert torch.all(stats["variance"] >= 0.0)
    assert head.sample(etas, m, n_samples=4).shape == (8, 4)

    crps_bb = compute_crps_beta_binomial(
        mu=np.array([0.5, 0.2]),
        phi=np.array([10.0, 5.0]),
        total_trials=np.array([10, 20]),
        y_true=np.array([5, 4]),
    )
    assert crps_bb >= 0.0


def test_end_to_end_multimodal_ssdr_and_ensemble_all_heads():
    X = torch.randn(10, 6)
    img = torch.randn(10, 16)
    txt = torch.randn(10, 8)
    m_trials = torch.full((10,), 20)

    # 1. ZOIB ensemble
    zoib_members = []
    for seed in [42, 101, 202]:
        torch.manual_seed(seed)
        zoib_members.append(
            MultimodalSSDR(
                n_struct_features=6,
                unstruct_latent_dim=12,
                dist_family="zoib",
                ortho_mode="pho",
                image_encoder=nn.Linear(16, 8),
                text_encoder=nn.Linear(8, 4),
            )
        )
    uq_z = SSDRDeepEnsemble(zoib_members).predict_uncertainty(x_struct=X, image=img, text_emb=txt)
    assert torch.allclose(uq_z["total_var"], uq_z["aleatoric_var"] + uq_z["epistemic_var"], atol=1e-6)
    assert torch.all(uq_z["epistemic_var"] >= 0.0)

    # 2. Cumulative Link ensemble (includes mutual information entropy decomposition)
    ord_members = []
    for seed in [42, 101, 202]:
        torch.manual_seed(seed)
        ord_members.append(
            MultimodalSSDR(
                n_struct_features=6,
                unstruct_latent_dim=12,
                dist_family="cumulative_link",
                ortho_mode="ono",
                image_encoder=nn.Linear(16, 8),
                text_encoder=nn.Linear(8, 4),
            )
        )
    uq_o = SSDRDeepEnsemble(ord_members).predict_uncertainty(x_struct=X, image=img, text_emb=txt)
    assert torch.allclose(uq_o["total_var"], uq_o["aleatoric_var"] + uq_o["epistemic_var"], atol=1e-6)
    assert torch.all(uq_o["epistemic_mi"] >= 0.0)
    assert torch.allclose(
        uq_o["predictive_entropy"],
        uq_o["aleatoric_entropy"] + uq_o["epistemic_mi"],
        atol=1e-5,
    )

    # 3. Beta-Binomial ensemble (passes total_trials)
    bb_members = []
    for seed in [42, 101]:
        torch.manual_seed(seed)
        bb_members.append(
            MultimodalSSDR(
                n_struct_features=6,
                unstruct_latent_dim=8,
                dist_family="beta_binomial",
                ortho_mode="none",
                image_encoder=nn.Linear(16, 8),
            )
        )
    uq_b = SSDRDeepEnsemble(bb_members).predict_uncertainty(
        x_struct=X, image=img, total_trials=m_trials
    )
    assert torch.allclose(uq_b["total_var"], uq_b["aleatoric_var"] + uq_b["epistemic_var"], atol=1e-6)
    assert torch.all((uq_b["mean"] >= 0.0) & (uq_b["mean"] <= 20.0))


def test_3d_penalty_matrix_in_structured_predictor():
    pen3d = torch.eye(4).unsqueeze(0).repeat(4, 1, 1) * torch.tensor([0.0, 1.0, 2.0, 3.0]).view(4, 1, 1)
    model = MultimodalSSDR(
        n_struct_features=4,
        unstruct_latent_dim=6,
        dist_family="zoib",
        ortho_mode="pho",
        penalty_matrix=pen3d,
        image_encoder=nn.Linear(8, 6),
    )
    X = torch.randn(16, 4)
    img = torch.randn(16, 8)
    y = torch.linspace(0.0, 1.0, 16)
    out = model(X, image=img)
    loss = model.compute_loss(out, y, n_train=16)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.structured.linear.weight.grad).all()


def test_frozen_backbone_preserves_batchnorm_eval_stats():
    from ssdr.model import _FrozenBackbone

    bn = nn.BatchNorm1d(4)
    orig_mean = bn.running_mean.clone()
    orig_var = bn.running_var.clone()
    wrapper = _FrozenBackbone(nn.Sequential(bn, nn.ReLU()))
    model = MultimodalSSDR(
        n_struct_features=3,
        unstruct_latent_dim=4,
        dist_family="cumulative_link",
        ortho_mode="pho_phogam",
        image_encoder=wrapper,
    )
    model.train()
    assert not wrapper.training
    assert not bn.training
    _ = model(torch.randn(16, 3), image=torch.randn(16, 4) * 5.0 + 10.0)
    assert torch.allclose(bn.running_mean, orig_mean)
    assert torch.allclose(bn.running_var, orig_var)
    assert all(not p.requires_grad for p in wrapper.parameters())


def test_multimodality_pho_parallel_and_hierarchical():
    from ssdr import MultiModalityPHO

    torch.manual_seed(123)
    N, P = 160, 6
    X = torch.randn(N, P)
    eta_str_raw = X @ torch.randn(P, 1)
    z_img = X @ torch.randn(P, 1) + torch.randn(N, 1) * 0.5
    z_txt = X @ torch.randn(P, 1) + 0.7 * z_img + torch.randn(N, 1) * 0.3

    for mode in ("parallel", "hierarchical"):
        mm = MultiModalityPHO(n_struct=P, modality_names=("image", "text"), n_params=1, mode=mode)
        for s in range(0, N, 32):
            mm.update(X[s : s + 32], {"image": z_img[s : s + 32], "text": z_txt[s : s + 32]})
        mm.solve()
        dec = mm.decompose(X, eta_str_raw, {"image": z_img, "text": z_txt})
        # Exact total prediction preserved
        assert torch.allclose(dec["eta"], eta_str_raw + z_img + z_txt, atol=1e-5)
        # Both modalities orthogonal to X_struct
        assert (X.T @ dec["eta_image"]).abs().max().item() < 1e-4
        assert (X.T @ dec["eta_text"]).abs().max().item() < 1e-4
        # Batch-size invariance b=1 vs b=160
        dec_one = mm.decompose(X[:1], eta_str_raw[:1], {"image": z_img[:1], "text": z_txt[:1]})
        assert torch.allclose(dec["eta"][:1], dec_one["eta"], atol=1e-6)
        assert torch.allclose(dec["eta_image"][:1], dec_one["eta_image"], atol=1e-6)
        assert torch.allclose(dec["eta_text"][:1], dec_one["eta_text"], atol=1e-6)


def test_multimodal_ssdr_fit_multimodal_pho_and_attribution():
    torch.manual_seed(55)
    N, P = 128, 5
    X = torch.randn(N, P)
    img = torch.randn(N, 16)
    txt = torch.randn(N, 10)
    model = MultimodalSSDR(
        n_struct_features=P,
        unstruct_latent_dim=14,
        dist_family="cumulative_link",
        ortho_mode="pho",
        image_encoder=nn.Linear(16, 8),
        text_encoder=nn.Linear(10, 6),
    )
    model.eval()
    raw_eta = model(X, image=img, text_emb=txt)["eta"].detach()
    batches = [
        {"x_struct": X[s : s + 32], "image": img[s : s + 32], "text_emb": txt[s : s + 32]}
        for s in range(0, N, 32)
    ]
    model.fit_multimodal_pho(batches, mode="hierarchical")
    dec = model.decompose_modalities(X, image=img, text_emb=txt)
    assert torch.allclose(dec["eta"], raw_eta, atol=1e-5)
    assert (X.T @ dec["eta_image"]).abs().max().item() < 1e-4
    assert (X.T @ dec["eta_text"]).abs().max().item() < 1e-4
    assert torch.allclose(
        dec["eta_str"] + dec["eta_image"] + dec["eta_text"],
        dec["eta"],
        atol=1e-5,
    )


def test_temperature_scaler_improves_overconfident_nll_and_preserves_order():
    from ssdr import TemperatureScaler

    torch.manual_seed(77)
    head = CumulativeLinkHead(num_classes=5)
    y = torch.randint(0, 5, (200,))
    # Overconfident logits (scaled up by 4x)
    eta = ((y.float() - 2.0) * 3.0 + torch.randn(200) * 1.8).unsqueeze(1)
    nll_before = head.nll(eta, y).item()
    probs_before = head.predict_probs(eta).detach()
    pred_before = probs_before.argmax(dim=1)

    scaler = TemperatureScaler(init_temp=1.0)
    t_opt = scaler.fit(head, eta, y)
    assert t_opt > 1.0
    nll_after = head.nll(scaler(eta), y).item()
    assert nll_after < nll_before
    # Expected value ordering is strictly monotonic in eta
    assert torch.allclose(
        torch.argsort(eta.squeeze(1)),
        torch.argsort(scaler(eta).squeeze(1)),
    )

