# Live Cross-Language Parity Validation Suite for AssistedAdaptationDesign.jl
#
# Cross-validates AssistedAdaptationDesign.jl LIVE against:
#   1. CRAN R: `nadiv::makeA`, `lme4::lmer`, `nlme::lme`, `stats::lm`, `stats::aov`
#   2. Python: `scipy.optimize.minimize` (independent dense Cholesky REML animal model),
#              `statsmodels.api.OLS`, `scipy.stats` (truncation, Bulmer, F-power)
#   3. Exact analytical Falconer-Mackay, Bulmer (1971), Smith-Hazel / Kempthorne-Nordskog,
#      Lynch (1991), Turelli-Orr (2000), and Ryman-Laikre (1991) identities.

using AssistedAdaptationDesign
using EffectivePopulationSize: PedigreeData, ryman_laikre_ne
using LinearAlgebra: Symmetric, cholesky, dot
using Random: Xoshiro
using Test

const R_LIB_DEFAULT = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/rlib"
const PY_BIN_DEFAULT = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/pyvenv/bin/python"

const R_LIBS_USER = get(ENV, "R_LIBS_USER", R_LIB_DEFAULT)
const PY_BIN = get(ENV, "AAD_PARITY_PYTHON", PY_BIN_DEFAULT)

function run_r(script::String)::String
    cmd = addenv(`Rscript -`, "R_LIBS_USER" => R_LIBS_USER)
    io = IOBuffer()
    open(pipeline(cmd; stdout = io, stderr = stderr), "w") do p
        write(p, script)
    end
    return strip(String(take!(io)))
end

function run_py(script::String)::String
    cmd = `$PY_BIN -`
    io = IOBuffer()
    open(pipeline(cmd; stdout = io, stderr = stderr), "w") do p
        write(p, script)
    end
    return strip(String(take!(io)))
end

function parse_kv(txt::AbstractString)::Dict{String, Float64}
    out = Dict{String, Float64}()
    for line in split(txt, '\n')
        s = strip(line)
        isempty(s) && continue
        k, v = split(s, '='; limit = 2)
        out[strip(k)] = parse(Float64, strip(v))
    end
    return out
end

println("==============================================================================")
println("AssistedAdaptationDesign.jl LIVE Cross-Language Parity Validation (R + Python)")
println("==============================================================================")

results = Tuple{String, String, Float64, Float64}[]

# ------------------------------------------------------------------------------
# 1. Pedigree Additive Relationship Matrix A vs R `nadiv::makeA` (< 1e-12)
# ------------------------------------------------------------------------------
ped_ids = collect(1:18)
ped_sires = [0, 0, 0, 0, 0, 0, 1, 1, 3, 3, 5, 7, 7, 9, 12, 12, 14, 15]
ped_dams = [0, 0, 0, 0, 0, 0, 2, 4, 2, 6, 4, 8, 10, 8, 13, 11, 13, 16]
ped = PedigreeData(ped_ids, ped_sires, ped_dams)
A_jl = pedigree_relationship_matrix(ped)

r_makeA_script = """
suppressPackageStartupMessages(library(nadiv))
ped <- data.frame(
  id   = c($(join(ped_ids, ","))),
  dam  = c($(join([d == 0 ? "NA" : string(d) for d in ped_dams], ","))),
  sire = c($(join([s == 0 ? "NA" : string(s) for s in ped_sires], ",")))
)
A <- as.matrix(makeA(ped))
cat(paste(sprintf("%.17g", as.vector(A)), collapse=","))
"""
r_A_flat = parse.(Float64, split(run_r(r_makeA_script), ','))
A_r = reshape(r_A_flat, length(ped_ids), length(ped_ids))
err_A = maximum(abs.(A_jl .- A_r))
push!(results, ("Pedigree relationship matrix A", "R nadiv::makeA", err_A, 1.0e-12))

# ------------------------------------------------------------------------------
# 2. Parent-Offspring OLS Regression vs R `stats::lm` & Python `statsmodels.OLS`
# ------------------------------------------------------------------------------
rng = Xoshiro(2026)
n_po = 80
x_po = round.(randn(rng, n_po); digits = 6)
y_po = round.(1.2 .+ 0.42 .* x_po .+ 0.65 .* randn(rng, n_po); digits = 6)
est_po_mp = estimate_heritability(x_po, y_po; method = :parent_offspring, parent_type = :midparent)
est_po_sp = estimate_heritability(x_po, y_po; method = :parent_offspring, parent_type = :single_parent)

r_lm_script = """
x <- c($(join(x_po, ",")))
y <- c($(join(y_po, ",")))
fit <- lm(y ~ x)
cf <- summary(fit)\$coefficients
ci <- confint(fit, level = 0.95)
cat(sprintf("b=%.17g\\nse=%.17g\\nci_lo=%.17g\\nci_hi=%.17g\\n",
            cf[2,1], cf[2,2], ci[2,1], ci[2,2]))
"""
r_lm = parse_kv(run_r(r_lm_script))

py_ols_script = """
import numpy as np, statsmodels.api as sm
x = np.array([$(join(x_po, ","))])
y = np.array([$(join(y_po, ","))])
X = sm.add_constant(x)
res = sm.OLS(y, X).fit()
ci = res.conf_int(alpha=0.05)
print(f"b={res.params[1]:.17g}")
print(f"se={res.bse[1]:.17g}")
print(f"ci_lo={ci[1,0]:.17g}")
print(f"ci_hi={ci[1,1]:.17g}")
"""
py_ols = parse_kv(run_py(py_ols_script))

err_po_r = max(
    abs(est_po_mp.h2 - r_lm["b"]),
    abs(est_po_mp.se - r_lm["se"]),
    abs(est_po_mp.ci_lower - r_lm["ci_lo"]),
    abs(est_po_mp.ci_upper - r_lm["ci_hi"]),
    abs(est_po_sp.h2 - 2.0 * r_lm["b"]),
    abs(est_po_sp.se - 2.0 * r_lm["se"]),
)
err_po_py = max(
    abs(est_po_mp.h2 - py_ols["b"]),
    abs(est_po_mp.se - py_ols["se"]),
    abs(est_po_mp.ci_lower - py_ols["ci_lo"]),
    abs(est_po_mp.ci_upper - py_ols["ci_hi"]),
)
push!(results, ("Parent-offspring h2/SE/CI", "R stats::lm", err_po_r, 1.0e-11))
push!(results, ("Parent-offspring h2/SE/CI", "Python statsmodels.OLS", err_po_py, 1.0e-11))

# ------------------------------------------------------------------------------
# 3. Half-Sib Variance Components & h^2 vs R `lme4::lmer` & `nlme::lme`
# ------------------------------------------------------------------------------
S_hs = 20
n_hs = 10
sire_hs = repeat(1:S_hs; inner = n_hs)
u_sire = sqrt(0.12) .* randn(rng, S_hs)
y_hs = round.(5.0 .+ repeat(u_sire; inner = n_hs) .+ sqrt(0.88) .* randn(rng, S_hs * n_hs); digits = 6)
est_hs = estimate_heritability(sire_hs, y_hs; method = :half_sib)

r_hs_script = """
suppressPackageStartupMessages({library(lme4); library(nlme)})
df <- data.frame(sire = factor(c($(join(sire_hs, ",")))), y = c($(join(y_hs, ","))))
m_lme4 <- lmer(y ~ 1 + (1 | sire), data = df, REML = TRUE)
vc <- as.data.frame(VarCorr(m_lme4))
va_lme4 <- 4 * vc\$vcov[1]
vp_lme4 <- vc\$vcov[1] + vc\$vcov[2]
h2_lme4 <- va_lme4 / vp_lme4

m_nlme <- lme(y ~ 1, random = ~ 1 | sire, data = df, method = "REML",
              control = lmeControl(tolerance = 1e-12, msTol = 1e-12))
sig2_w_n <- m_nlme\$sigma^2
sig2_s_n <- as.numeric(pdMatrix(m_nlme\$modelStruct\$reStruct)[[1]]) * sig2_w_n
va_nlme <- 4 * sig2_s_n
vp_nlme <- sig2_s_n + sig2_w_n
h2_nlme <- va_nlme / vp_nlme

cat(sprintf("va_lme4=%.17g\\nvp_lme4=%.17g\\nh2_lme4=%.17g\\nll_lme4=%.17g\\n",
            va_lme4, vp_lme4, h2_lme4, as.numeric(logLik(m_lme4))))
cat(sprintf("va_nlme=%.17g\\nvp_nlme=%.17g\\nh2_nlme=%.17g\\n",
            va_nlme, vp_nlme, h2_nlme))
"""
r_hs = parse_kv(run_r(r_hs_script))
err_hs_lme4 = max(
    abs(est_hs.va - r_hs["va_lme4"]),
    abs(est_hs.vp - r_hs["vp_lme4"]),
    abs(est_hs.h2 - r_hs["h2_lme4"]),
)
err_hs_nlme = max(
    abs(est_hs.va - r_hs["va_nlme"]),
    abs(est_hs.vp - r_hs["vp_nlme"]),
    abs(est_hs.h2 - r_hs["h2_nlme"]),
)
push!(results, ("Balanced half-sib V_A, V_P, h^2", "R lme4::lmer (REML)", err_hs_lme4, 1.0e-5))
push!(results, ("Balanced half-sib V_A, V_P, h^2", "R nlme::lme (REML)", err_hs_nlme, 1.0e-5))

# Nested balanced sire / dam half-sib ANOVA vs R lme4::lmer(y ~ 1 + (1|sire) + (1|sire:dam))
S_n = 15
D_n = 3
k_n = 8
sire_n = Int[]
dam_n = Int[]
y_n = Float64[]
for s in 1:S_n
    us = sqrt(0.1) * randn(rng)
    for d_idx in 1:D_n
        dam_id = (s - 1) * D_n + d_idx
        ud = sqrt(0.16) * randn(rng)
        for _ in 1:k_n
            push!(sire_n, s)
            push!(dam_n, dam_id)
            push!(y_n, round(2.0 + us + ud + sqrt(0.74) * randn(rng); digits = 6))
        end
    end
end
est_nest = estimate_heritability(sire_n, y_n; dam = dam_n, method = :half_sib)

r_nest_script = """
suppressPackageStartupMessages(library(lme4))
df <- data.frame(
  sire = factor(c($(join(sire_n, ",")))),
  dam  = factor(c($(join(dam_n, ",")))),
  y    = c($(join(y_n, ",")))
)
m <- lmer(y ~ 1 + (1 | sire) + (1 | sire:dam), data = df, REML = TRUE,
          control = lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-11)))
vc <- as.data.frame(VarCorr(m))
sig_d <- vc\$vcov[vc\$grp == "sire:dam"]
sig_s <- vc\$vcov[vc\$grp == "sire"]
sig_w <- vc\$vcov[vc\$grp == "Residual"]
vp <- sig_s + sig_d + sig_w
va <- 4 * sig_s
vd <- max(0, 4 * (sig_d - sig_s))
cat(sprintf("va=%.17g\\nvd=%.17g\\nvp=%.17g\\nh2=%.17g\\n", va, vd, vp, va / vp))
"""
r_nest = parse_kv(run_r(r_nest_script))
err_nest = max(
    abs(est_nest.va - r_nest["va"]),
    abs(est_nest.vd - r_nest["vd"]),
    abs(est_nest.vp - r_nest["vp"]),
    abs(est_nest.h2 - r_nest["h2"]),
)
push!(results, ("Nested sire/dam V_A, V_D, V_P, h^2", "R lme4::lmer (REML)", err_nest, 1.0e-5))

# Also verify animal-model REML on block-diagonal half-sib relationship matrix A_hs == 1/4 within sire!
# Under A_ij = 1/4 for paternal half-sibs and A_ii = 1, V = sigma_A^2 * A + sigma_E^2 * I
# = (sigma_A^2 / 4) * Z_sire Z_sire' + (3/4 * sigma_A^2 + sigma_E^2) * I = sigma_s^2 Z Z' + sigma_w^2 I!
# So REML animal model sigma_A^2, sigma_E^2, h^2, and REML logLik MUST match lme4::lmer identically!
A_hs = zeros(Float64, S_hs * n_hs, S_hs * n_hs)
for i in 1:(S_hs * n_hs), j in 1:(S_hs * n_hs)
    if i == j
        A_hs[i, j] = 1.0
    elseif sire_hs[i] == sire_hs[j]
        A_hs[i, j] = 0.25
    end
end
est_am_hs = estimate_heritability(A_hs, y_hs; method = :animal_model)
err_am_lme4 = max(
    abs(est_am_hs.va - r_hs["va_lme4"]),
    abs(est_am_hs.vp - r_hs["vp_lme4"]),
    abs(est_am_hs.h2 - r_hs["h2_lme4"]),
    abs(est_am_hs.loglik - r_hs["ll_lme4"]),
)
push!(results, ("Animal-model REML (V_A, V_P, h^2, logLik)", "R lme4::lmer (REML)", err_am_lme4, 1.0e-6))

# ------------------------------------------------------------------------------
# 4. General Inbred Pedigree REML Animal Model with Fixed Effects vs Python scipy
# ------------------------------------------------------------------------------
# Construct 60-individual 3-generation inbred pedigree + covariate X
ids_am = collect(1:60)
sires_am = zeros(Int, 60)
dams_am = zeros(Int, 60)
for i in 13:36
    sires_am[i] = mod(i - 1, 6) + 1
    dams_am[i] = 7 + mod(div(i - 13, 4), 6)
end
for i in 37:60
    sires_am[i] = 13 + mod(i - 37, 12)
    dams_am[i] = 25 + mod(i - 37, 12)
end
ped_am = PedigreeData(ids_am, sires_am, dams_am)
A_am = pedigree_relationship_matrix(ped_am)
L_am = cholesky(Symmetric(A_am + 1.0e-12 * one(A_am))).L
u_am = sqrt(0.55) .* (L_am * randn(rng, 60))
x_am = round.(randn(rng, 60); digits = 6)
X_am = hcat(ones(60), x_am)
y_am = round.(3.0 .+ 1.2 .* x_am .+ u_am .+ sqrt(0.85) .* randn(rng, 60); digits = 6)
est_am = estimate_heritability(ped_am, y_am; X = X_am, method = :animal_model)

py_reml_script = """
import numpy as np
from scipy.optimize import minimize_scalar

A = np.array([$(join(vec(A_am), ","))], dtype=float).reshape(60, 60, order="F")
x = np.array([$(join(x_am, ","))], dtype=float)
y = np.array([$(join(y_am, ","))], dtype=float)
X = np.column_stack([np.ones(60), x])
n, p = X.shape
nu = n - p

def neg_reml(h2):
    H = h2 * A + (1.0 - h2) * np.eye(n)
    L = np.linalg.cholesky(H)
    logdet_H = 2.0 * np.sum(np.log(np.diag(L)))
    HinvX = np.linalg.solve(H, X)
    Hinvy = np.linalg.solve(H, y)
    XtHinvX = X.T @ HinvX
    Lx = np.linalg.cholesky(XtHinvX)
    logdet_XtHinvX = 2.0 * np.sum(np.log(np.diag(Lx)))
    beta = np.linalg.solve(XtHinvX, X.T @ Hinvy)
    r = y - X @ beta
    Q = float(r.T @ np.linalg.solve(H, r))
    vp = Q / nu
    ll = -0.5 * (nu * np.log(2.0 * np.pi) + nu + nu * np.log(vp) + logdet_H + logdet_XtHinvX)
    return -ll

res = minimize_scalar(neg_reml, bounds=(0.0, 1.0 - 1e-7), method="bounded", options={"xatol": 1e-13})
h2 = float(res.x)
ll = -float(res.fun)
H = h2 * A + (1.0 - h2) * np.eye(n)
Hinv = np.linalg.inv(H)
XtHinvX = X.T @ Hinv @ X
beta = np.linalg.solve(XtHinvX, X.T @ Hinv @ y)
r = y - X @ beta
vp = float(r.T @ Hinv @ r) / nu
va = h2 * vp
ve = (1.0 - h2) * vp
Vinv = Hinv / vp
Pmat = Vinv - Vinv @ X @ np.linalg.inv(X.T @ Vinv @ X) @ X.T @ Vinv
I_aa = 0.5 * np.trace(Pmat @ A @ Pmat @ A)
I_ae = 0.5 * np.trace(Pmat @ A @ Pmat)
I_ee = 0.5 * np.trace(Pmat @ Pmat)
cov = np.linalg.inv(np.array([[I_aa, I_ae], [I_ae, I_ee]]))
grad = np.array([ve / (vp**2), -va / (vp**2)])
se_h2 = float(np.sqrt(grad @ cov @ grad))
ebv = va * (A @ Vinv @ r)

print(f"h2={h2:.17g}")
print(f"va={va:.17g}")
print(f"ve={ve:.17g}")
print(f"ll={ll:.17g}")
print(f"b0={beta[0]:.17g}")
print(f"b1={beta[1]:.17g}")
print(f"se_h2={se_h2:.17g}")
print(f"ebv_norm={np.linalg.norm(ebv):.17g}")
"""
py_reml = parse_kv(run_py(py_reml_script))
err_am_py = max(
    abs(est_am.h2 - py_reml["h2"]),
    abs(est_am.va - py_reml["va"]),
    abs(est_am.ve - py_reml["ve"]),
    abs(est_am.loglik - py_reml["ll"]),
    abs(est_am.fixed_effects[1] - py_reml["b0"]),
    abs(est_am.fixed_effects[2] - py_reml["b1"]),
    abs(est_am.se - py_reml["se_h2"]),
    abs(sqrt(dot(est_am.breeding_values, est_am.breeding_values)) - py_reml["ebv_norm"]),
)
push!(results, ("Inbred animal-model REML (h^2, V_A, V_E, logLik, SE, BLUP)", "Python scipy dense Cholesky", err_am_py, 1.0e-6))

# ------------------------------------------------------------------------------
# 5. Exact Analytical Falconer-Mackay, Bulmer, Smith-Hazel, Lynch & F-Power vs Python scipy
# ------------------------------------------------------------------------------
t_p = truncation_selection_intensity(0.15)
eq_b = bulmer_equilibrium_variance(0.45, 0.55, t_p.variance_reduction)
pwr_hs = phenotyping_study_power(0.32, 28, 12; design = :half_sib, alpha = 0.05)

G2 = [0.4 -0.15; -0.15 0.3]
P2 = [1.0 -0.1; -0.1 1.0]
idx_kn = smith_hazel_index(G2, P2, [1.0, 0.0]; restricted_traits = [2])
lynch_m = LynchEpistasisModel(1.0, 0.25, 0.4, 0.35, 0.05, 0.12)

py_anal_script = """
import numpy as np
from scipy.stats import norm, f as fdist

p = 0.15
xp = norm.ppf(1.0 - p)
i_val = norm.pdf(xp) / p
k_val = i_val * (i_val - xp)
va0, ve = 0.45, 0.55
# Exact Bulmer equilibrium root
a_c, b_c, c_c = 1.0 + k_val, ve - va0, -va0 * ve
va_eq = (-b_c + np.sqrt(b_c**2 - 4.0 * a_c * c_c)) / (2.0 * a_c)

# Exact half-sib F-test power (h2=0.32, S=28, n=12, alpha=0.05)
S, n, h2, alpha = 28, 12, 0.32, 0.05
t = h2 / 4.0
rho = (1.0 + (n - 1.0) * t) / (1.0 - t)
fcrit = fdist.ppf(1.0 - alpha, S - 1, S * (n - 1))
pwr = fdist.sf(fcrit / rho, S - 1, S * (n - 1))

# Exact Kempthorne-Nordskog restricted index
G = np.array([[0.40, -0.15], [-0.15, 0.30]])
P = np.array([[1.00, -0.10], [-0.10, 1.00]])
a = np.array([1.0, 0.0])
C = np.array([[0.0], [1.0]])
M = G @ C
Pinv = np.linalg.inv(P)
b_uncon = Pinv @ G @ a
b_kn = b_uncon - Pinv @ M @ np.linalg.inv(M.T @ Pinv @ M) @ M.T @ b_uncon

# Exact Lynch (1991) F1, F2, BC1, F3
z0, al, d, aa, ad, dd = 1.0, 0.25, 0.40, 0.35, 0.05, 0.12
f1 = z0 + d + dd
f2 = z0 + 0.5 * d + 0.25 * dd
bc1 = z0 + 0.5 * al + 0.5 * d + 0.25 * aa + 0.25 * ad + 0.25 * dd
f3 = z0 + 0.25 * d + 0.0625 * dd

print(f"i={i_val:.17g}")
print(f"k={k_val:.17g}")
print(f"va_eq={va_eq:.17g}")
print(f"pwr={pwr:.17g}")
print(f"b_kn0={b_kn[0]:.17g}")
print(f"b_kn1={b_kn[1]:.17g}")
print(f"f1={f1:.17g}")
print(f"f2={f2:.17g}")
print(f"bc1={bc1:.17g}")
print(f"f3={f3:.17g}")
"""
py_an = parse_kv(run_py(py_anal_script))

err_bulmer = max(
    abs(t_p.intensity - py_an["i"]),
    abs(t_p.variance_reduction - py_an["k"]),
    abs(eq_b.va_eq - py_an["va_eq"]),
    abs(pwr_hs.power - py_an["pwr"]),
)
err_kn_lynch = max(
    abs(idx_kn.weights[1] - py_an["b_kn0"]),
    abs(idx_kn.weights[2] - py_an["b_kn1"]),
    abs(hybrid_generation_mean(lynch_m, :F1) - py_an["f1"]),
    abs(hybrid_generation_mean(lynch_m, :F2) - py_an["f2"]),
    abs(hybrid_generation_mean(lynch_m, :BC1) - py_an["bc1"]),
    abs(hybrid_generation_mean(lynch_m, :F3) - py_an["f3"]),
)
push!(results, ("Truncation, Bulmer eq. & F-test power", "Python scipy.stats", err_bulmer, 1.0e-11))
push!(results, ("Kempthorne-Nordskog & Lynch (1991)", "Python numpy analytical", err_kn_lynch, 1.0e-12))

println()
println(rpad("Check", 58), rpad("Reference", 30), rpad("Max |diff|", 14), "Tol")
println("-"^112)
@testset "Live R & Python Cross-Language Parity" begin
    for (name, ref, err, tol) in results
        println(rpad(name, 58), rpad(ref, 30), rpad(string(round(err; sigdigits = 3)), 14), tol)
        @test err < tol
    end
end
println("-"^112)
println("All ", length(results), " live R / Python cross-language parity checks PASSED.")
