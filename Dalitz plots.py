import numpy as np
import matplotlib.pyplot as plt

# Resonance masses, width, and particle masses in GeV/c^2
m1_res = 1.3
m2_res = 1.05
wid = 0.015
m_dmeson=1.97
m_kaon=0.498
m_pion=0.135

#Please refer to Readme.md with physics and parameters explained in detail. 

### 1. Uniform Phase-Space Monte Carlo Generator


def kallen(x,y,z):
   
    return x**2 + y**2 + z**2 - 2*x*y - 2*x*z - 2*z*y

# Kinematically allowed min and max of m2bc for a given m2ab (PDG 3-body kinematics)
def m2bc_limit(m2ab, md, ma, mb, mc):

    s12 = m2ab
    M2 = md**2

    m1_2, m2_2, m3_2 = ma**2, mb**2, mc**2

    roots12 = np.sqrt(s12)

    # Energies and momentum magnitudes of particles b and c in the (a, b) rest frame
    Eb = (s12 + m2_2 - m1_2) / (2.0 * roots12)
    Ec = (M2 - s12 - m3_2) / (2 * roots12)

    pb2 = kallen(s12, m1_2, m2_2) / (4.0 * s12)
    pc2 = kallen(M2, s12, m3_2) / (4 * s12)

    pb = np.sqrt(np.maximum(pb2, 0.0))
    pc = np.sqrt(np.maximum(pc2, 0.0))

    s23_min = m2_2 + m3_2 + 2*(Eb*Ec - pb*pc)
    s23_max = m2_2 + m3_2 + 2*(Eb*Ec + pb*pc)

    return s23_min,s23_max

# Generate n events uniformly across allowed phase space via accept-reject MC
def generation(n, md=m_dmeson, ma=m_kaon, mb=m_kaon, mc=m_pion, seed=None, rng=None):

    if rng is None:
        rng = np.random.default_rng(seed)

    s12_min = (ma + mb)**2
    s12_max = (md - mc)**2

    grid = np.linspace(s12_min, s12_max, 5000)

    l, h = m2bc_limit(grid, md, ma, mb, mc)
    rang = h-l
    rang_max = np.max(rang) *1.001

    m2ab_vals = np.empty(n)
    m2bc_vals = np.empty(n)

    filled = 0
    p = np.mean(rang/rang_max)

    while filled < n:

        batch = int((n-filled)/ max(p,1e-6) * 1.1)
        batch = max(10000, batch)

        s12_est = rng.uniform(s12_min, s12_max,size=batch)
        l, h = m2bc_limit(s12_est,md,ma,mb,mc)
        rang = h-l

        # Accept m2ab in proportion to its allowed m2bc range for a uniform 2D density
        u = rng.uniform(0.0, rang_max, size=batch)
        acc = u < rang

        acc_rate = acc.mean()
        p = 0.7*p + 0.3*acc_rate

        s12_acc = s12_est[acc]
        low_acc = l[acc]
        high_acc = h[acc]

        s23_acc = rng.uniform(low_acc, high_acc)

        end = min(len(s12_acc), n-filled)
        m2ab_vals[filled:filled+end] = s12_acc[:end]
        m2bc_vals[filled:filled+end] = s23_acc[:end]
        filled+=end
    return(m2ab_vals, m2bc_vals)

m2ab, m2bc = generation(100000, seed=1)

plt.figure()
plt.hist2d(m2ab, m2bc, bins=[300,300])
plt.xlabel(r"$m^2_{KK}\ \mathrm{(GeV^2)/c^4}$")
plt.ylabel(r"$m^2_{K\pi}\ \mathrm{(GeV^2)/c^4}$")
plt.colorbar(label = "counts")
plt.title("Task 1 - Uniform Distribution")

### 2. Single-Resonance Breit–Wigner Simulation


# Breit-Wigner amplitude squared |A|^2 for an isolated resonance
def amplitude_sq(m2ab, m_res=m1_res, wid=wid):

    return 1/((m_res**2 - m2ab)**2 + (m_res*wid)**2)

def resonance_events(n, md=m_dmeson, ma=m_kaon, mb=m_kaon, mc=m_pion, m_res=1.3, 
                     wid =0.015, seed=None, rng=None):

    if rng is None:
        rng = np.random.default_rng(seed)

    m2ab_temp, m2bc_temp = generation(n=20000, rng=rng)
    # Rejection sampling using the peak value at m2ab = m_res^2 as w_max
    w_max = 1/((m_res*wid)**2)
    w = amplitude_sq(m2ab_temp)

    p = float(np.mean(w/w_max))

    m2ab_rvals = np.empty(n)
    m2bc_rvals = np.empty(n)

    filled = 0

    while filled < n:
        
        batch = int((n-filled)/max(p, 1e-6) * 1.1)
        batch = max(20000, batch)

        m2ab_est, m2bc_est = generation(batch, rng=rng)

    
        w = amplitude_sq(m2ab_est)
        ratio = np.minimum(w/w_max, 1.0)
        acc = rng.random(batch) < ratio

        acc_rate = acc.mean()
        p = 0.7 * p + 0.3*acc_rate  

        m2ab_acc = m2ab_est[acc]
        m2bc_acc = m2bc_est[acc]

        end = min(len(m2ab_acc), (n-filled))
        if end > 0:
            m2ab_rvals[filled:filled+end] = m2ab_acc[:end]
            m2bc_rvals[filled:filled+end] = m2bc_acc[:end]
            filled+=end

    return m2ab_rvals, m2bc_rvals

m2ab_bg, m2bc_bg = generation(10000, seed=2)
m2ab_sig, m2bc_sig = resonance_events(5000, seed=3)

plt.figure()
plt.hist2d(m2ab_bg, m2bc_bg, bins=[300,300])
plt.hist2d(m2ab_sig, m2bc_sig, bins=[300,300])
plt.xlabel(r"$m^2_{KK}\ \mathrm{(GeV^2)/c^4}$")
plt.ylabel(r"$m^2_{K\pi}\ \mathrm{(GeV^2)/c^4}$")
plt.title("Task 2 - Resonance of decay into a and b, with background")

### 3. Coherent Two-Resonance Interference


# Complex Breit-Wigner amplitude and total amplitude squared |A_1 + a_2 * A_2|^2 (a_1 = 1)
def amp_init(mr, m2xx, wid):

    return 1/((mr**2 - m2xx)- 1j*(mr*wid))

def amplitude_tot_sq(m2ab, m2bc, a2, m1_res=m1_res, m2_res=m2_res, wid = wid):

    
    amp_1 = amp_init(m1_res, m2ab, wid)
    amp_2 = amp_init(m2_res, m2bc, wid)


    return np.abs(amp_1 + (a2)*amp_2)**2

    
def dual_resonance(n, theta, md=m_dmeson, ma=m_kaon, mb=m_kaon, mc=m_pion,
                    m1_res=1.3, m2_res=1.05, wid=0.015, 
                    seed=None, rng=None):
    
    a2 = np.exp(1j*theta)
    
    if rng is None:
        rng = np.random.default_rng(seed)

    m2ab_est, m2bc_est = generation(n=20000, rng=rng)

    # Maximum constructive interference upper bound for 2D rejection sampling
    w1_max = 1/(m1_res*wid)**2
    w2_max = 1/(m2_res*wid)**2

    w_max = (np.sqrt(w1_max) + np.abs(a2)*np.sqrt(w2_max))**2

    w = amplitude_tot_sq(m2ab_est, m2bc_est, a2)
    p = float(np.mean(w/w_max))

    m2ab_drvals = np.empty(n)
    m2bc_drvals = np.empty(n)
    filled = 0


    while filled < n:
        batch = int((n-filled)/max(p,1e-6)*1.1)
        batch = max(20000, batch)

        m2ab_est, m2bc_est = generation(batch, rng=rng)
        w = amplitude_tot_sq(m2ab_est, m2bc_est, a2)

        ratio = np.minimum(w/w_max, 1.0)
        acc = rng.random(batch) < ratio

        acc_rate = acc.mean()
        p = 0.7*p + 0.3*acc_rate

        m2ab_acc = m2ab_est[acc]
        m2bc_acc = m2bc_est[acc]

        end = min(len(m2ab_acc), n-filled)
        if end > 0:
            m2ab_drvals[filled:filled+end] = m2ab_acc[:end]
            m2bc_drvals[filled:filled+end] = m2bc_acc[:end]
            filled +=end


    return m2ab_drvals, m2bc_drvals


m2ab_0, m2bc_0 = dual_resonance(5000, theta=0, seed=4)
m2ab_pi, m2bc_pi = dual_resonance(5000, theta=(np.pi), seed=5)
m2ab_hpi, m2bc_hpi = dual_resonance(5000, theta=((np.pi)/2), seed=6)

plt.figure()
plt.hist2d(m2ab_bg, m2bc_bg, bins=[300,300])
plt.hist2d(m2ab_0, m2bc_0, bins=[300,300])
plt.xlabel(r"$m^2_{KK}\ \mathrm{(GeV^2)/c^4}$")
plt.ylabel(r"$m^2_{K\pi}\ \mathrm{(GeV^2)/c^4}$")
plt.title(r"Task 3: $\theta = 0$")

plt.figure()
plt.hist2d(m2ab_bg, m2bc_bg, bins=[300,300])
plt.hist2d(m2ab_pi, m2bc_pi, bins=[300,300])
plt.xlabel(r"$m^2_{KK}\ \mathrm{(GeV^2)/c^4}$")
plt.ylabel(r"$m^2_{K\pi}\ \mathrm{(GeV^2)/c^4}$")
plt.title(r"Task 3: $\theta = \pi$")

plt.figure()
plt.hist2d(m2ab_bg, m2bc_bg, bins=[300,300])
plt.hist2d(m2ab_hpi, m2bc_hpi, bins=[300,300])
plt.xlabel(r"$m^2_{KK}\ \mathrm{(GeV^2)/c^4}$")
plt.ylabel(r"$m^2_{K\pi}\ \mathrm{(GeV^2)/c^4}$")
plt.title(r"Task 3: $\theta = \pi/2$")

        
### 4. Unbinned Maximum Log-Likelihood Fit & 1D Projections


from scipy.optimize import minimize

m2ab_mc, m2bc_mc = generation(50000, seed=7)

# Precompute amplitude terms independent of (r2, theta) to speed up the fit
def precomp(m2ab, m2bc, m1_res=m1_res, m2_res=m2_res, wid=wid):

    amp_1 = amp_init(m1_res, m2ab, wid)
    amp_2 = amp_init(m2_res, m2bc, wid)

    a1a1 = (amp_1 * np.conj(amp_1)).real
    a2a2 = (amp_2 * np.conj(amp_2)).real

    c = amp_2 * np.conj(amp_1)
    cre = c.real
    cim = c.imag

    return a1a1, a2a2, cre, cim

aa, bb, cre, cim = precomp(m2ab_pi, m2bc_pi)
aa_m, bb_m, cre_m, cim_m = precomp(m2ab_mc, m2bc_mc)

# Expand |A_1 + r_2 * exp(i*theta) * A_2|^2 from the precomputed terms
def intensity(aa, bb, cre, cim, r2, theta):

    br = cre * np.cos(theta) - cim * np.sin(theta)
    return aa + bb*(r2**2) + 2*r2*br

lim = 1e-300

# Negative log-likelihood normalised via MC integration over the phase-space sample
def nll(params):
    r2, theta = params

    if r2 < 0.0:
        return np.inf
    
    I_d = intensity(aa, bb, cre, cim, r2, theta)
    I_m = intensity(aa_m, bb_m, cre_m, cim_m, r2, theta)

    norm = float(np.mean(I_m))
    
    I_d = np.clip(I_d, lim, None)
    norm = max(norm, lim)

    n = I_d.size

    return -np.sum(np.log(I_d)) + n*np.log(norm)


# Minimise NLL to recover r2 and theta for the theta = pi sample
bounds = [(0.0, 5.0), (0.0, 2.0*np.pi)]
x0 = np.array([1.0, 1.0])

res= minimize(nll, x0=x0, method="L-BFGS-B", bounds=bounds)
if not res.success:
    raise RuntimeError(res.message)

r2_found, theta_found = res.x

print("Task 4a fit values:")
print(f"r2 found = {r2_found}")
print(f"theta found = {theta_found}")

#One dimensional projections

N_len = len(m2ab_pi)

# Weight the MC phase-space sample by the fitted model and scale to data event counts
I_mc_fit = intensity(aa_m, bb_m, cre_m, cim_m, r2_found, theta_found)
I_mc_fit = np.clip(I_mc_fit, 0.0, None)
w = I_mc_fit/ np.sum(I_mc_fit)

    #ab

bins_ab = 60
piab_count, edge_ab = np.histogram(m2ab_pi, bins=bins_ab)
cent_ab = 0.5*(edge_ab[1:] + edge_ab[:-1])
yerr_ab = np.sqrt(np.maximum(piab_count, 1))

prob_ab, _ = np.histogram(m2ab_mc, bins=edge_ab, weights=w)
adjab_count = N_len * prob_ab

plt.figure()
plt.errorbar(cent_ab, piab_count, yerr=yerr_ab, label="Data")
plt.step(cent_ab, adjab_count, where = "mid", label="Fit (MC projected)")
plt.xlabel(r"$m^2(K^+K^-) \;[\mathrm{GeV}^2/ c^4]$")
plt.ylabel("Events per bin")
plt.title(r"Projection on $m^2(K^+K^-)$")
plt.legend()


    #bc

bins_bc = 60
pibc_count, edge_bc = np.histogram(m2bc_pi, bins=bins_bc)
cent_bc = 0.5*(edge_bc[1:] + edge_bc[:-1])
yerr_bc = np.sqrt(np.maximum(pibc_count, 1))

prob_bc, _ = np.histogram(m2bc_mc, bins=edge_bc, weights=w)
adjbc_count = N_len * prob_bc


plt.figure()
plt.errorbar(cent_bc, pibc_count, yerr=yerr_bc, label="Data")
plt.step(cent_bc, adjbc_count, where = "mid", label="Fit (MC projected)")
plt.xlabel(r"$m^2(K^-\pi^+) \;[\mathrm{GeV}^2 / c^4]$")
plt.ylabel("Events per bin")
plt.title(r"Projection on $m^2(K^-\pi^+)$")
plt.legend()

plt.show()