"""
MF-DFA Analysis - Figures 7 & 8
Figure 7: Hotel, Manufacturing, Trading, Life Insurance
Figure 8: Nepse, Commercial Bank, Development Bank, Finance
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_FILE = 'Data.csv'
CHANGEPOINTS_FILE = 'changepoints_summary.csv'
OUTPUT_DIR = 'figures/'

# Figure 7: First 4 sectors
FIGURE_7_SECTORS = ['Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

# Figure 8: Last 4 sectors
FIGURE_8_SECTORS = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance']

Q_VALUES = np.arange(-5, 5.25, 0.25)
POLYNOMIAL_ORDER = 2
MIN_SCALE = 16
NUM_SCALES = 25

# Plotting style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 150
})

# ============================================================================
# LOAD DATA
# ============================================================================

print("="*80)
print("MF-DFA ANALYSIS - FIGURES 7 & 8")
print("="*80 + "\n")

df = pd.read_csv(DATA_FILE, parse_dates=['Date'])
df = df.sort_values('Date').reset_index(drop=True)

ALL_SECTORS = FIGURE_7_SECTORS + FIGURE_8_SECTORS

for sector in ALL_SECTORS:
    df[sector] = pd.to_numeric(df[sector], errors='coerce')
    df[f'{sector}_lr'] = np.log(df[sector] / df[sector].shift(1))

df = df.dropna()

df_cp = pd.read_csv(CHANGEPOINTS_FILE)
changepoints = {}
for _, row in df_cp.iterrows():
    changepoints[row['Index']] = int(row['Changepoint_Index'])

print(f"Loaded data: {len(df)} observations")
print(f"Loaded {len(changepoints)} changepoints\n")

# ============================================================================
# MF-DFA IMPLEMENTATION
# ============================================================================

def mfdfa_robust(x, q_vals, order=POLYNOMIAL_ORDER):
    """Multifractal Detrended Fluctuation Analysis"""
    N = len(x)
    Y = np.cumsum(x - np.mean(x))
    
    s_max = max(N // 4, 20)
    scales = np.unique(np.logspace(np.log10(MIN_SCALE), 
                                   np.log10(s_max), 
                                   NUM_SCALES).astype(int))
    
    q_arr = np.array(q_vals, dtype=float)
    nq = len(q_arr)
    
    Fq_matrix = []
    valid_scales = []
    
    for s in scales:
        Ns = N // s
        if Ns < 2:
            continue
        
        F2_list = []
        
        # Forward + Backward segments
        for v in range(Ns):
            seg = Y[v*s:(v+1)*s]
            t = np.arange(s, dtype=float)
            try:
                coeffs = np.polyfit(t, seg, order)
                fit = np.polyval(coeffs, t)
                F2 = np.mean((seg - fit)**2)
                if F2 > 1e-20:
                    F2_list.append(F2)
            except:
                continue
        
        for v in range(Ns):
            start = N - (v+1)*s
            if start < 0:
                continue
            seg = Y[start:start+s]
            if len(seg) != s:
                continue
            t = np.arange(s, dtype=float)
            try:
                coeffs = np.polyfit(t, seg, order)
                fit = np.polyval(coeffs, t)
                F2 = np.mean((seg - fit)**2)
                if F2 > 1e-20:
                    F2_list.append(F2)
            except:
                continue
        
        if len(F2_list) < 4:
            continue
        
        F2_array = np.array(F2_list)
        valid_scales.append(s)
        
        Fq_row = np.zeros(nq)
        for qi, q in enumerate(q_arr):
            if abs(q) < 1e-10:
                Fq_row[qi] = np.exp(0.5 * np.mean(np.log(F2_array)))
            else:
                Fq_row[qi] = (np.mean(F2_array**(q/2.0)))**(1.0/q)
        
        Fq_matrix.append(Fq_row)
    
    if len(valid_scales) < 8:
        return None
    
    Fq_matrix = np.array(Fq_matrix)
    valid_scales = np.array(valid_scales, dtype=float)
    
    # Calculate h(q)
    hq = np.full(nq, np.nan)
    for qi in range(nq):
        Fq_col = Fq_matrix[:, qi]
        valid = np.isfinite(Fq_col) & (Fq_col > 0)
        if np.sum(valid) > 5:
            try:
                slope, _, _, _, _ = stats.linregress(
                    np.log(valid_scales[valid]),
                    np.log(Fq_col[valid])
                )
                hq[qi] = slope
            except:
                pass
    
    # τ(q) = q·h(q) - 1
    tau = q_arr * hq - 1.0
    
    # D_q = τ(q) / (q - 1)
    Dq = np.full(nq, np.nan)
    for i in range(nq):
        if abs(q_arr[i] - 1.0) > 0.05:
            Dq[i] = tau[i] / (q_arr[i] - 1.0)
        elif 0 < i < nq - 1:
            Dq[i] = (tau[i+1] - tau[i-1]) / (q_arr[i+1] - q_arr[i-1])
    
    # Singularity spectrum
    alpha = np.gradient(tau, q_arr)
    f_alpha = q_arr * alpha - tau
    
    return {
        'q': q_arr,
        'Dq': Dq,
        'alpha': alpha,
        'f_alpha': f_alpha
    }

# ============================================================================
# RUN MF-DFA FOR ALL SECTORS
# ============================================================================

print("Running MF-DFA analysis...\n")

results = {}

for sector in ALL_SECTORS:
    print(f"  {sector}...")
    
    lr_col = f'{sector}_lr'
    log_returns = df[lr_col].values
    log_returns = log_returns[np.isfinite(log_returns)]
    
    if sector not in changepoints:
        print(f"    ✗ No changepoint")
        continue
    
    cp_idx = changepoints[sector]
    lr_before = log_returns[:cp_idx]
    lr_after = log_returns[cp_idx:]
    
    np.random.seed(42)
    white_noise = np.random.randn(min(len(lr_before), len(lr_after)))
    
    result_before = mfdfa_robust(lr_before, Q_VALUES)
    result_after = mfdfa_robust(lr_after, Q_VALUES)
    result_noise = mfdfa_robust(white_noise, Q_VALUES)
    
    if result_before and result_after and result_noise:
        results[sector] = {
            'before': result_before,
            'after': result_after,
            'noise': result_noise
        }
        print(f"    ✓ Success")
    else:
        print(f"    ✗ Failed")

print(f"\n✓ Completed {len(results)} sectors\n")

# ============================================================================
# FUNCTION TO CREATE FIGURE
# ============================================================================

def create_figure(sectors, fig_num):
    """Create a 4×2 figure for 4 sectors"""
    
    print(f"Creating Figure {fig_num}...\n")
    
    fig = plt.figure(figsize=(14, 16))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    COLOR_BEFORE = '#228B22'  # Green
    COLOR_AFTER = '#4169E1'   # Blue
    COLOR_NOISE = '#FF69B4'   # Pink
    
    for idx, sector in enumerate(sectors):
        
        if sector not in results:
            print(f"  ✗ {sector} - No results")
            continue
        
        res = results[sector]
        row = idx
        
        # ====================================================================
        # LEFT: D_q vs q
        # ====================================================================
        
        ax_dq = fig.add_subplot(gs[row, 0])
        
        for key, color, label, ls, lw in [
            ('before', COLOR_BEFORE, 'Before change-point', '-', 2.5),
            ('after', COLOR_AFTER, 'After change-point', '-', 2.5),
            ('noise', COLOR_NOISE, 'White noise', '--', 2.0)
        ]:
            data = res[key]
            valid = np.isfinite(data['Dq'])
            ax_dq.plot(data['q'][valid], data['Dq'][valid],
                      color=color, linewidth=lw, linestyle=ls,
                      label=label, alpha=0.9)
        
        ax_dq.set_xlabel('$q$ - order', fontweight='bold', fontsize=11)
        ax_dq.set_ylabel('$D_q$', fontweight='bold', fontsize=11)
        ax_dq.set_title(f'({chr(97+idx*2)}) {sector}', 
                       fontweight='bold', loc='left', fontsize=11, pad=10)
        ax_dq.grid(True, alpha=0.25, linewidth=0.5)
        ax_dq.set_xlim([-5.5, 5.5])
        ax_dq.legend(loc='best', framealpha=0.95, fontsize=8.5)
        
        # ====================================================================
        # RIGHT: f(α) vs α
        # ====================================================================
        
        ax_fa = fig.add_subplot(gs[row, 1])
        
        for key, color, ls, lw in [
            ('before', COLOR_BEFORE, '-', 2.5),
            ('after', COLOR_AFTER, '-', 2.5),
            ('noise', COLOR_NOISE, '--', 2.0)
        ]:
            data = res[key]
            alpha = data['alpha']
            f_alpha = data['f_alpha']
            
            valid = np.isfinite(alpha) & np.isfinite(f_alpha)
            alpha_v = alpha[valid]
            f_alpha_v = f_alpha[valid]
            
            sort_idx = np.argsort(alpha_v)
            ax_fa.plot(alpha_v[sort_idx], f_alpha_v[sort_idx],
                      color=color, linewidth=lw, linestyle=ls, alpha=0.9)
        
        ax_fa.set_xlabel('$\\alpha$', fontweight='bold', fontsize=11)
        ax_fa.set_ylabel('$f(\\alpha)$', fontweight='bold', fontsize=11)
        ax_fa.set_title(f'({chr(98+idx*2)}) {sector}', 
                       fontweight='bold', loc='left', fontsize=11, pad=10)
        ax_fa.grid(True, alpha=0.25, linewidth=0.5)
        
        print(f"  ✓ {sector}")
    
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    
    # Save
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = f'{OUTPUT_DIR}Figure{fig_num}_MFDFA_Grid.png'
    plt.savefig(filename, dpi=300, facecolor='white', bbox_inches='tight')
    print(f"\n✓ Saved: {filename}\n")
    
    plt.show(block=False)
    plt.pause(1)

# ============================================================================
# CREATE FIGURES 7 AND 8
# ============================================================================

print("="*80)
print("GENERATING FIGURES")
print("="*80 + "\n")

# Figure 7: Hotel, Manufacturing, Trading, Life Insurance
create_figure(FIGURE_7_SECTORS, 7)

# Figure 8: Nepse, Commercial Bank, Development Bank, Finance
create_figure(FIGURE_8_SECTORS, 8)

plt.show()

print("="*80)
print("✓ ALL FIGURES COMPLETE")
print("="*80)
