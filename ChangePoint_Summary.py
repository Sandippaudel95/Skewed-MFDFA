"""
Table 1: Statistics and Tests
Descriptive statistics, normality tests, stationarity tests, and other diagnostic tests
Similar to Table 1 in the reference paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_FILE = 'Data.csv'
OUTPUT_DIR = 'tables/'
SAVE_TABLE = True

# All 8 indices
INDICES = ['Nepse', 'Commercial Bank', 'Development Bank', 'Finance', 
           'Hotel', 'Manufacturing', 'Trading', 'Life Insurance']

def load_and_prepare_data(filepath):
    """Load data and calculate log-returns"""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate log-returns
    for col in INDICES:
        if col in df.columns:
            df[f'{col}_log_return'] = np.log(df[col] / df[col].shift(1))
    
    df = df.dropna().reset_index(drop=True)
    print(f"Data loaded: {len(df)} observations\n")
    
    return df

def calculate_descriptive_stats(data):
    """Calculate descriptive statistics for log-returns"""
    data_clean = data[~np.isnan(data)]
    
    stats_dict = {
        'Minimum': np.min(data_clean),
        'Maximum': np.max(data_clean),
        'Mean': np.mean(data_clean),
        'Std_Deviation': np.std(data_clean, ddof=1),
        'Coef_Variation': (np.std(data_clean, ddof=1) / np.abs(np.mean(data_clean))) * 100 if np.mean(data_clean) != 0 else np.nan,
        'Kurtosis': stats.kurtosis(data_clean, fisher=False),  # Excess kurtosis + 3
        'Skewness': stats.skew(data_clean)
    }
    
    return stats_dict

def jarque_bera_test(data):
    """Jarque-Bera test for normality"""
    data_clean = data[~np.isnan(data)]
    jb_stat, jb_pval = stats.jarque_bera(data_clean)
    return jb_stat, jb_pval

def adf_test(data):
    """Augmented Dickey-Fuller test for stationarity"""
    data_clean = data[~np.isnan(data)]
    try:
        adf_result = adfuller(data_clean, autolag='AIC')
        adf_stat = adf_result[0]
        adf_pval = adf_result[1]
        return adf_stat, adf_pval
    except:
        return np.nan, np.nan

def gph_test(data, max_lag=None):
    """
    Geweke-Porter-Hudak (GPH) test for long memory
    Estimates the fractional differencing parameter d
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if max_lag is None:
        max_lag = int(n ** 0.5)  # Rule of thumb: sqrt(n)
    
    try:
        # Compute periodogram
        from scipy import signal
        freqs, psd = signal.periodogram(data_clean, scaling='spectrum')
        
        # Use low frequencies (excluding zero)
        m = min(max_lag, len(freqs) // 4)
        freqs_low = freqs[1:m+1]
        psd_low = psd[1:m+1]
        
        # Log-log regression
        x = np.log(4 * np.sin(np.pi * freqs_low) ** 2)
        y = np.log(psd_low)
        
        # Regression: log(I(λ)) = c - d * log(4sin²(πλ))
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        
        d_hat = -slope  # Fractional differencing parameter
        
        return d_hat
    
    except:
        return np.nan

def bds_test_simple(data, epsilon=None, max_dim=2):
    """
    Simplified BDS test for nonlinearity/chaos
    Tests if data is i.i.d. (independent and identically distributed)
    Returns average BDS statistic across dimensions
    """
    data_clean = data[~np.isnan(data)]
    n = len(data_clean)
    
    if epsilon is None:
        epsilon = np.std(data_clean, ddof=1)  # Use standard deviation as threshold
    
    try:
        bds_stats = []
        
        # Compute correlation integrals for different embedding dimensions
        for m in range(1, max_dim + 1):
            # Correlation integral
            count = 0
            pairs = 0
            
            for i in range(n - m):
                for j in range(i + 1, n - m):
                    # Check if all m-dimensional vectors are within epsilon
                    is_close = True
                    for k in range(m):
                        if abs(data_clean[i + k] - data_clean[j + k]) > epsilon:
                            is_close = False
                            break
                    
                    if is_close:
                        count += 1
                    pairs += 1
            
            if pairs > 0:
                c_m = count / pairs
                if c_m > 0:
                    bds_stat = np.sqrt(n) * (c_m - c_m ** m)
                    bds_stats.append(abs(bds_stat))
        
        return np.mean(bds_stats) if len(bds_stats) > 0 else np.nan
    
    except:
        return np.nan

def count_outliers(data):
    """Count mild and extreme outliers using IQR method"""
    data_clean = data[~np.isnan(data)]
    
    q1 = np.percentile(data_clean, 25)
    q3 = np.percentile(data_clean, 75)
    iqr = q3 - q1
    
    # Mild outliers: outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    lower_mild = q1 - 1.5 * iqr
    upper_mild = q3 + 1.5 * iqr
    mild_outliers = np.sum((data_clean < lower_mild) | (data_clean > upper_mild))
    
    # Extreme outliers: outside [Q1 - 3*IQR, Q3 + 3*IQR]
    lower_extreme = q1 - 3 * iqr
    upper_extreme = q3 + 3 * iqr
    extreme_outliers = np.sum((data_clean < lower_extreme) | (data_clean > upper_extreme))
    
    # Separate low and high
    low_outliers = np.sum(data_clean < lower_mild)
    high_outliers = np.sum(data_clean > upper_mild)
    low_extremes = np.sum(data_clean < lower_extreme)
    high_extremes = np.sum(data_clean > upper_extreme)
    
    return {
        'low_outliers': low_outliers,
        'high_outliers': high_outliers,
        'low_extremes': low_extremes,
        'high_extremes': high_extremes
    }

def create_statistics_table(df):
    """Create comprehensive statistics table for all indices"""
    
    print("\n" + "="*150)
    print("TABLE 1: STATISTICS AND TESTS")
    print("="*150)
    
    results = []
    
    for index_name in INDICES:
        print(f"\nProcessing {index_name}...")
        
        log_return_col = f'{index_name}_log_return'
        if log_return_col not in df.columns:
            print(f"  Warning: {log_return_col} not found")
            continue
        
        # Get data
        data = df[log_return_col].values
        level_data = df[index_name].values
        data_clean = data[~np.isnan(data)]
        
        # Descriptive statistics
        desc_stats = calculate_descriptive_stats(data_clean)
        
        # Tests
        jb_stat, jb_pval = jarque_bera_test(data_clean)
        adf_stat, adf_pval = adf_test(data_clean)
        gph_d = gph_test(data_clean)
        bds_stat = bds_test_simple(data_clean)
        
        # Outliers
        outliers = count_outliers(data_clean)
        
        # Store results
        result = {
            'Index': index_name,
            'Frequency': 'daily',
            'Minimum': desc_stats['Minimum'],
            'Maximum': desc_stats['Maximum'],
            'Mean': desc_stats['Mean'],
            'Std_Deviation': desc_stats['Std_Deviation'],
            'Coef_Variation': desc_stats['Coef_Variation'],
            'Kurtosis': desc_stats['Kurtosis'],
            'Skewness': desc_stats['Skewness'],
            'JB_test': jb_stat,
            'ADF_test': adf_stat,
            'GPH_d': gph_d,
            'BDS_test': bds_stat,
            'Low_outliers': outliers['low_outliers'],
            'High_outliers': outliers['high_outliers'],
            'Low_extremes': outliers['low_extremes'],
            'High_extremes': outliers['high_extremes']
        }
        
        results.append(result)
    
    # Create DataFrame
    df_table = pd.DataFrame(results)
    
    return df_table

def print_formatted_table(df_table):
    """Print nicely formatted table"""
    
    print("\n" + "="*180)
    print("TABLE 1: STATISTICS AND TESTS (Similar to Reference Paper)")
    print("="*180)
    print("Estimates with asterisks (*) are performed on log-return time series")
    print("="*180)
    
    # Part 1: Basic Statistics
    print("\nPART 1: DESCRIPTIVE STATISTICS")
    print("-"*180)
    print(f"{'Index':<20} {'Frequency':<12} {'Minimum*':<12} {'Maximum*':<12} {'Mean*':<12} "
          f"{'Std Dev*':<12} {'Coef Var(%)':<12}")
    print("-"*180)
    
    for _, row in df_table.iterrows():
        print(f"{row['Index']:<20} {row['Frequency']:<12} "
              f"{row['Minimum']:<12.6f} {row['Maximum']:<12.6f} "
              f"{row['Mean']:<12.6f} {row['Std_Deviation']:<12.6f} "
              f"{row['Coef_Variation']:<12.2f}")
    
    # Part 2: Distribution Tests
    print("\n" + "-"*180)
    print("PART 2: DISTRIBUTION CHARACTERISTICS")
    print("-"*180)
    print(f"{'Index':<20} {'Kurtosis*':<15} {'Skewness*':<15} {'JB test*':<15} "
          f"{'ADF test*':<15} {'GPH(d)*':<15}")
    print("-"*180)
    
    for _, row in df_table.iterrows():
        print(f"{row['Index']:<20} {row['Kurtosis']:<15.5f} {row['Skewness']:<15.5f} "
              f"{row['JB_test']:<15.2f} {row['ADF_test']:<15.5f} "
              f"{row['GPH_d']:<15.5f}")
    
    # Part 3: Nonlinearity and Outliers
    print("\n" + "-"*180)
    print("PART 3: NONLINEARITY AND OUTLIERS")
    print("-"*180)
    print(f"{'Index':<20} {'BDS test*':<15} {'Low outliers*':<15} {'High outliers*':<15} "
          f"{'Low extremes*':<15} {'High extremes*':<15}")
    print("-"*180)
    
    for _, row in df_table.iterrows():
        print(f"{row['Index']:<20} {row['BDS_test']:<15.5f} "
              f"{row['Low_outliers']:<15.0f} {row['High_outliers']:<15.0f} "
              f"{row['Low_extremes']:<15.0f} {row['High_extremes']:<15.0f}")
    
    print("="*180)

def save_table_to_files(df_table):
    """Save table to CSV and formatted text file"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save to CSV
    csv_filename = f'{OUTPUT_DIR}Table1_Statistics.csv'
    df_table.to_csv(csv_filename, index=False)
    print(f"\nTable saved to CSV: {csv_filename}")
    
    # Save formatted table to text file
    txt_filename = f'{OUTPUT_DIR}Table1_Statistics_Formatted.txt'
    with open(txt_filename, 'w') as f:
        f.write("="*180 + "\n")
        f.write("TABLE 1: STATISTICS AND TESTS\n")
        f.write("="*180 + "\n\n")
        
        # Write to file (similar to console output)
        f.write(df_table.to_string(index=False))
        f.write("\n" + "="*180 + "\n")
        
        # Add interpretation
        f.write("\n\nINTERPRETATION:\n")
        f.write("-" * 80 + "\n")
        f.write("Kurtosis: >3 indicates heavy tails (leptokurtic), <3 indicates light tails\n")
        f.write("Skewness: >0 indicates right-skewed, <0 indicates left-skewed\n")
        f.write("JB test: Large value indicates rejection of normality\n")
        f.write("ADF test: More negative indicates stronger evidence of stationarity\n")
        f.write("GPH(d): d≈0 indicates no long memory, d>0 indicates long memory\n")
        f.write("BDS test: Large value indicates nonlinearity/dependence\n")
        f.write("="*180 + "\n")
    
    print(f"Formatted table saved to: {txt_filename}")
    
    # Save LaTeX version
    latex_filename = f'{OUTPUT_DIR}Table1_Statistics.tex'
    with open(latex_filename, 'w') as f:
        latex_table = df_table.to_latex(index=False, float_format="%.4f")
        f.write(latex_table)
    print(f"LaTeX table saved to: {latex_filename}")

def main():
    print("="*80)
    print("TABLE 1: STATISTICS AND TESTS GENERATION")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(DATA_FILE)
    
    # Calculate statistics
    print("\nCalculating statistics and running tests...")
    df_table = create_statistics_table(df)
    
    # Print formatted table
    print_formatted_table(df_table)
    
    # Save to files
    if SAVE_TABLE:
        save_table_to_files(df_table)
    
    print("\n" + "="*80)
    print("Table 1 generation complete!")
    print("="*80)
    print("\nFiles created:")
    print(f"  1. {OUTPUT_DIR}Table1_Statistics.csv (Raw data)")
    print(f"  2. {OUTPUT_DIR}Table1_Statistics_Formatted.txt (Readable format)")
    print(f"  3. {OUTPUT_DIR}Table1_Statistics.tex (LaTeX format for paper)")

if __name__ == "__main__":
    main()
