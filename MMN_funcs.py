"""
MMN_funcs.py - Helper functions for the Optimum-1 MMN analysis

Functions:
  buildSdfDF_mmn          - Build SDF DataFrame from .mat files (USED)
  create_mmn_colormap_for_plots - Create color maps for deviant types (USED)
  fit_glm_model           - Fit GLM models (USED in time-resolved analysis)
  compute_model_metrics   - Compute model fit metrics (USED)
  remove_sdf_outlier_trials - Remove outlier trials by IQR (USED)
  prepare_mmn_data_for_glm - Prepare data for GLM/LME analysis (USED)
  get_smoothed_data2      - Fast per-trial SDF smoothing (USED)

  # --- from MMN_stathelp ---
  _to_ms_int          - Convert seconds to integer ms
  _trials_by_time     - Pivot trial data to trial×time matrix
  _find_clusters      - Find contiguous True segments
  _draw_segments      - Draw significance segments on axes
  cluster_permutation_1d - Cluster-based permutation test
  sliding_window_perm_raw - Sliding window permutation (uncorrected)
  sliding_window_perm_fdr - Sliding window permutation (FDR corrected)
  apply_fdr_correction_across_time_and_deviants - Multi-contrast FDR
  smooth_sdf          - Moving-average smoothing of SDF trace
  unitFRHists         - Per-unit firing rate histograms
"""

import numpy as np
from scipy.signal import decimate
from scipy.stats import binomtest
import scipy.stats as stats
import pandas as pd
import copy
from pathlib import Path
from typing import List, Optional, Tuple
import statsmodels.formula.api as smf
import statsmodels.discrete.count_model as smd
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import gc

def buildSdfDF_mmn(sdfIn, unitInfo, IDtemp, trlInfoTemp, target_regions = None,r=1, minFR=0, normBy='block', normPeriod=(-0.1, 0.45), catIdexes = False,sessionStr = ''):
    """
    Builds a DataFrame from spike density data for MMN task.
    
    Parameters:
    -----------
    sdfIn : dict
        Dictionary containing spike density data with 'sdf' field that has 'trial', 'time', and 'label' fields.
        If normBy='block', should also have 'sdfNormbyBlck' field.
    unitInfo : object
        Object containing unit information with fields:
        - meanFR: mean firing rate for each unit
        - Bregion: brain region for each unit
        - isSUA: whether each unit is a single unit (True) or multi-unit (False)
    IDtemp : str
        Subject ID
    trlInfoTemp : pandas.DataFrame
        DataFrame containing trial information with columns:
        - eventID: event type for each trial ('Std', 'LocLeft', etc.)
        - trlNum: trial number
        - Block: block number
    r : int
        Decimation factor for the time dimension (default: 1, no decimation)
    minFR : float
        Minimum firing rate to include unit (default: 0, include all units)
    normBy : str
        Normalization method: 'block' (normalize by std block mean), 'RA' (last 20 standard trials), 
        or None (no normalization)
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame containing spike density data with metadata
    """


    # sdfIn = sdfMAT.copy()
    # unitInfo = spkMAT['ALLspikesInfo']
    # r=rDec
    # minFR=minFRcrit
    # normBy=sdf_norm
    RAwindow_size=20 # number of trials for rolling average normalization
    if target_regions is None:
    # Define target brain regions for grouping
        target_regions = {
            'HPC': ['HCzD', 'HCzI', 'HcaI', 'HCa', 'hkaI', 'hkaD', 'HkD', 'HkI', 'HipI', 'HCuI', 'HCpD', 'HCu', 'HcuD', 'HCpI', 'hquD', 'HIPI'],
            'Amy': ['AMD', 'Am', 'AmD', 'AMII', 'AMID', 'AI', 'AmI'],
            'AIns': ['InAnt'],
            'PIns': ['InPos'],
            'TTG': ['TTG', 'chan']
        }
    
    
    # Step 1: Remove NaN values and validate data dimensions
    if sdfIn['sdf']['trial'].ndim == 2:  # Single unit
        valid_indices = ~np.any(np.isnan(sdfIn['sdf']['trial']), axis=0)
        clean_data = np.expand_dims(sdfIn['sdf']['trial'][:, valid_indices], axis=1)
        
            
        validUnits = np.array([unitInfo.meanFR >= minFR])
        unitInfo.Bregion = np.expand_dims(unitInfo.Bregion, axis=0)
        unitInfo.isSUA = np.expand_dims(unitInfo.isSUA, axis=0)
        unLabels = np.expand_dims(sdfIn['sdf']['label'], axis=0)
        
    elif sdfIn['sdf']['trial'].ndim == 3:  # Multiple units
        valid_indices = ~np.any(np.isnan(sdfIn['sdf']['trial']), axis=(0, 1))
        clean_data = sdfIn['sdf']['trial'][:, :, valid_indices]
          
        validUnits = np.array(unitInfo.meanFR >= minFR)
        unLabels = np.array(sdfIn['sdf']['label'])
    
    # Extract time vector for valid indices
    tvec = sdfIn['sdf']['time'][valid_indices]
    
    # Map brain regions to target regions
    for targReg in target_regions:
        unitInfo.Bregion[np.isin(unitInfo.Bregion, target_regions[targReg])] = targReg
    
    # Check if there are valid units based on minimum firing rate
    if np.all(~validUnits):
        print(f'{IDtemp}: No units with firing rate >= {minFR} Hz')
        return pd.DataFrame()  # Return empty DataFrame
    else:
        clean_data = clean_data[:, validUnits, :]
    
    # Apply decimation if requested (r > 1)
    if r == 1:
        decimated_data = clean_data
    else:
        # Apply decimation along time dimension (axis=-1)
        decimated_data = np.array([decimate(signal, r, axis=-1) for signal in clean_data])
        #decimated_data = np.array(clean_data[:, :, ::r])
        # Adjust time vector
        tvec = tvec[::r]
    
    # Get dimensions
    Nt, Nn, t = decimated_data.shape
    
    # Create deviant type flags for each trial
    isStandard = trlInfoTemp['eventID'] == 'Std'
    isDeviant = ~isStandard
    # Create index arrays
    index_arrays = [
        np.repeat(IDtemp, Nt * Nn * t),                         # ID
        np.tile(np.repeat(unitInfo.Bregion[validUnits], t), Nt), # Brain region
        np.tile(np.repeat(unLabels[validUnits], t), Nt),         # Unit label
        np.tile(np.repeat(unitInfo.isSUA[validUnits], t), Nt),   # SU flag
        np.repeat(trlInfoTemp.Block.values, Nn * t),            # Block
        np.repeat(trlInfoTemp.habituation.values, Nn * t),      # habituation trials
        np.repeat(isDeviant.values, Nn * t),                    # Is any deviant
    ]
    # Define names for index arrays
    index_names = [
        'ID', 'BrainRegion', 'UnitLabel', 'SU', 'Block', 'habituation','isDeviant'
    ]
    
    if catIdexes:
        # Define deviant categories for MMN task
        deviant_categories = {
            'Location': ['LocLeft', 'LocRight'],
            'Intensity': ['intensityDown', 'intensityUp'],
            'Frequency': ['Freq_450', 'Freq_550'],
            'Timing': ['Dur25', 'Gap']
        }
        # Create category flags
        category_flags = {}
        for category, deviants in deviant_categories.items():
            category_flags[f'is{category}'] = trlInfoTemp['eventID'].isin(deviants)
        
        # Create individual deviant flags
        deviant_flags = {}
        all_deviants = ['Std', 'LocLeft', 'LocRight', 'intensityDown', 'intensityUp', 
                         'Freq_450', 'Freq_550', 'Dur25', 'Gap']
        for deviant in all_deviants:
            deviant_flags[f'is{deviant}'] = trlInfoTemp['eventID'] == deviant
        
        # Add category flags to index arrays
        for flag_name, flag_values in category_flags.items():
            index_arrays.append(np.repeat(flag_values.values, Nn * t))
        
        # Add individual deviant flags to index arrays
        for flag_name, flag_values in deviant_flags.items():
            index_arrays.append(np.repeat(flag_values.values, Nn * t))

        # Add category flag names
        index_names.extend(category_flags.keys())
        
        # Add individual deviant flag names
        index_names.extend(deviant_flags.keys())
            
    # Create multi-index
    index = pd.MultiIndex.from_arrays(index_arrays, names=index_names)
    
    # Flatten spike density data
    flat_sdf = decimated_data.reshape(Nt * Nn * t)
    
    # Create DataFrame
    if normBy in ['block','RA']:
        postfix = '_Norm'
        # Find time window indices for normalization
        time_mask = (tvec >= normPeriod[0]) & (tvec <= normPeriod[1])
        # Calculate rolling normalization
        data_norm = np.zeros_like(decimated_data)
        if normBy == 'RA':
            postfix += 'RA'
            for n in range(Nn):  # For each neuron
                # Calculate mean activity in the specified window for each trial
                trial_means = np.mean(decimated_data[:, n, :][:, time_mask], axis=1)
                # Calculate rolling baseline for each trial
                for i in range(Nt):
                    if i == 0:  # First trial
                        baseline = trial_means[0]
                    else:
                        # Find standard trials within the window
                        window_start = max(0, i - RAwindow_size)
                        standard_trials_mask = isStandard[window_start:i]
                        
                        if np.any(standard_trials_mask):  # If there are standard trials in the window
                            # Use only standard trials for baseline calculation
                            baseline = np.mean(trial_means[window_start:i][standard_trials_mask])
                        else:
                            # If no standard trials in window, use all trials as fallback
                            baseline = np.mean(trial_means[window_start:i])
                    
                    # Subtract this baseline from the entire trial
                    data_norm[i, n, :] = decimated_data[i, n, :] - baseline        
        elif normBy == 'block':           
            # Get block information from the dataframe
            blocks = trlInfoTemp.Block.values
            unique_blocks = np.unique(blocks)
            
            for n in range(Nn):  # For each neuron
                # Calculate mean activity in the specified window for each trial
                trial_means = np.mean(decimated_data[:, n, :][:, time_mask], axis=1)
                
                # Process each block separately
                for block in unique_blocks:
                    # Create mask for standard trials in this block
                    block_mask = (blocks == block)
                    standard_mask = isStandard & block_mask
                    
                    if np.any(standard_mask):  # If there are standard trials in this block
                        # Calculate mean of standard trials in this block
                        block_baseline = np.mean(trial_means[standard_mask])
                        
                        # Normalize all trials in this block using the standard trial mean
                        block_trials = np.where(block_mask)[0]
                        for i in block_trials:
                            data_norm[i, n, :] = decimated_data[i, n, :] - block_baseline
                    else:
                        # If no standard trials in block (unlikely), use all trials in block
                        block_baseline = np.mean(trial_means[block_mask])
                        block_trials = np.where(block_mask)[0]
                        for i in block_trials:
                            data_norm[i, n, :] = decimated_data[i, n, :] - block_baseline
        
        flat_sdfNorm = data_norm.reshape(Nt * Nn * t)
        df = pd.DataFrame(
            np.column_stack([flat_sdf, flat_sdfNorm]),
            index=index,
            columns=['SpikeDensity', f'SpikeDensity{postfix}']
        )
    else:
        df = pd.DataFrame(
            flat_sdf,
            index=index,
            columns=['SpikeDensity']
        )
    
    # Add eventID column
    df['eventID'] = np.repeat(trlInfoTemp.eventID.values, Nn * t)
    
    # Add unique unit label
    df['UniqueLabel'] = df.index.get_level_values('ID').astype(str) + "_" + \
                         df.index.get_level_values('UnitLabel').astype(str) + f'S{sessionStr}'
    
    # Add time column
    df['time'] = np.tile(tvec, Nt * Nn)
    
    df['trlNum'] =  np.repeat(trlInfoTemp.trlNum.values, Nn * t)           # Trial number
    df['trlNumInBlock'] =  np.repeat(trlInfoTemp.trlNumInBlock.values, Nn * t)           # Trial number
    if not(catIdexes): #
        df = df.droplevel(['UnitLabel'])

    return df


def get_smoothed_data2(df,
                      sdf_col='SpikeDensityNormRA',
                      time_col='time',
                      window=0.025):
    from scipy.ndimage import uniform_filter1d
    # compute dt & window_samples
    times = np.sort(df[time_col].unique())
    dt = np.diff(times).mean()
    window_samples = int(window / dt)
    
    # pre-allocate output
    out = df.copy()
    arr = df[sdf_col].values
    
    # apply uniform_filter1d *just once* over the flattened array,
    # but do it per group â€” SciPy does the C loop for us
    # here we use groupby + .transform to feed each group into SciPy
    out[sdf_col] = (
        df
        .groupby(['UniqueLabel','trlNum'])[sdf_col]
        .transform(lambda x: uniform_filter1d(x, window_samples, mode='reflect'))
    )
    return out
def create_mmn_colormap_for_plots():
    """
    Creates a colormap for MMN experiments with category-specific colors.
    Adapted for use with seaborn/matplotlib plots for peak latency visualization.
    
    Returns:
    --------
    dict
        Dictionary mapping DeviantCategory values to colors
    dict
        Dictionary mapping detailed eventID values to colors
    """
    # Define base colors for each category type - using lighter, more pastel tones
    category_colors = {
        'Standard': '#E8E8E8',  # Very light gray
        'Location': ['#D6EAF8', '#85C1E9'],  # Very light blue, Soft mid-blue
        'Intensity': ['#F5CBA7', '#E59866'],  # Light peach, Soft apricot
        'Frequency': ['#D5F5E3', '#82E0AA'],  # Very light mint, Soft mint
        'Timing': ['#E8DAEF', '#BB8FCE'],   # Light lavender, Soft lavender,
        'Deviant': '#E74C3C'
    }
    
    # Map to specific condition names
    condition_colors = {
        'Std': category_colors['Standard'],
        'LocLeft': category_colors['Location'][0],
        'LocRight': category_colors['Location'][1],
        'intensityDown': category_colors['Intensity'][0],
        'intensityUp': category_colors['Intensity'][1],
        'Freq_450': category_colors['Frequency'][0],
        'Freq_550': category_colors['Frequency'][1],
        'Dur25': category_colors['Timing'][0],
        'Gap': category_colors['Timing'][1]
    }
    
    # Create mapping for DeviantCategory
    category_palette = {
        'Standard': category_colors['Standard'],
        'Location': '#85C1E9',  # Mid-blue
        'Intensity': '#E59866',  # Soft apricot
        'Frequency': '#82E0AA',  # Soft mint
        'Timing': '#BB8FCE',      # Soft lavender,
        'isStandard': category_colors['Standard'],
        'isLocation': '#85C1E9',  # Mid-blue
        'isIntensity': '#E59866',  # Soft apricot
        'isFrequency': '#82E0AA',  # Soft mint
        'isTiming': '#BB8FCE',      # Soft lavender,
        'isDeviant': category_colors['Deviant']
    }
    
    return category_palette, condition_colors


def fit_glm_model(equation, data, model_info):
    """Fit GLM with proper variable naming"""
    if model_info['family'] == 'zip':
        # Get design matrix with proper names
        ols_model = smf.ols(equation, data)
        y = data[equation.split('~')[0].strip()]
        X = ols_model.exog
        var_names = ols_model.exog_names
        
        # Create model
        model = smd.ZeroInflatedPoisson(
            endog=y,
            exog=X,
            exog_infl=X
        )
        
        # Store variable names for later reference
        model._var_names = var_names
        
        try:
            result = model.fit()
            
            # Create proper names for results
            count_names = var_names
            inflate_names = ['inflate_' + name for name in var_names]
            all_names = inflate_names + count_names
            
            # Rename the result arrays
            for attr in ['params', 'tvalues', 'pvalues', 'bse']:
                if hasattr(result, attr):
                    s = getattr(result, attr)
                    if len(s) == len(all_names):
                        s.index = all_names
                        setattr(result, attr, s)
            
            return result
            
        except Exception as e:
            print(f"Failed to fit ZIP model: {str(e)}")
            return None
    
    else:
        try:
            return smf.glm(equation, data=data, 
                         family=model_info['family']).fit()
        except Exception as e:
            print(f"Failed to fit GLM model: {str(e)}")
            return None
        
        
def compute_model_metrics(result, data, response_var, model_type = 'LME', group_var = ''):
    """Compute metrics for GLM models"""
    if result is None:
        return None
    # Get predicted values (fixed effects)
    n = len(data[response_var])
    k = len(result.params)
    if model_type == 'LME':
        y_pred_fixed = result.predict()
        y_true = data[response_var]
        # Total effects (fixed + random)
        # Add random effects to the total prediction
        y_pred_total = copy.copy(y_pred_fixed)
        for u_i, un_tmp in enumerate(result.random_effects.keys()):
            y_pred_total[data[group_var] == un_tmp] += result.random_effects[un_tmp][0]
        
        # R-squared calculations
        ss_total = np.sum((y_true - np.mean(y_true))**2)
        ss_residual_fixed = np.sum((y_true - y_pred_fixed)**2)
        r2_marginal = 1 - (ss_residual_fixed / ss_total)
        
        ss_residual_total = np.sum((y_true - y_pred_total)**2)
        r2 = 1 - (ss_residual_total / ss_total)
    elif model_type == 'GLM':
        y_true = data[response_var]
        y_pred = result.fittedvalues
        # Basic metrics
        ss_total = np.sum((y_true - np.mean(y_true))**2)
        ss_residual = np.sum((y_true - y_pred)**2)
        r2 = 1 - (ss_residual / ss_total)
        r2_marginal = None
    # Check for converged attribute - different models have different convergence indicators
    if hasattr(result, 'converged'):
        converged = result.converged
    elif hasattr(result, 'mle_retvals'):
        # For some models, convergence info is in mle_retvals
        converged = result.mle_retvals.get('converged', True) if result.mle_retvals else False
    else:
        # For Zero-Inflated models and others, assume converged if we got a result
        converged = True
    metrics = {
        'AIC': result.aic,
        'BIC': -2 * result.llf + np.log(n) * k,#result.bic,
        'R2': r2,
        'adj_R2': 1 - (1-r2)*(n-1)/(n-k-1),
        'R2_marginal':r2_marginal,
        'R2_conditional':r2,
        'llf': result.llf,
        'n_params': k,
        'converged': converged,
        'n_observations': n
    }
    
    # Add model-specific metrics
    if hasattr(result, 'deviance'):
        metrics['deviance'] = result.deviance
    if hasattr(result, 'pearson_chi2'):
        metrics['pearson_chi2'] = result.pearson_chi2
    return metrics 

def remove_sdf_outlier_trials(df, epoch=(-0.2, 0.6), iqr_multiplier=1.5, sdfStr='SpikeDensity', verbose = True):
    """
    Remove trial outliers from SDF DataFrame based on mean activity during specified epoch.
    Outlier detection is performed separately for each unique unit (UniqueLabel).
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame produced by buildSdfDF containing SDF data and metadata
    epoch : tuple
        Time window (start, end) in seconds for computing mean activity
    iqr_multiplier : float
        Multiplier for IQR to determine outlier bounds (default 1.5)
    sdfStr : str
        SDF variable - 'SpikeDensity', 'SpikeDensityNorm', or 'SpikeDensityNormRA'
    use_eventID : bool
        Whether to use the eventID column for condition reporting (recommended for MMN task)
        
    Returns:
    --------
    df_clean : pandas.DataFrame
        DataFrame with outlier trials removed
    outlier_info : dict
        Dictionary containing outlier information per unit
    """
    
    # Check if eventID column exists when use_eventID is True
    global_event_counts = df.drop_duplicates('trlNum')['eventID'].value_counts().to_dict()
    global_removed_by_event = {}
    
    # Initialize dictionary to store outlier information
    outlier_info = {
        'unit_labels': [],
        'outlier_trials': [],
        'total_trials': [],
        'bounds': [],
        'outlier_values': [],
        'outlier_conditions': []
    }
    
    # Get list of unique units
    unique_units = df['UniqueLabel'].unique()
    
    # Initialize mask for valid trials
    valid_mask = pd.Series(True, index=df.index)
    
    # Process each unit separately
    for unit in unique_units:
        # Get data for this unit
        unit_data = df[df['UniqueLabel'] == unit]
        
        # Get trial numbers for this unit
        trial_nums = unit_data['trlNum'].unique()
        
        # Calculate mean activity during epoch for each trial
        trial_means = []
        trial_indices = []  # To store original indices
        
        for trial in trial_nums:
            trial_data = unit_data[
                (unit_data['trlNum'] == trial) & 
                (unit_data['time'] >= epoch[0]) & 
                (unit_data['time'] <= epoch[1])
            ]
            trial_means.append(trial_data[sdfStr].mean())
            trial_indices.append(trial_data.index[0])  # Store first index for this trial
        
        trial_means = np.array(trial_means)
        
        # Calculate quartiles and IQR
        q1 = np.percentile(trial_means, 25)
        q3 = np.percentile(trial_means, 75)
        iqr = q3 - q1
        
        # Define bounds
        lower_bound = q1 - iqr_multiplier * iqr
        upper_bound = q3 + iqr_multiplier * iqr
        
        # Identify outlier trials
        outlier_mask = (trial_means < lower_bound) | (trial_means > upper_bound)
        outlier_trials = trial_nums[outlier_mask]
        
        # Get condition information for outliers based on eventID
        outlier_conditions = {}
        for trial in outlier_trials:
            # Get the eventID for this trial
            event_id = unit_data.loc[unit_data['trlNum'] == trial,'eventID'].values[0]
            
            # Initialize counter if needed
            if event_id not in outlier_conditions:
                outlier_conditions[event_id] = 0
            
            outlier_conditions[event_id] += 1
        
        # Update valid trials mask
        for trial in outlier_trials:
            unit_outlier_mask = (df['UniqueLabel'] == unit) & (df['trlNum'] == trial)
            valid_mask = valid_mask & ~unit_outlier_mask
        
        # Store outlier information
        outlier_info['unit_labels'].append(unit)
        outlier_info['outlier_trials'].append(outlier_trials)
        outlier_info['total_trials'].append(len(trial_nums))
        outlier_info['bounds'].append((lower_bound, upper_bound))
        outlier_info['outlier_values'].append(trial_means[outlier_mask])
        outlier_info['outlier_conditions'].append(outlier_conditions)
        
        if verbose:
            # Print detailed outlier information for this unit
            if len(outlier_trials) > 0:
                print(f"\nUnit {unit}: Removed {len(outlier_trials)} outliers ({len(outlier_trials)/len(trial_nums)*100:.1f}%)")
                
                # Find the longest event name for proper alignment
                max_event_length = max(len(event) for event in outlier_conditions.keys())
                
                # Sort by rate for better readability (optional)
                sorted_events = sorted(outlier_conditions.items(), 
                                       key=lambda x: x[1]/global_event_counts[x[0]], 
                                       reverse=True)
                
                for event, count in sorted_events:
                    tempRate = count/global_event_counts[event]*100
                    # Format with proper alignment
                    counts_str = f"{count}/{global_event_counts[event]}"
                    print(f"  {event:{max_event_length+3}} {counts_str:>10} trials ({tempRate:.1f}%)")
            
    # Apply the mask to get clean DataFrame
    df_clean = df[valid_mask].copy()
    
    # Count total outliers removed
    total_units_with_outliers = sum(1 for trials in outlier_info['outlier_trials'] if len(trials) > 0)
    total_outlier_trials = sum(len(trials) for trials in outlier_info['outlier_trials'])
    
    if verbose:
        print(f"Removed {total_outlier_trials} outlier trials from {total_units_with_outliers} units")
    
    return df_clean, outlier_info

# Function to run GLM/LME analysis on MMN data

def prepare_mmn_data_for_glm(DF_sdfs, deviant_contrasts='categories', time_window=None, 
                            lmeEqs=None,respVar = 'SpikeDensity', FRmin2 = None):
    """
    Prepare MMN data for GLM/LME analysis by adding appropriate contrast columns
    and optimizing memory usage.
    
    Parameters:
    -----------
    DF_sdfs : pandas.DataFrame
        DataFrame containing spike density function data
    deviant_contrasts : str
        Type of contrast to use: 'combined', 'categories', or 'individual'
    time_window : tuple or None
        Optional time window to filter data (start_time, end_time)
    lmeEqs : dict or None
        Dictionary of model equations to extract required variables
    optimize_memory : bool
        Whether to optimize memory usage by converting data types
    selRegion : str or None
        If provided, filter for only this brain region
        
    Returns:
    --------
    pandas.DataFrame
        Optimized DataFrame with only necessary columns for analysis
    """
    # Determine which columns are needed based on model equations
    required_cols = {'time', 'UniqueLabel', 'BrainRegion', f'{respVar}', 'eventID', 'trlNum', 'ID'}

        
    if lmeEqs:
        for eq in lmeEqs.values():
            if '~' in eq:
                rhs = eq.split('~')[1].strip()
                if rhs != '1':  # Skip intercept-only models
                    for term in rhs.replace('*', '+').replace(':', '+').split('+'):
                        term = term.strip()
                        if term.startswith('C(') and term.endswith(')'):
                            var_name = term[2:-1]
                            required_cols.add(var_name)
                        else:
                            required_cols.add(term)

    if FRmin2:
        mFRs2 = DF_sdfs.groupby('UniqueLabel')['SpikeDensity'].mean()       
        invalidfr2units = np.unique(mFRs2[mFRs2<=FRmin2].index.values)
    else:
        invalidfr2units = []

    # Create a minimal copy with only required index levels and columns
    if isinstance(DF_sdfs.index, pd.MultiIndex):
        # First, reset the entire index to columns
        DF_lme = DF_sdfs.reset_index()
        
        # Then keep only the columns we need
        existing_cols = set(DF_lme.columns)
        cols_to_keep = list(required_cols & existing_cols)
        DF_lme = DF_lme[cols_to_keep].copy()
    else:
        # Just select the columns we need
        existing_cols = set(DF_sdfs.columns)
        cols_to_keep = list(required_cols & existing_cols)
        DF_lme = DF_sdfs[cols_to_keep].copy()
    
    if (len(invalidfr2units)>1) & (FRmin2 is not None):
        DF_lme = DF_lme[~DF_lme['UniqueLabel'].isin(invalidfr2units)]
    # Filter by time window if specified
    if time_window is not None:
        time_mask = (DF_lme['time'] >= time_window[0]) & (DF_lme['time'] <= time_window[1])
        DF_lme = DF_lme.loc[time_mask, :]
        #models with standards dropped
    if deviant_contrasts == 'StdTime': #only stds
        DF_lme = DF_lme.loc[DF_lme['eventID'] == 'Std']  
                
        
    # Add contrast-specific columns only if they're needed
    # Only add variables that will actually be used in the models
    
    # Define categories and deviants we might need
    deviant_categories = {
        'Location': ['LocLeft', 'LocRight'],
        'Intensity': ['intensityDown', 'intensityUp'],
        'Frequency': ['Freq_450', 'Freq_550'],
        'Timing': ['Dur25', 'Gap']
    }
    all_deviants = ['Std', 'LocLeft', 'LocRight', 'intensityDown', 'intensityUp', 
                   'Freq_450', 'Freq_550', 'Dur25', 'Gap']
    
    # Add isDeviant flag if needed
    if 'isDeviant' in required_cols:
        DF_lme['isDeviant'] = DF_lme['eventID'] != 'Std'
    
    # Add category flags if needed
    for category, deviants in deviant_categories.items():
        if f'is{category}' in required_cols:
            DF_lme[f'is{category}'] = DF_lme['eventID'].isin(deviants)
    
    # Add individual deviant flags if needed
    for deviant in all_deviants:
        if f'is{deviant}' in required_cols:
            DF_lme[f'is{deviant}'] = DF_lme['eventID'] == deviant
    
    # For 'categories' contrast, create composite variables if needed
    if deviant_contrasts == 'categories' and 'DeviantCategory' in required_cols:
        DF_lme['DeviantCategory'] = 'Standard'
        for category in deviant_categories:
            mask = DF_lme['eventID'].isin(deviant_categories[category])
            DF_lme.loc[mask, 'DeviantCategory'] = category
    
    # For 'individual' contrast, create a single categorical variable if needed
    elif deviant_contrasts == 'individual' and 'DeviantType' in required_cols:
        DF_lme['DeviantType'] = DF_lme['eventID']
    
    return DF_lme


# =============================================================================
# NONPARAMETRIC STATISTICS HELPERS (formerly MMN_stathelp.py)
# =============================================================================

def _to_ms_int(t):
    t = np.asarray(t, dtype=float)
    if np.nanmax(np.abs(t)) <= 10.0:  # looks like seconds
        t = t * 1000.0
    return np.round(t).astype(int)

def _trials_by_time(df, sdf_col='SpikeDensity'):
    if df.empty:
        return None, None
    mat = df.pivot_table(index='trlNum', columns='time', values=sdf_col, aggfunc='mean')
    mat = mat.dropna(how='all')
    tvec = np.array(mat.columns)
    return mat.values, tvec

def _find_clusters(mask):
    out, on, start = [], False, 0
    for i, v in enumerate(mask):
        if v and not on:
            on, start = True, i
        elif not v and on:
            on = False; out.append((start, i-1))
    if on:
        out.append((start, len(mask)-1))
    return out

def _draw_segments(ax, segments, yloc='top', color='k', lw=3, pad_frac=0.02):
    if not segments:
        return
    ymin, ymax = ax.get_ylim()
    yrange = ymax - ymin
    y = ymax - pad_frac*yrange if yloc == 'top' else ymin + pad_frac*yrange
    for t0, t1 in segments:
        ax.plot([t0, t1], [y, y], linewidth=lw, color=color, solid_capstyle='butt', alpha=0.95, clip_on=False)


# --- stats engines ----

def cluster_permutation_1d(X_std, X_dev, n_perm=2000, alpha_form=0.10, min_len=3, seed=0):
    rng = np.random.default_rng(seed)
    Xs = np.asarray(X_std, float); Xd = np.asarray(X_dev, float)
    assert Xs.ndim==2 and Xd.ndim==2 and Xs.shape[1]==Xd.shape[1]
    nS, nT = Xs.shape
    with np.errstate(invalid='ignore', divide='ignore'):
        t_obs, p_obs = stats.ttest_ind(Xd, Xs, axis=0, equal_var=False, nan_policy='omit')
    t_abs_obs = np.abs(t_obs); t_abs_obs[~np.isfinite(t_abs_obs)] = 0.0

    X_all = np.vstack([Xs, Xd]); n_all = X_all.shape[0]
    null_abs_t = np.zeros((n_perm, nT), float)
    for i in range(n_perm):
        idx = rng.permutation(n_all)
        Xs_p = X_all[idx[:nS], :]; Xd_p = X_all[idx[nS:], :]
        with np.errstate(invalid='ignore', divide='ignore'):
            t_perm, _ = stats.ttest_ind(Xd_p, Xs_p, axis=0, equal_var=False, nan_policy='omit')
        tA = np.abs(t_perm); tA[~np.isfinite(tA)] = 0.0
        null_abs_t[i, :] = tA

    tcrit = np.percentile(null_abs_t.ravel(), 100*(1.0 - alpha_form))

    def _cluster_masses(t_abs, mask):
        spans = _find_clusters(mask)
        spans = [(s,e) for (s,e) in spans if (e - s + 1) >= min_len]
        masses = [np.nansum(t_abs[s:e+1]) for (s,e) in spans] if spans else []
        return spans, masses

    obs_mask = t_abs_obs >= tcrit
    obs_spans, obs_masses = _cluster_masses(t_abs_obs, obs_mask)

    null_max = np.zeros(n_perm, float)
    for i in range(n_perm):
        mask_i = null_abs_t[i, :] >= tcrit
        _, masses_i = _cluster_masses(null_abs_t[i, :], mask_i)
        null_max[i] = np.max(masses_i) if masses_i else 0.0

    sig_clusters = []
    if obs_spans:
        for (s,e), mass in zip(obs_spans, obs_masses):
            p_cl = (np.sum(null_max >= mass) + 1.0) / (n_perm + 1.0)
            if p_cl < 0.05:
                sig_clusters.append((s, e, p_cl))
    return sig_clusters, p_obs

def sliding_window_perm_raw(X_std, X_dev, time_ms, win_ms=50, step_ms=10, n_perm=2000, test_alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.asarray(time_ms, int)
    starts = np.arange(t.min(), t.max()-win_ms+1, step_ms)
    sig = []
    for s0 in starts:
        s1 = s0 + win_ms
        mask = (t >= s0) & (t < s1)
        if not np.any(mask):
            continue
        vS = np.nanmean(X_std[:, mask], axis=1)
        vD = np.nanmean(X_dev[:, mask], axis=1)
        obs = np.nanmean(vD) - np.nanmean(vS)
        allv = np.concatenate([vS, vD]); nS = len(vS)
        null = np.zeros(n_perm)
        for i in range(n_perm):
            idx = rng.permutation(allv.shape[0])
            null[i] = np.nanmean(allv[idx[nS:]]) - np.nanmean(allv[idx[:nS]])
        p = (np.sum(np.abs(null) >= np.abs(obs)) + 1.0) / (n_perm + 1.0)
        if p < test_alpha:
            sig.append((int(s0), int(s1)))
    return sig

def sliding_window_perm_fdr(X_std, X_dev, time_ms, win_ms=50, step_ms=10, n_perm=2000, test_alpha=0.05, fdr_alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.asarray(time_ms, int)
    starts = np.arange(t.min(), t.max()-win_ms+1, step_ms)
    windows, pvals = [], []
    for s0 in starts:
        s1 = s0 + win_ms
        mask = (t >= s0) & (t < s1)
        if not np.any(mask):
            continue
        vS = np.nanmean(X_std[:, mask], axis=1)
        vD = np.nanmean(X_dev[:, mask], axis=1)
        obs = np.nanmean(vD) - np.nanmean(vS)
        allv = np.concatenate([vS, vD]); nS = len(vS)
        null = np.zeros(n_perm)
        for i in range(n_perm):
            idx = rng.permutation(allv.shape[0])
            null[i] = np.nanmean(allv[idx[nS:]]) - np.nanmean(allv[idx[:nS]])
        p = (np.sum(np.abs(null) >= np.abs(obs)) + 1.0) / (n_perm + 1.0)
        pvals.append(p); windows.append((int(s0), int(s1)))
    if not pvals:
        return []
    reject, _, _, _ = multipletests(pvals, alpha=fdr_alpha, method='fdr_bh')
    return [w for w, r in zip(windows, reject) if r]


"""
FDR Correction Across Time AND Deviants

This module applies FDR correction to binomial tests across BOTH time bins
AND deviant types within each brain region. This is more stringent than
correcting within each deviant separately.

Correction levels:
- Within deviant: Corrects across time bins for each deviant separately (less conservative)
- Across all: Corrects across ALL time×deviant combinations within a region (more conservative)
"""


def apply_fdr_correction_across_time_and_deviants(
    df_segments: pd.DataFrame,
    regions: List[str],
    contrasts: List[str],
    time_bins: np.ndarray,
    expected_rate: float = 0.05,
    fdr_alpha: float = 0.05,
    fdr_method: str = 'fdr_bh',
    correction_level: str = 'across_all',
    region_unit_counts=None
) -> pd.DataFrame:
    """
    Apply FDR correction across time bins AND deviants.

    Parameters:
    -----------
    df_segments : pd.DataFrame
        Significance segments per unit
    regions : List[str]
        Brain regions to analyze
    contrasts : List[str]
        Deviant types to analyze
    time_bins : np.ndarray
        Time bin edges (in ms)
    expected_rate : float
        Expected proportion under null (default: 0.05)
    fdr_alpha : float
        FDR significance threshold (default: 0.05)
    fdr_method : str
        FDR method: 'fdr_bh' (Benjamini-Hochberg) or 'fdr_by' (Benjamini-Yekutieli)
    correction_level : str
        'within_deviant': FDR within each deviant (across time only)
        'across_all': FDR across all time×deviant combinations (more stringent)

    Returns:
    --------
    pd.DataFrame : Results with columns:
        - BrainRegion, Contrast, TimeBin_Start, TimeBin_End
        - N_total, N_responding, Proportion
        - P_uncorrected, P_fdr_corrected, Significant_FDR
    """
    results_list = []

    for region in regions:
        print(f"\n=== Processing {region} ===")
        print(f"  Correction level: {correction_level}")

        # Get all units in this region
        df_region = df_segments[df_segments['BrainRegion'] == region]
        if region_unit_counts is not None and region in region_unit_counts:
            n_total_units = region_unit_counts[region]
        else:
            # Fallback: count from df_segments (this underestimates!)
            all_units = df_region['Unit'].unique()
            n_total_units = len(all_units)
            print(f"WARNING: Using unit count from df_segments for {region}. "
                  f"This only includes units with significant responses!")

        if n_total_units == 0:
            print(f"  No units in {region}, skipping...")
            continue

        print(f"  Total units: {n_total_units}")

        # Collect all p-values for this region across all contrasts and time bins
        all_p_values = []
        all_metadata = []

        for contrast in contrasts:
            df_contrast = df_region[df_region['Contrast'] == contrast]
            n_bins = len(time_bins) - 1

            # Count responding units per time bin
            n_responding_array = np.zeros(n_bins, dtype=int)

            for t_idx in range(n_bins):
                t_start = time_bins[t_idx]
                t_end = time_bins[t_idx + 1]

                responding_units = set()
                for _, row in df_contrast.iterrows():
                    seg_start = row['SegStart']
                    seg_end = row['SegEnd']

                    # Check overlap
                    if not (seg_end < t_start or seg_start > t_end):
                        responding_units.add(row['Unit'])

                n_responding_array[t_idx] = len(responding_units)

            # Compute uncorrected binomial p-values
            p_uncorrected = np.array([
                binomtest(count, n_total_units, expected_rate, alternative='greater').pvalue
                for count in n_responding_array
            ])

            # Store p-values and metadata
            for t_idx in range(n_bins):
                t_start = time_bins[t_idx]
                t_end = time_bins[t_idx + 1]

                all_p_values.append(p_uncorrected[t_idx])
                all_metadata.append({
                    'BrainRegion': region,
                    'Contrast': contrast,
                    'TimeBin_Start': t_start,
                    'TimeBin_End': t_end,
                    'TimeBin_Center': (t_start + t_end) / 2,
                    'N_total': n_total_units,
                    'N_responding': n_responding_array[t_idx],
                    'Proportion': n_responding_array[t_idx] / n_total_units,
                    'P_uncorrected': p_uncorrected[t_idx],
                })

        # Apply FDR correction
        all_p_values = np.array(all_p_values)

        if correction_level == 'across_all':
            # Correct across ALL time×deviant combinations for this region
            print(f"  Correcting across {len(all_p_values)} tests (all time×deviant combinations)")
            _, p_fdr_corrected, _, _ = multipletests(
                all_p_values,
                alpha=fdr_alpha,
                method=fdr_method
            )

            # Add corrected p-values to metadata
            for i, metadata in enumerate(all_metadata):
                metadata['P_fdr_corrected'] = p_fdr_corrected[i]
                metadata['Significant_FDR'] = p_fdr_corrected[i] < fdr_alpha
                results_list.append(metadata)

        elif correction_level == 'within_deviant':
            # Correct within each deviant separately (across time only)
            print(f"  Correcting within each deviant separately")
            for contrast in contrasts:
                # Get indices for this contrast
                contrast_indices = [i for i, m in enumerate(all_metadata)
                                  if m['Contrast'] == contrast]
                contrast_pvals = all_p_values[contrast_indices]

                # Apply FDR correction
                _, p_fdr_corrected, _, _ = multipletests(
                    contrast_pvals,
                    alpha=fdr_alpha,
                    method=fdr_method
                )

                # Add to metadata
                for i, idx in enumerate(contrast_indices):
                    all_metadata[idx]['P_fdr_corrected'] = p_fdr_corrected[i]
                    all_metadata[idx]['Significant_FDR'] = p_fdr_corrected[i] < fdr_alpha

            results_list.extend(all_metadata)

    results_df = pd.DataFrame(results_list)

    # Print summary
    if not results_df.empty:
        print("\n" + "="*70)
        print("CORRECTION SUMMARY")
        print("="*70)
        for region in regions:
            df_region = results_df[results_df['BrainRegion'] == region]
            if df_region.empty:
                continue

            n_total_tests = len(df_region)
            n_sig_uncorr = (df_region['P_uncorrected'] < fdr_alpha).sum()
            n_sig_fdr = df_region['Significant_FDR'].sum()

            print(f"\n{region}:")
            print(f"  Total tests: {n_total_tests}")
            print(f"  Significant (uncorrected): {n_sig_uncorr} ({100*n_sig_uncorr/n_total_tests:.1f}%)")
            print(f"  Significant (FDR-corrected): {n_sig_fdr} ({100*n_sig_fdr/n_total_tests:.1f}%)")

    return results_df


def smooth_sdf(sdfdata, dt, window=0.025):
    """
    Smooth spike density function using moving average

    Parameters:
    -----------
    sdfdata : array-like
        The SDF data to smooth
    window : int
        Window length in seconds
    dt : float
        Time step (sampling interval) in seconds

    Returns:
    --------
    array-like
        Smoothed SDF data
    """
    # Convert window from s to samples
    window_samples = int(window / (dt))

    # Apply moving average using convolution
    kernel = np.ones(window_samples) / window_samples
    smoothed = np.convolve(sdfdata, kernel, mode='same')

    return smoothed


def unitFRHists(xDF, Nrows = 4, Ncols = 6, frVar = 'FR_total'):
    """unitFRHists(xDF, ncols = 3, nrows = 4, frVar = 'FR_total')
    Plot histogram of selected frVar for each unit in dataframe xDF
    """
    cMapDeep = sns.color_palette("deep")
    Nplotsperfig = Nrows * Ncols
    #FR histograms
    for ii, (groupI, dataI) in enumerate(xDF.groupby(['ID', 'UnitLabel'])):
        if ii % Nplotsperfig == 0:
            if ii > 0:
                plt.tight_layout()
                plt.show()
            fig, axs = plt.subplots(nrows=Nrows, ncols=Ncols, figsize=(15, 10))
            axs = axs.flatten()

        ax = axs[ii % Nplotsperfig]
        colorI = cMapDeep[0] if dataI['SU'].iloc[0] else cMapDeep[1]
        ax.axvline(dataI[frVar].mean(), color='r', linestyle='dashed', linewidth=1, label='Mean')
        ax.axvline(dataI[frVar].median(), color='g', linestyle='dashed', linewidth=1, label='Median')
        ax.hist(dataI[frVar], bins=100, alpha=0.7, color = colorI)
        ax.set_title(f'{groupI}\n{dataI[frVar].mean() :.2f} Hz')

        if ii % (Nplotsperfig-1) == 0:
            ax.legend(['Mean','Median'])
            ax.set_xlabel(frVar)