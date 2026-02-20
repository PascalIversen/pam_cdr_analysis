"""
Single plot: sensitivity rate per drug, sorted.
Reveals the step-function pattern: almost all drugs are at 0% or 100%.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    sensitive = pd.read_csv('cell_data/sensitivity_12571.csv')
    resistant = pd.read_csv('cell_data/resistant_7809.csv')

    sensitive['label'] = 1
    resistant['label'] = 0
    df = pd.concat([sensitive[['cell_lines', 'drug', 'label']],
                     resistant[['cell_lines', 'drug', 'label']]], ignore_index=True)

    drug_stats = df.groupby('drug').agg(
        n_samples=('label', 'count'),
        sensitivity_rate=('label', 'mean')
    ).reset_index()
    drug_stats = drug_stats.sort_values('sensitivity_rate').reset_index(drop=True)

    n_drugs = len(drug_stats)
    rates = drug_stats['sensitivity_rate'].values

    # Count key groups
    n_pure_0 = (rates == 0).sum()
    n_pure_1 = (rates == 1).sum()
    n_constant = n_pure_0 + n_pure_1
    n_mixed = n_drugs - n_constant

    fig, ax = plt.subplots(figsize=(12, 5))

    # Fill area under the curve
    x = np.arange(n_drugs)
    ax.fill_between(x, rates * 100, color='#3B82F6', alpha=0.3)
    ax.fill_between(x, rates * 100, 100, color='#EF4444', alpha=0.15)
    ax.plot(x, rates * 100, color='#1E40AF', linewidth=1.5)

    # Horizontal reference lines
    ax.axhline(0, color='#EF4444', linewidth=0.5, alpha=0.5)
    ax.axhline(100, color='#3B82F6', linewidth=0.5, alpha=0.5)
    ax.axhline(50, color='#999', linewidth=0.5, linestyle=':', alpha=0.5)

    # Vertical dividers at transitions
    ax.axvline(n_pure_0 - 0.5, color='#666', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.axvline(n_drugs - n_pure_1 - 0.5, color='#666', linewidth=0.8, linestyle='--', alpha=0.5)

    # Bracket annotations
    y_ann = -14
    ax.annotate('', xy=(0, y_ann), xytext=(n_pure_0 - 1, y_ann),
                arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=1.5),
                annotation_clip=False)
    ax.text(n_pure_0 / 2, y_ann - 4,
            f'0% sensitive\n{n_pure_0} drugs',
            ha='center', va='top', fontsize=9, fontweight='bold', color='#DC2626',
            clip_on=False)

    ax.annotate('', xy=(n_drugs - n_pure_1, y_ann), xytext=(n_drugs - 1, y_ann),
                arrowprops=dict(arrowstyle='<->', color='#1D4ED8', lw=1.5),
                annotation_clip=False)
    ax.text(n_drugs - n_pure_1 / 2, y_ann - 4,
            f'100% sensitive\n{n_pure_1} drugs',
            ha='center', va='top', fontsize=9, fontweight='bold', color='#1D4ED8',
            clip_on=False)

    ax.annotate('', xy=(n_pure_0, y_ann), xytext=(n_drugs - n_pure_1 - 1, y_ann),
                arrowprops=dict(arrowstyle='<->', color='#444', lw=1.5),
                annotation_clip=False)
    ax.text((n_pure_0 + n_drugs - n_pure_1) / 2, y_ann - 4,
            f'Variable response\n{n_mixed} drugs',
            ha='center', va='top', fontsize=9, fontweight='bold', color='#444',
            clip_on=False)

    ax.set_xlabel('Drugs (sorted by sensitivity rate)', fontsize=11, labelpad=35)
    ax.set_ylabel('Sensitivity rate (%)', fontsize=11)


    ax.set_xlim(-0.5, n_drugs - 0.5)
    ax.set_ylim(-35, 105)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    plt.tight_layout()
    plt.savefig('drug_sensitivity_rate.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.savefig('drug_sensitivity_rate.pdf', bbox_inches='tight', facecolor='white')
    print("Saved: drug_sensitivity_rate.png / .pdf")


if __name__ == "__main__":
    main()