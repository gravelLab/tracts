"""
Reproduces the results of the Appendix H "Comparative analysis of the admixture models".

Compare the expected tract counts, as a function of tract length, under the M, DF, DC and hybrid-pedigree (T_P=2) models
on autosomes and on the X chromosome. For T<=4, the Ancestral-Pedigree model (T_P=T) is added as a reference.

Usage: python3 model_comparison.py T [--replot]   (--replot redraws the figures from the saved counts)
Figures, counts and distances to the reference are written to output/T<T>/, next to this script.
"""

import os, sys, time, pickle

# One thread per process, since the panels are computed in parallel (must be set before importing numpy)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'

# Use the version of tracts in this repository
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))  # root of the tracts repository
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from tracts.phase_type import PhTMonoecious, PhTDioecious
from tracts.phase_type.hybrid_pedigree import hybrid_pedigree_distribution

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

T, mu, TP = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 0.1, 2
if T <= TP:
    sys.exit(f'T must be at least {TP + 1} for the model comparison.')
ref = T <= 4
out = os.path.join(HERE, 'output', f'T{T}')
migration_matrix = np.array([[0, 0]] + [[mu, 0]] * (T - 1) + [[0, 1]], float)
pops = {'migrant': 0, 'ancestral': 1}  # columns of the migration matrix
phis, rhos = [0, 0.5, 1], [(1, 3), (2, 2), (3, 1)]  # (rho_f, rho_m)

# Chromosome lengths, in Morgans (chromosome 2 for the autosomes)
Ls = {'autosome': 1.7928357829, 'X': 1.96}

# Curves of the figures. Model: (label, color, line width, drawing order)
style = {'PED': ('Ancestral-Pedigree (AP)', '#377eb8', 6, 0),
         'HDF': (r'Hybrid-DF ($T_P=2$)', '#a65628', 4, 3),
         'HDC': (r'Hybrid-DC ($T_P=2$)', '#f781bf', 2, 4),
         'DF': ('Dioecious-Fine (DF)', '#4daf4a', 4, 5),
         'DC': ('Dioecious-Coarse (DC)', '#ff7f00', 2, 6),
         'M': ('Monoecious (M)', '#984ea3', 1, 7)}


# ---------------------------------------------------------------------------
# Computation of the expected tract counts
# ---------------------------------------------------------------------------

def panel(key):
    """
    Compute the expected tract counts of all the models for one panel of the figures.

    key is (chromosome, population, row, phi), where row is the pair (rho_f, rho_m) for autosomes,
    and the sex of the individual for the X chromosome. Returns the key, the edges of the
    length bins and a dictionary with the expected number of tracts per bin under each model.
    """
    chrom, pop, row, phi = key
    X, male = chrom == 'X', chrom == 'X' and row == 'male'
    rf, rm = (1, 0) if X else row  # the X chromosome does not recombine in males
    L, p = Ls[chrom], pops[pop]

    # The last bin, immediately below L, only contains the tracts covering the whole chromosome
    bins = np.append(np.linspace(0, L, 500)[:-1], [np.nextafter(L, 0), L])

    # Female and male migration matrices. The founding generation is not sex-biased.
    f, m = 2 * migration_matrix * phi, 2 * migration_matrix * (1 - phi)
    f[-1] = m[-1] = migration_matrix[-1]

    out = {}

    # Monoecious model (autosomes only), with the sex-averaged recombination rate
    if not X:

        mod = PhTMonoecious(migration_matrix=migration_matrix,
                                       rho=(rf + rm) / 2)
        _, out['M'], _ = mod.tractlength_histogram_windowed(p, bins, L=L, density=False)

    # Dioecious-Fine and Dioecious-Coarse models
    for s in ('DF', 'DC'):

        mod = PhTDioecious(migration_matrix_f=f,
                           migration_matrix_m=m,
                           rho_f=rf,
                           rho_m=rm,
                           sex_model=s,
                           X_chromosome=X,
                           X_chromosome_male=male)
        
        _, out[s], _ = mod.tractlength_histogram_windowed(p, bins, L=L, density=False)

    # Hybrid-pedigree refinements of DF and DC, and Ancestral-Pedigree model (the refinement of DF with TP=T)
    for name, tp, s in (('HDF', TP, 'DF'), ('HDC', TP, 'DC')) + ((('PED', T, 'DF'),) if ref else ()):
        
        _, out[name] = hybrid_pedigree_distribution(mig_matrix_f=f,
                                                    mig_matrix_m=m,
                                                    L=L,
                                                    bingrid=bins,
                                                    whichpop=p,
                                                    TP=tp,
                                                    Dioecious_model=s,
                                                    rho_f=rf,
                                                    rho_m=rm,
                                                    X_chr=X,
                                                    X_chr_male=male,
                                                    density=False,
                                                    print_progress=False)
    return key, bins, out


# ---------------------------------------------------------------------------
# Comparison with the reference
# ---------------------------------------------------------------------------

def distance(counts, ref):
    """
    Half the L1 distance between expected counts, relative to the total expected count of the reference.
    """
    return 0.5 * np.sum(np.abs(counts - ref)) / np.sum(ref)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure(res, chrom, pop):
    """
    Draw and save the figure of a given chromosome and population.

    Columns are the values of phi. Rows are the ratios rho_f/rho_m for autosomes, and the sex of the individual
    for the X chromosome. Lines show the expected number of tracts per Morgan (counts divided by the bin width),
    and dots the expected number of tracts covering the whole chromosome (last bin).
    """
    rows = ['female', 'male'] if chrom == 'X' else rhos
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, (2.5 if chrom == 'X' else 2.05) * len(rows) + 0.6),
                             sharex=True, sharey='row', layout='constrained')
    
    for i, (a, row) in enumerate(zip(axes, rows)):
        for ax, phi in zip(a, phis):
            bins, d = res[chrom, pop, row, phi]
            x, width = (bins[1:] + bins[:-1]) / 2, np.diff(bins)
            for k, (lab, c, lw, z) in style.items():
                if k in d:  # some models are not computed for all figures
                    ax.plot(x[:-1], (d[k] / width)[:-1], color=c, lw=0.8 * lw, zorder=z, label=lab)
                    ax.plot(bins[-1], d[k][-1], 'o', color=c, ms=5, zorder=z)
            if i == 0:
                ax.set_title(r'$\phi=%g$' % phi, fontsize=18)
            ax.grid(True, ls='--', alpha=0.6)
            ax.tick_params(labelsize=15)
            ax.set_xticks([0, 0.5, 1, 1.5])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))

        # Row label, on the right of the last panel
        name = row if chrom == 'X' else r'$\rho_f/\rho_m=%s$' % {1: '1/3', 2: '1', 3: '3'}[row[0]]
        a[-1].yaxis.set_label_position('right')
        a[-1].set_ylabel(name, fontsize=17, rotation=270, labelpad=20)

    # Axis labels and legend shared by all the panels
    axes[-1, 1].set_xlabel('Tract length (Morgans)', fontsize=17)
    fig.supylabel('Expected tracts per Morgan', fontsize=17)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=3, fontsize=15, columnspacing=1.2, handlelength=1.6)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, f'{pop}_T{T}{"_X" if chrom == "X" else ""}.{ext}'), dpi=110, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(out, exist_ok=True)

    # Only redraw the figures, from the results of a previous run
    if '--replot' in sys.argv:
        res = pickle.load(open(os.path.join(out, 'counts.pkl'), 'rb'))
        for c in Ls:
            for p in pops:
                figure(res, c, p)
        sys.exit()

    # Compute all the panels in parallel, leaving two CPUs free, and save the results
    t = time.time()
    keys = [(c, p, r, phi) for c in Ls for p in pops
            for r in (['female', 'male'] if c == 'X' else rhos) for phi in phis]
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        res = {k: (x, d) for k, x, d in pool.imap_unordered(panel, keys, chunksize=1)}
    pickle.dump(res, open(os.path.join(out, 'counts.pkl'), 'wb'))
    
    # Distance of each model to the Ancestral-Pedigree reference, saved as a table
    if ref:
        lines = ['Relative L1 distance to Ancestral-Pedigree, in % of expected tracts',
                 '%-9s %-9s %-8s %4s ' % ('chrom', 'pop', 'row', 'phi') + ' '.join('%7s' % k for k in ('M', 'DF', 'HDF', 'DC', 'HDC'))]
        for k in keys:
            _, d = res[k]
            lines.append('%-9s %-9s %-8s %4g ' % (k[0], k[1], k[2], k[3]) + ' '.join(
                '%7.2f' % (100 * distance(d[m], d['PED'])) if m in d else '      -' for m in ('M', 'DF', 'HDF', 'DC', 'HDC')))
        open(os.path.join(out, 'distances.txt'), 'w').write('\n'.join(lines) + '\n')
        print('\n'.join(lines))

        # Number of cases in which the refinement is closer to the reference than the model it refines
        better = sum(distance(d['H' + m], d['PED']) < distance(d[m], d['PED']) for _, d in res.values() for m in ('DF', 'DC'))
        print('hybrid closer than its base model in %d of %d cases' % (better, 2 * len(res)))

        # Sanity check: all the dioecious models should predict the same total number of tracts
        print('total tracts, max spread among dioecious models: %.2g' % max(
            np.ptp([np.sum(d[m]) for m in ('DF', 'DC', 'HDF', 'HDC', 'PED')]) for _, d in res.values()))
    
    # Draw the figures
    for c in Ls:
        for p in pops:
            figure(res, c, p)
    print('%d panels in %.0f s' % (len(keys), time.time() - t))
