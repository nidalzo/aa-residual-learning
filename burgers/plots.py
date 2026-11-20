"""Save the notebook's main diagnostic and result figures as PNG files."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np

from .solvers import SOLVER_NAMES


class ExperimentPlots:
    COLORS = {'Explicit': '#2976af', 'Semi-implicit': '#dc7a22', 'Implicit': '#8253a5'}

    def __init__(self, experiment):
        self.experiment = experiment
        self.config = experiment.config
        self.folder = Path(experiment.output_dir)/'figures'
        self.folder.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({'figure.dpi': 120, 'font.size': 10,
                             'axes.spines.top': False, 'axes.spines.right': False})

    def save(self, fig, name):
        fig.savefig(self.folder/f'{name}.png', dpi=160, bbox_inches='tight')
        plt.close(fig)

    def restriction_diagram(self):
        c = self.config
        fig, axes = plt.subplots(3, 1, figsize=(11, 5.4), gridspec_kw={'height_ratios': [1, 1, 1.2]})
        colors = ['#c4e6ed', '#ffe3a6', '#d9cdf3']
        values = [1.2, .8, .2, -.2, -.8, -1.2, -.2, .2, .4, .6, .8, .2]
        for ax in axes:
            ax.set_xlim(-.2, 12.2)
            ax.set_ylim(-.5, 1.5)
            ax.axis('off')
        for j, value in enumerate(values):
            axes[0].add_patch(Rectangle((j, 0), 1, .65, fc=colors[j//4], ec='white', lw=2))
            axes[0].text(j+.5, .32, f'{value:g}', ha='center', va='center', fontsize=10)
        axes[0].text(0, 1.05, 'Fine cell averages (illustration: q = 4)', weight='bold')
        for i in range(3):
            mean = np.mean(values[4*i:4*i+4])
            axes[1].add_patch(Rectangle((4*i, 0), 4, .65, fc=colors[i], ec='#46546b', lw=1.4))
            axes[1].text(4*i+2, .32, f'Coarse cell {i}: average = {mean:g}', ha='center', va='center')
            fig.add_artist(ConnectionPatch((4*i+2, -.1), (4*i+2, .85), 'data', 'data',
                                           axesA=axes[0], axesB=axes[1], arrowstyle='->',
                                           color='#46546b', lw=1.3))
        axes[2].text(.1, 1.15, r'$\bar u_0=(1.2+0.8+0.2-0.2)/4=0.5$', fontsize=12)
        axes[2].text(.1, .55, f'This run uses q = {c.reference_cells} / {c.num_cells} = '
                               f'{c.reference_cells//c.num_cells}.', fontsize=11)
        axes[2].text(.1, -.05, 'Average cell values inside a coarse cell; take flux at its boundary.', fontsize=11)
        fig.suptitle('Conservative restriction: several fine cells become one coarse cell', weight='bold')
        fig.tight_layout()
        self.save(fig, '01_conservative_restriction')

    def reference_plot(self):
        c, data = self.config, self.experiment.data
        example = next(case for case in data['test'] if case['nu'] == c.viscosities[0])
        fig, ax = plt.subplots(figsize=(8.2, 3.1))
        for j in (0, 64, 128, 256):
            if j >= len(c.sample_times):
                continue
            ax.plot((np.arange(c.num_cells)+.5)*c.h, example['u'][j], marker='.',
                    label=f't = {c.sample_times[j]:.2f}')
        ax.set(xlabel='x', ylabel='coarse cell average', title='One unseen reference trajectory after averaging')
        ax.legend(ncol=4)
        fig.tight_layout()
        self.save(fig, '02_reference_trajectory')

    def training_plots(self):
        hist = self.experiment.trainer.pretrain_history
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        ax.semilogy(hist['epoch'], hist['training loss'], label='training')
        ax.semilogy(hist['epoch'], hist['validation loss'], label='validation')
        ax.set(xlabel='epoch', ylabel='normalized flux MSE', title='Solver-independent flux training')
        ax.legend()
        fig.tight_layout()
        self.save(fig, '03_shared_training')

        costs = self.experiment.trainer.adaptation_cost
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        x = np.arange(len(SOLVER_NAMES))
        ax.bar(x-.18, costs['initial validation loss'], .36, label='before adaptation')
        ax.bar(x+.18, costs['selected validation loss'], .36, label='selected checkpoint')
        ax.set_xticks(x, SOLVER_NAMES)
        ax.set_yscale('log')
        ax.set(ylabel='normalized endpoint MSE', title='Each network adapts through its own solver')
        ax.legend()
        fig.tight_layout()
        self.save(fig, '04_solver_adaptation')

    def accuracy_plot(self):
        c, results = self.config, self.experiment.tables['test']
        fig, axes = plt.subplots(1, len(c.viscosities), figsize=(4.7*len(c.viscosities), 4.6), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, nu in zip(axes, c.viscosities):
            for name in SOLVER_NAMES:
                for learning, style in (('none', '--'), ('native', '-')):
                    group = results[(results['nu'] == nu)&(results['solver'] == name)&(results['learning'] == learning)]
                    agg = group.groupby('dt').agg(median=('error', 'median'),
                                                  failures=('status', lambda x: (x != 'complete').sum()))
                    finite = np.isfinite(agg['median'])
                    ax.loglog(agg.index[finite], agg['median'][finite], style+'o', color=self.COLORS[name], ms=4,
                              label=f'{name}, {"learned" if learning == "native" else "no learning"}')
                    failed = agg[agg['failures'] > 0]
                    ax.scatter(failed.index, np.full(len(failed), 2.), marker='x', s=45, color=self.COLORS[name])
            ax.axhline(c.primary_target, color='black', lw=.8, alpha=.5)
            ax.axvline(c.h**2/(2*nu), color='gray', lw=.9, linestyle=':', label='diffusion-only FE limit')
            ax.set(title=f'viscosity = {nu:g}', xlabel='time step')
            ax.grid(alpha=.15)
        axes[0].set_ylabel('relative space-time error')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, .82))
        self.save(fig, '05_test_accuracy_vs_step')

    def runtime_plot(self):
        c, matched = self.config, self.experiment.tables['matched_accuracy']
        primary = matched[(matched['target'] == c.primary_target)&(matched['learning'] != 'shared')]
        fig, axes = plt.subplots(1, len(c.viscosities), figsize=(4.5*len(c.viscosities), 3.4), squeeze=False)
        for ax, nu in zip(axes[0], c.viscosities):
            labels, heights, colors = [], [], []
            for _, row in primary[primary['nu'] == nu].iterrows():
                labels.append(row['solver'].replace('-implicit', '-impl.')+'\n'+row['learning'])
                heights.append(1000*row['median seconds'] if row['status'] == 'all pass' else np.nan)
                colors.append(self.COLORS[row['solver']])
            ax.bar(np.arange(len(heights)), heights, color=colors, alpha=.8)
            for i, value in enumerate(heights):
                if not np.isfinite(value):
                    ax.text(i, .05, 'not\nqualified', ha='center', va='bottom', rotation=90,
                            fontsize=8, transform=ax.get_xaxis_transform())
            ax.set_xticks(np.arange(len(labels)), labels, rotation=55, ha='right', fontsize=8)
            ax.set(title=f'viscosity = {nu:g}', ylabel='median runtime (ms)')
        fig.tight_layout()
        self.save(fig, '06_runtime_at_primary_target')

    def stability_plot(self):
        c, stability = self.config, self.experiment.tables['stability']
        fig, axes = plt.subplots(1, len(c.viscosities), figsize=(4.5*len(c.viscosities), 4), sharey=True, squeeze=False)
        for ax, nu in zip(axes[0], c.viscosities):
            for name in SOLVER_NAMES:
                for learning, style in (('none', '--'), ('native', '-')):
                    group = stability[(stability['nu'] == nu)&(stability['solver'] == name)
                                      &(stability['learning'] == learning)].sort_values('dt')
                    ax.semilogx(group['dt'], group['linear amplification'], style+'o', color=self.COLORS[name],
                                ms=3, label=f'{name}, {"learned" if learning == "native" else "no learning"}')
            ax.axhline(1, color='black', lw=.8)
            ax.set(title=f'viscosity = {nu:g}', xlabel='time step', ylim=(0, 4))
        axes[0][0].set_ylabel('mean-zero amplification factor')
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc='upper center', ncol=3, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, .82))
        self.save(fig, '07_linear_stability')

    def example_plot(self):
        e, c = self.experiment, self.config
        case = next(x for x in e.data['test'] if x['seed'] == c.profile_seeds['test'][0]
                    and x['nu'] == c.viscosities[-1])
        matched = e.tables['matched_accuracy']
        primary = matched[(matched['target'] == c.primary_target)&(matched['learning'] != 'shared')]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
        x = (np.arange(c.num_cells)+.5)*c.h
        axes[0].plot(x, case['u'][c.output_indices[-1]], 'k-', lw=2, label='averaged reference')
        for name in SOLVER_NAMES:
            for learning, style in (('none', '--'), ('native', '-')):
                row = primary[(primary['nu'] == case['nu'])&(primary['solver'] == name)
                              &(primary['learning'] == learning)].iloc[0]
                if not np.isfinite(row['dt']):
                    continue
                result = e.solvers[name].simulate(case, row['dt'], e.get_model(name, learning))
                if result['status'] != 'complete':
                    continue
                trajectory = result['trajectory']
                axes[0].plot(x, trajectory[-1], style, color=self.COLORS[name], label=f'{name}, {learning}')
                rms = np.sqrt(np.mean((trajectory-case['u'][c.output_indices])**2, axis=1))
                axes[1].plot(c.sample_times[c.output_indices], rms, style+'o', color=self.COLORS[name], ms=3)
        axes[0].set(xlabel='x', ylabel='cell average',
                    title=f'Final profile at t = {c.final_time:g}, viscosity = {case["nu"]:g}')
        axes[1].set(xlabel='time', ylabel='spatial RMSE', title='Error accumulated during the rollout')
        axes[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        self.save(fig, '08_unseen_example')

    def save_all(self):
        self.restriction_diagram()
        self.reference_plot()
        self.training_plots()
        self.accuracy_plot()
        self.runtime_plot()
        self.stability_plot()
        self.example_plot()
