"""Run the full comparison in the same order as the original notebook."""
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import torch
from threadpoolctl import threadpool_limits

from .reference import SpectralReference
from .solvers import BurgersSolver, SOLVER_NAMES
from .spatial import SpatialOperator
from .training import NetworkTrainer


class BurgersExperiment:
    def __init__(self, config, output_dir='burgers_results', make_plots=True):
        config.validate()
        self.config = config
        self.output_dir = Path(output_dir)
        self.make_plots = make_plots
        self.reference = SpectralReference(config)
        self.spatial = SpatialOperator(config)
        self.solvers = {name: BurgersSolver(name, self.spatial) for name in SOLVER_NAMES}
        self.tables = {}
        self.costs = {}

    @staticmethod
    def announce(message):
        print(message, flush=True)

    def get_model(self, solver, learning):
        if learning == 'none':
            return None
        if learning == 'shared':
            return self.trainer.shared_model
        if learning == 'native':
            return self.trainer.native_models[solver]
        raise ValueError(f'Unknown learning option: {learning}')

    def sweep(self, cases, split):
        rows = []
        for name in SOLVER_NAMES:
            for learning in ('none', 'native', 'shared'):
                model = self.get_model(name, learning)
                for case in cases:
                    for dt in self.config.dts:
                        result = self.solvers[name].simulate(case, dt, model)
                        result.pop('trajectory')
                        rows.append({'split': split, 'solver': name, 'learning': learning,
                                     'seed': case['seed'], 'nu': case['nu'], 'dt': dt, **result})
        return pd.DataFrame(rows)

    def select_schedules(self, validation):
        """Freeze fastest qualifying step on validation, before inspecting test runs."""
        rows = []
        for (name, learning, nu), group in validation.groupby(['solver', 'learning', 'nu'], sort=False):
            for target in self.config.targets:
                candidates = []
                for dt, runs in group.groupby('dt', sort=False):
                    if (runs['status'] == 'complete').all() and (runs['error'] <= target).all():
                        candidates.append((runs['seconds'].median(), dt))
                rows.append({'solver': name, 'learning': learning, 'nu': nu, 'target': target,
                             'dt': min(candidates)[1] if candidates else np.nan,
                             'validation qualified': bool(candidates)})
        return pd.DataFrame(rows)

    def matched_accuracy(self, schedules):
        """Evaluate frozen schedules; repeat timings for the primary target."""
        rows = []
        for _, schedule in schedules.iterrows():
            name, learning, nu, target, dt = [schedule[k] for k in ('solver', 'learning', 'nu', 'target', 'dt')]
            cases = [case for case in self.data['test'] if case['nu'] == nu]
            if pd.isna(dt):
                rows.append({'solver': name, 'learning': learning, 'nu': nu, 'target': target,
                             'dt': np.nan, 'passes': 0, 'cases': len(cases), 'median error': np.inf,
                             'worst error': np.inf, 'median seconds': np.inf,
                             'worst mass drift': np.nan, 'status': 'no validation schedule'})
                continue
            errors, times, drifts = [], [], []
            solver, model = self.solvers[name], self.get_model(name, learning)
            for case in cases:
                result = solver.simulate(case, dt, model)
                errors.append(result['error'])
                drifts.append(result['mass_drift'])
                if target == self.config.primary_target:
                    solver.simulate(case, dt, model)  # warm-up
                    repeats = [solver.simulate(case, dt, model)['seconds']
                               for _ in range(self.config.timing_repeats)]
                    times.append(float(np.median(repeats)))
                else:
                    times.append(result['seconds'])
            passes = int(np.sum(np.asarray(errors) <= target))
            rows.append({'solver': name, 'learning': learning, 'nu': nu, 'target': target,
                         'dt': dt, 'passes': passes, 'cases': len(cases),
                         'median error': np.median(errors), 'worst error': np.max(errors),
                         'median seconds': np.median(times), 'worst mass drift': np.max(drifts),
                         'status': 'all pass' if passes == len(cases) else 'test target missed'})
        return pd.DataFrame(rows)

    def stability_diagnostics(self):
        c, s = self.config, self.spatial
        rows = []
        for nu_value in c.viscosities:
            for name in SOLVER_NAMES:
                for learning in ('none', 'native'):
                    model = self.get_model(name, learning)
                    with torch.no_grad():
                        zero = torch.zeros(1, c.num_cells, dtype=torch.float64)
                        nu = torch.tensor([nu_value], dtype=torch.float64)
                        _, jr = s.rate_and_jacobian(zero, nu, model)
                        D, S = nu_value*s.diffusion_matrix, jr[0]-nu_value*s.diffusion_matrix
                        for dt in c.dts:
                            if name == 'Explicit':
                                G = s.eye+dt*jr[0]
                            elif name == 'Semi-implicit':
                                G = torch.linalg.solve(s.eye-dt*D, s.eye+dt*S)
                            else:
                                G = torch.linalg.solve(s.eye-dt*jr[0], s.eye)
                            P = s.eye-torch.ones(c.num_cells, c.num_cells, dtype=torch.float64)/c.num_cells
                            rho = torch.linalg.eigvals(P@G@P).abs().max().item()
                            rows.append({'nu': nu_value, 'solver': name, 'learning': learning,
                                         'dt': dt, 'linear amplification': rho})
        stress_rows = []
        stress_dts = (c.dts[0], c.dts[min(2, len(c.dts)-1)])
        for nu in c.viscosities:
            case = next(x for x in self.data['test'] if x['nu'] == nu)
            for name in SOLVER_NAMES:
                for learning in ('none', 'native'):
                    for dt in stress_dts:
                        result = self.solvers[name].simulate(case, dt, self.get_model(name, learning),
                                                             perturbation=1e-8)
                        stress_rows.append({'nu': nu, 'solver': name, 'learning': learning, 'dt': dt,
                                            'status': result['status'], 'error': result['error']})
        return pd.DataFrame(rows), pd.DataFrame(stress_rows)

    def classical_control(self):
        """MUSCL + semi-implicit, with the same validation-first selection."""
        c = self.config
        rows = []
        solver = self.solvers['Semi-implicit']
        for nu in c.viscosities:
            validation_cases = [x for x in self.data['validation'] if x['nu'] == nu]
            candidates = []
            for dt in c.dts:
                runs = [solver.simulate(case, dt, classical=True) for case in validation_cases]
                if all(r['status'] == 'complete' and r['error'] <= c.primary_target for r in runs):
                    candidates.append((np.median([r['seconds'] for r in runs]), dt))
            dt = min(candidates)[1] if candidates else np.nan
            cases = [x for x in self.data['test'] if x['nu'] == nu]
            if pd.isna(dt):
                rows.append({'nu': nu, 'method': 'MUSCL + semi-implicit', 'dt': dt,
                             'passes': 0, 'median error': np.inf, 'median runtime (ms)': np.inf})
                continue
            errors, times = [], []
            for case in cases:
                result = solver.simulate(case, dt, classical=True)
                errors.append(result['error'])
                solver.simulate(case, dt, classical=True)
                times.append(np.median([solver.simulate(case, dt, classical=True)['seconds']
                                        for _ in range(c.timing_repeats)]))
            rows.append({'nu': nu, 'method': 'MUSCL + semi-implicit', 'dt': dt,
                         'passes': int(np.sum(np.asarray(errors) <= c.primary_target)),
                         'median error': np.median(errors), 'median runtime (ms)': 1000*np.median(times)})
        return pd.DataFrame(rows)

    def break_even(self, matched):
        c = self.config
        primary = matched[(matched['target'] == c.primary_target) & (matched['learning'] != 'shared')]
        rows = []
        for nu in c.viscosities:
            learned = primary[(primary['nu'] == nu)&(primary['solver'] == 'Semi-implicit')
                              &(primary['learning'] == 'native')].iloc[0]
            for name, learning in (('Explicit', 'native'), ('Semi-implicit', 'none')):
                other = primary[(primary['nu'] == nu)&(primary['solver'] == name)
                                &(primary['learning'] == learning)].iloc[0]
                qualifies = learned['status'] == 'all pass' and other['status'] == 'all pass'
                saving = other['median seconds']-learned['median seconds'] if qualifies else np.nan
                adaptation_seconds = self.trainer.adaptation_cost.loc[
                    self.trainer.adaptation_cost['solver'] == 'Semi-implicit', 'seconds'].iloc[0]
                training = self.trainer.pretrain_seconds+adaptation_seconds
                rows.append({'nu': nu, 'comparison': f'learned semi-implicit vs {name} / {learning}',
                             'saving per trajectory (s)': saving,
                             'conservative break-even trajectories': np.ceil(training/saving) if saving > 0 else np.nan,
                             'interpretation': 'can amortize training' if saving > 0 else 'no measured amortization'})
        return pd.DataFrame(rows)

    def toy_check(self):
        """Reproduce the notebook's hand-solvable four-cell example."""
        u = np.array([1., 0., -1., 0.])
        h, nu, dt, speed = .25, .1, .02, self.config.rusanov_speed
        decay = speed/h+2*nu/h**2
        explicit = (1-dt*decay)*u
        semi = (1-dt*speed/h)/(1+2*nu*dt/h**2)*u
        implicit = u/(1+dt*decay)
        exact = np.exp(-decay*dt)*u
        eye = np.eye(4)
        D = nu*(np.roll(eye, 1, 1)-2*eye+np.roll(eye, -1, 1))/h**2
        def advection(x):
            right = np.roll(x, -1)
            flux = .25*(x*x+right*right)-.5*speed*(right-x)
            return -(flux-np.roll(flux, 1))/h
        assert np.allclose(explicit, u+dt*(advection(u)+D@u))
        assert np.allclose(semi, np.linalg.solve(eye-dt*D, u+dt*advection(u)))
        assert np.max(np.abs(implicit-u-dt*(advection(implicit)+D@implicit))) < 1e-12
        return pd.DataFrame({'method': ['Explicit', 'Semi-implicit', 'Implicit', 'exact semidiscrete'],
                             'first cell after one step': [v[0] for v in (explicit, semi, implicit, exact)],
                             'sum of four cells': [v.sum() for v in (explicit, semi, implicit, exact)]})

    def save_outputs(self):
        c, s = self.config, self.spatial
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for name, table in self.tables.items():
            table.to_csv(self.output_dir / f'{name}.csv', index=False)
        torch.save({'shared': self.trainer.shared_model.state_dict(),
                    'native': {name: model.state_dict() for name, model in self.trainer.native_models.items()},
                    'x_mean': s.x_mean, 'x_scale': s.x_scale, 'y_mean': s.y_mean, 'y_scale': s.y_scale,
                    'config': asdict(c)}, self.output_dir/'trained_networks.pt')
        metadata = {'config': asdict(c), 'python': platform.python_version(), 'numpy': np.__version__,
                    'scipy': scipy.__version__, 'pytorch': torch.__version__,
                    'reference_restriction_error': self.restriction_error,
                    'jacobian_relative_error': self.jacobian_error,
                    'pretrain_best_epoch': self.trainer.best_epoch,
                    'pretrain_best_validation_mse': self.trainer.best_val}
        (self.output_dir/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    def run(self):
        c = self.config
        # Match the notebook's CPU, precision, thread count, and random seeds.
        threadpool_limits(1)
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        np.random.seed(c.seed)
        torch.manual_seed(c.seed)
        self.announce('1/7 Generating Fourier reference trajectories...')
        self.data, seconds = self.reference.make_dataset()
        self.costs['reference dataset (all splits)'] = seconds
        self.announce('2/7 Checking reference refinement and conservative restriction...')
        refinement, self.restriction_error, seconds = self.reference.audit(self.data)
        self.costs['reference refinement audit'] = seconds
        self.tables['refinement'] = refinement
        self.announce(f'  maximum reference state error: {refinement["state error"].max():.3e}')
        self.announce('3/7 Training the shared spatial model...')
        self.trainer = NetworkTrainer(c, self.spatial, self.solvers, self.data)
        self.trainer.pretrain()
        self.costs['shared flux training'] = self.trainer.pretrain_seconds
        self.tables['pretraining_history'] = self.trainer.pretrain_history
        self.jacobian_error, self.tables['gradient_audit'] = self.trainer.audit_derivatives()
        self.tables['toy_step_check'] = self.toy_check()
        self.announce(f'  best epoch: {self.trainer.best_epoch}; Jacobian error: {self.jacobian_error:.3e}')
        self.announce('4/7 Adapting a separate model through each solver...')
        self.trainer.adapt()
        self.tables['adaptation_cost'] = self.trainer.adaptation_cost
        self.tables['adaptation_history'] = self.trainer.adaptation_history
        for _, row in self.trainer.adaptation_cost.iterrows():
            self.costs['native adaptation: '+row['solver']] = row['seconds']
        self.announce('5/7 Selecting time steps using validation profiles...')
        start = time.perf_counter()
        self.tables['validation'] = self.sweep(self.data['validation'], 'validation')
        self.costs['validation sweep (all controls)'] = time.perf_counter()-start
        self.tables['schedules'] = self.select_schedules(self.tables['validation'])
        self.announce('6/7 Running unseen test profiles and matched-accuracy timings...')
        start = time.perf_counter()
        self.tables['test'] = self.sweep(self.data['test'], 'test')
        self.costs['test sweep (all controls)'] = time.perf_counter()-start
        start = time.perf_counter()
        self.tables['matched_accuracy'] = self.matched_accuracy(self.tables['schedules'])
        self.costs['frozen schedule evaluation and timing'] = time.perf_counter()-start
        self.announce('7/7 Running stability and classical-scheme controls...')
        self.tables['stability'], self.tables['stress'] = self.stability_diagnostics()
        self.tables['classical_control'] = self.classical_control()
        self.tables['break_even'] = self.break_even(self.tables['matched_accuracy'])
        # Convenient views of the central comparison and shared-network control.
        control = self.tables['matched_accuracy']
        control = control[control['target'] == c.primary_target].copy()
        control['median runtime (ms)'] = 1000*control['median seconds']
        control = control.sort_values(['nu', 'solver', 'learning']).reset_index(drop=True)
        self.tables['shared_control_summary'] = control
        self.tables['primary_summary'] = control[control['learning'] != 'shared'].copy()
        small_step = self.tables['test'][self.tables['test']['dt'] == c.dts[-1]].pivot_table(
            index=['nu', 'solver'], columns='learning', values='error', aggfunc='median')
        self.tables['small_step_median_error_percent'] = (100*small_step).reset_index()
        self.tables['costs'] = pd.DataFrame([{'task': name, 'seconds': value} for name, value in self.costs.items()])
        self.tables['regime'] = pd.DataFrame([
            {'nu': nu, 'advection bound h/a': c.h/c.rusanov_speed,
             'diffusion bound h^2/(2 nu)': c.h**2/(2*nu),
             'ratio advective/diffusive bound': 2*nu/(c.rusanov_speed*c.h),
             'combined baseline FE bound': 1/(c.rusanov_speed/c.h+2*nu/c.h**2)}
            for nu in c.viscosities])
        self.save_outputs()
        if self.make_plots:
            from .plots import ExperimentPlots
            ExperimentPlots(self).save_all()
        primary = self.tables['matched_accuracy']
        primary = primary[(primary['target'] == c.primary_target)&(primary['learning'] != 'shared')]
        self.announce('\nPrimary-target test comparison:')
        self.announce(primary[['nu', 'solver', 'learning', 'dt', 'passes', 'cases',
                               'median error', 'median seconds', 'status']].to_string(index=False))
        self.announce(f'\nResults saved in: {self.output_dir.resolve()}')
        return self.tables
