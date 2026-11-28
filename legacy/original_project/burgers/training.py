"""Shared flux pretraining, derivative checks, and solver-specific adaptation."""
import copy
import time

import numpy as np
import pandas as pd
import torch

from .solvers import SOLVER_NAMES
from .spatial import FluxNetwork


class NetworkTrainer:
    def __init__(self, config, spatial, solvers, data):
        self.config, self.spatial, self.solvers, self.data = config, spatial, solvers, data
        self.shared_model = None
        self.native_models = {}
        self.pretrain_history = None
        self.adaptation_history = None
        self.adaptation_cost = None
        self.pretrain_seconds = 0.0
        self.u_scale = torch.tensor(np.concatenate([c['u'].ravel() for c in data['train']]).std())

    def training_arrays(self, cases):
        """Construct interface targets at every eighth stored reference time."""
        s = self.spatial
        X, y = [], []
        for case in cases:
            u = torch.tensor(case['u'][::8])
            nu = torch.full((len(u),), case['nu'], dtype=torch.float64)
            coarse_flux = s.base_advective_flux(u)-case['nu']*(torch.roll(u, -1, -1)-u)/self.config.h
            X.append(s.features(u, nu).reshape(-1, 7))
            y.append((torch.tensor(case['flux'][::8])-coarse_flux).reshape(-1, 1))
        return torch.cat(X), torch.cat(y)

    def pretrain(self):
        """Fit normalization and a spatial model without a time solver."""
        c, s = self.config, self.spatial
        Xtrain, ytrain = self.training_arrays(self.data['train'])
        Xval, yval = self.training_arrays(self.data['validation'])
        x_mean, x_scale = Xtrain.mean(0), Xtrain.std(0).clamp_min(1e-8)
        y_mean, y_scale = ytrain.mean(), ytrain.std().clamp_min(1e-8)
        s.set_normalization(x_mean, x_scale, y_mean, y_scale)
        self.Ztrain, Zval = (Xtrain-x_mean)/x_scale, (Xval-x_mean)/x_scale
        self.Ytrain, Yval = (ytrain-y_mean)/y_scale, (yval-y_mean)/y_scale
        start = time.perf_counter()
        model = FluxNetwork()
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        generator = torch.Generator().manual_seed(c.seed)
        history, best_val, best_state, best_epoch = [], np.inf, None, None
        for epoch in range(1, c.pretrain_epochs+1):
            order = torch.randperm(len(self.Ztrain), generator=generator)
            model.train()
            for ids in order.split(c.pretrain_batch_size):
                optimizer.zero_grad()
                loss = ((model(self.Ztrain[ids])-self.Ytrain[ids])**2).mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                train_loss = ((model(self.Ztrain)-self.Ytrain)**2).mean().item()
                val_loss = ((model(Zval)-Yval)**2).mean().item()
            history.append({'epoch': epoch, 'training loss': train_loss, 'validation loss': val_loss})
            if val_loss < best_val:
                best_val, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        model.load_state_dict(best_state)
        model.eval()
        self.pretrain_seconds = time.perf_counter()-start
        self.shared_model = model
        self.pretrain_history = pd.DataFrame(history)
        self.best_epoch, self.best_val = best_epoch, best_val
        self.example_counts = (len(Xtrain), len(Xval))
        return model

    def short_rollout(self, u, nu, dt, name, model):
        for _ in range(round(self.config.window/dt)):
            u = self.solvers[name].step(u, nu, dt, model, differentiable=True)
        return u

    def adaptation_validation(self, name, model):
        """Same physical start/end windows for all solvers; never use test data."""
        errors = []
        with torch.no_grad():
            for case in self.data['validation']:
                for j in (0, 80, 160):
                    u = torch.tensor(case['u'][j:j+1])
                    nu = torch.tensor([case['nu']], dtype=torch.float64)
                    k = j+self.config.window_index
                    target = torch.tensor(case['u'][k:k+1])
                    for dt in self.config.training_steps[name]:
                        prediction = self.short_rollout(u, nu, dt, name, model)
                        errors.append(((prediction-target)/self.u_scale).square().mean().item())
        return np.mean(errors)

    def audit_derivatives(self):
        """Compare the spatial Jacobian and each training gradient to finite differences."""
        c, s, data = self.config, self.spatial, self.data
        case = data['train'][0]
        u = torch.tensor(case['u'][10:11])
        nu = torch.tensor([case['nu']], dtype=torch.float64)
        direction = torch.sin(torch.arange(c.num_cells, dtype=torch.float64))[None]
        with torch.no_grad():
            _, jac = s.rate_and_jacobian(u, nu, self.shared_model)
            eps = 1e-6
            fd = (s.rate(u+eps*direction, nu, self.shared_model)
                  -s.rate(u-eps*direction, nu, self.shared_model))/(2*eps)
            analytic = (jac@direction.unsqueeze(-1)).squeeze(-1)
            jac_error = (torch.linalg.norm(fd-analytic)/torch.linalg.norm(fd)).item()
        if jac_error >= 1e-6:
            raise RuntimeError(f'Analytic Jacobian check failed: {jac_error:g}')

        rows = []
        for name in SOLVER_NAMES:
            model = copy.deepcopy(self.shared_model)
            model.zero_grad()
            dt = c.training_steps[name][0]
            u = torch.tensor(case['u'][40:41])
            nu = torch.tensor([case['nu']], dtype=torch.float64)
            target = torch.tensor(case['u'][40+c.window_index:41+c.window_index])
            loss = ((self.short_rollout(u, nu, dt, name, model)-target)/self.u_scale).square().mean()
            loss.backward()
            parameter = model.layers[4].weight
            entry = (0, 0)
            analytic = parameter.grad[entry].item()
            original = parameter[entry].item()
            values = []
            with torch.no_grad():
                for delta in (1e-5, -1e-5):
                    parameter[entry] = original+delta
                    value = ((self.short_rollout(u, nu, dt, name, model)-target)/self.u_scale).square().mean().item()
                    values.append(value)
                parameter[entry] = original
            finite_difference = (values[0]-values[1])/2e-5
            rel = abs(analytic-finite_difference)/max(abs(analytic), abs(finite_difference), 1e-10)
            rows.append({'solver': name, 'autograd': analytic, 'finite difference': finite_difference,
                         'relative difference': rel})
        gradient_audit = pd.DataFrame(rows)
        if gradient_audit['relative difference'].max() >= 1e-3:
            raise RuntimeError('Solver training gradient check failed.')
        return jac_error, gradient_audit

    def adapt(self):
        """Start each solver from the shared weights and use identical training batches."""
        c = self.config
        rng = np.random.default_rng(2718)
        batches = [(rng.integers(len(self.data['train']), size=c.adaptation_batch_size),
                    rng.integers(0, len(c.sample_times)-c.window_index, size=c.adaptation_batch_size))
                   for _ in range(c.adaptation_updates)]
        history, costs = [], []
        for name in SOLVER_NAMES:
            model = copy.deepcopy(self.shared_model)
            optimizer = torch.optim.Adam(model.parameters(), lr=.0004)
            start = time.perf_counter()
            best = self.adaptation_validation(name, model)
            initial_val = best
            best_state, best_update = copy.deepcopy(model.state_dict()), 0
            history.append({'solver': name, 'update': 0, 'validation loss': best})
            for update, (case_ids, starts) in enumerate(batches, 1):
                cases = [self.data['train'][j] for j in case_ids]
                u = torch.tensor(np.stack([case['u'][j] for case, j in zip(cases, starts)]))
                target = torch.tensor(np.stack([case['u'][j+c.window_index] for case, j in zip(cases, starts)]))
                nu = torch.tensor([case['nu'] for case in cases], dtype=torch.float64)
                dt = c.training_steps[name][(update-1) % len(c.training_steps[name])]
                optimizer.zero_grad()
                prediction = self.short_rollout(u, nu, dt, name, model)
                rollout_loss = ((prediction-target)/self.u_scale).square().mean()
                ids = (torch.arange(256)+update*256) % len(self.Ztrain)
                anchor_loss = ((model(self.Ztrain[ids])-self.Ytrain[ids])**2).mean()
                (rollout_loss+c.anchor_weight*anchor_loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if update % c.adaptation_check_interval == 0:
                    val = self.adaptation_validation(name, model)
                    history.append({'solver': name, 'update': update, 'validation loss': val})
                    if val < best:
                        best, best_state, best_update = val, copy.deepcopy(model.state_dict()), update
            model.load_state_dict(best_state)
            model.eval()
            self.native_models[name] = model
            costs.append({'solver': name, 'updates attempted': c.adaptation_updates,
                          'selected update': best_update, 'initial validation loss': initial_val,
                          'selected validation loss': best, 'seconds': time.perf_counter()-start})
        self.adaptation_history, self.adaptation_cost = pd.DataFrame(history), pd.DataFrame(costs)
        return self.native_models
