% PHASE_DIAGRAM_THETA  Sweep (phi, kbar) at multiple theta values.
% Produces a row of phase diagrams showing how the critical curve
% k_bar_c(phi) shifts with rewiring tolerance theta.

clear; clc; close all;

%% Base parameters
base.N = 200;
base.timesteps = 50000;
base.record_every = 20;
base.G_pol = 5;
base.G_reg = 5;
base.beta = 5;
base.theta = 0.5;
base.gamma = 1;

base.h = 0.8;
% base.p_ = 0.15;

base.max_friends = 15;
base.kindness_dynamic = true;
base.alpha_grow = 0.1;
base.alpha_erode = 0.1;
base.epsilon_k = 0.1;
base.save_history = false;

%% Sweep grid
phi_vals  = 0:0.05:1.0;
kbar_vals = 0:0.05:1.0;
theta_vals = [0.2, 0.5, 0.8];   % low / medium / high tolerance
num_trials = 3;

[PHI, KBAR] = meshgrid(phi_vals, kbar_vals);
phi_flat = PHI(:); kbar_flat = KBAR(:);
ncombos = length(phi_flat);
ntheta = length(theta_vals);

% Storage: one grid per theta, per metric
all_cross = cell(1, ntheta);
all_pol   = cell(1, ntheta);
all_kind  = cell(1, ntheta);

%% Parallel pool
if isempty(gcp('nocreate')), parpool; end

tic;
for ti = 1:ntheta
    theta_current = theta_vals(ti);
    fprintf('--- Sweeping theta = %.2f (%d/%d) ---\n', theta_current, ti, ntheta);
    
    res_cross = zeros(ncombos, 1);
    res_pol   = zeros(ncombos, 1);
    res_kind  = zeros(ncombos, 1);
    
    parfor c = 1:ncombos
        p = base;
        p.phi = phi_flat(c);
        p.kbar = kbar_flat(c);
        p.theta = theta_current;
        
        tr_cross = zeros(1, num_trials);
        tr_pol   = zeros(1, num_trials);
        tr_kind  = zeros(1, num_trials);
        
        for tr = 1:num_trials
            m = run_simulation(p);
            % m = run_simulation_phi_par(p);
            % m = run_simulation_swn(p);
            % m = run_simulation_swn_single(p);
            tr_cross(tr) = m.cross_ratio;
            tr_pol(tr)   = m.pol_distance;
            tr_kind(tr)  = m.mean_kindness;
        end
        
        res_cross(c) = mean(tr_cross);
        res_pol(c)   = mean(tr_pol);
        res_kind(c)  = mean(tr_kind);
    end
    
    all_cross{ti} = reshape(res_cross, length(kbar_vals), length(phi_vals));
    all_pol{ti}   = reshape(res_pol,   length(kbar_vals), length(phi_vals));
    all_kind{ti}  = reshape(res_kind,  length(kbar_vals), length(phi_vals));
end
fprintf('All sweeps finished in %.1f s\n', toc);

%% Plot: rows = metrics, cols = theta values
figure('Color','w','Position',[50 50 1400 900]);

for ti = 1:ntheta
    % Row 1: cross-identity ratio
    subplot(3, ntheta, ti);
    imagesc(phi_vals, kbar_vals, all_cross{ti}); set(gca,'YDir','normal');
    colormap(gca, parula); colorbar;
    caxis([0 1]);
    xlabel('\phi'); ylabel('$\bar{k}$','Interpreter','latex');
    title(sprintf('Social Integration  ($\\theta=%.2f$)', theta_vals(ti)), 'Interpreter','latex');
    
    % Row 2: polarization distance
    subplot(3, ntheta, ntheta + ti);
    imagesc(phi_vals, kbar_vals, all_pol{ti}); set(gca,'YDir','normal');
    colormap(gca, hot); colorbar;
    caxis([0 max(cellfun(@(x) max(x(:)), all_pol))]);
    xlabel('\phi'); ylabel('$\bar{k}$','Interpreter','latex');
    title(sprintf('Political Opinion Polarization  ($\\theta=%.2f$)', theta_vals(ti)), 'Interpreter','latex');
    
    % Row 3: mean kindness
    subplot(3, ntheta, 2*ntheta + ti);
    imagesc(phi_vals, kbar_vals, all_kind{ti}); set(gca,'YDir','normal');
    colormap(gca, spring); colorbar;
    caxis([0 1]);
    xlabel('\phi'); ylabel('$\bar{k}$','Interpreter','latex');
    title(sprintf('Mean Kindness  ($\\theta=%.2f$)', theta_vals(ti)), 'Interpreter','latex');
end

sgtitle(sprintf(['Phase Diagrams across Tolerance $\\theta$   ' ...
                 '(N=%d, T=%d, h=%.2f)'], ...
                 base.N, base.timesteps, base.h), 'Interpreter','latex');

save('phase_results_theta.mat', 'all_cross', 'all_pol', 'all_kind', ...
     'phi_vals', 'kbar_vals', 'theta_vals', 'base');
fprintf('Saved to phase_results_theta.mat\n');
