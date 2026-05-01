% BRIDGE_ANALYSIS  Decompose kindness trajectory into bridge-holders vs isolated.
% Rising mean kindness in a segregating population is driven by a selection effect on the shrinking set of cross-group-connected individuals.
clear; clc; close all;

%% Parameters — same as your single_run
p.N = 200;
p.timesteps = 30000;
p.record_every = 25;
p.G_pol = 5;
p.G_reg = 5;
p.phi = 0.8;
p.kbar = 0.6;
p.theta = 0.7;
p.beta = 5;
p.gamma = 1;
p.h = 0.8;
% p.tau_pol = 4;
p.max_friends = 15;
p.kindness_dynamic = true;
p.alpha_grow = 0.1;
p.alpha_erode = 0.1;
p.epsilon_k = 0.1;
p.save_history = true;

%% Run
rng(42);
[metrics, hist] = run_simulation(p);

%% Decompose kindness by bridge status at each frame
nframes = length(hist.cross_ratio);
taxis = (1:nframes) * p.record_every;

mean_k_bridge = zeros(1, nframes);   % mean kindness of bridge-holders
mean_k_isolated = zeros(1, nframes); % mean kindness of non-bridge individuals
n_bridge = zeros(1, nframes);        % count of bridge-holders
mean_k_all = zeros(1, nframes);      % overall mean

identities = zeros(1, p.N);
% Reconstruct identities from initial opinions (group +1 has positive political mean)
first_opinions = squeeze(hist.opinions(:, 1, 1)); % first political dim, first frame
identities(first_opinions > 0) = 1;
identities(first_opinions <= 0) = -1;

for f = 1:nframes
    Adj = hist.Adj{f};
    k = hist.kindness(:, f);
    
    % Identify bridge-holders: individuals with at least one cross-group neighbor
    is_bridge = false(p.N, 1);
    for i = 1:p.N
        nbrs = find(Adj(i,:));
        if any(identities(nbrs) ~= identities(i))
            is_bridge(i) = true;
        end
    end
    
    n_bridge(f) = sum(is_bridge);
    
    if sum(is_bridge) > 0
        mean_k_bridge(f) = mean(k(is_bridge));
    else
        mean_k_bridge(f) = NaN;
    end
    
    if sum(~is_bridge) > 0
        mean_k_isolated(f) = mean(k(~is_bridge));
    else
        mean_k_isolated(f) = NaN;
    end
    
    mean_k_all(f) = mean(k);
end

%% Plot 1: Decomposed kindness trajectories
figure('Color','w','Position',[100 100 1200 500]);

subplot(1,2,1);
plot(taxis, mean_k_all, 'k-', 'LineWidth', 2); hold on;
plot(taxis, mean_k_bridge, 'b-', 'LineWidth', 2);
plot(taxis, mean_k_isolated, 'r-', 'LineWidth', 2);
xlabel('Timestep'); ylabel('Mean Kindness');
legend('All', 'Bridge-holders', 'Disintegrater', 'Location', 'best');
title('Kindness by Cross-Group Contact Status');
ylim([0 1]); grid on;

subplot(1,2,2);
yyaxis left
plot(taxis, n_bridge, 'b-', 'LineWidth', 2);
ylabel('Number of Bridge-Holders');
ylim([0 p.N]);
yyaxis right
plot(taxis, hist.cross_ratio, '-', 'LineWidth', 2);
ylabel('Cross-Identity Edge Ratio');
ylim([0 0.5]);
xlabel('Timestep');
title('Bridge-Holders & Cross-Group Ties');
grid on;

sgtitle(sprintf('Kindness Against Homophily ($\\phi=%.2f, \\bar{k}=%.2f, h=%.2f$)', ...
    p.phi, p.kbar, p.h), 'Interpreter', 'latex');

%% Plot 2: Individual kindness scatter at three timepoints
figure('Color','w','Position',[100 100 1200 350]);

snap_frames = [1, round(nframes/2), nframes];
snap_labels = {'t = start', 't = middle', 't = end'};

for s = 1:3
    f = snap_frames(s);
    Adj = hist.Adj{f};
    k = hist.kindness(:, f);
    
    is_bridge = false(p.N, 1);
    for i = 1:p.N
        nbrs = find(Adj(i,:));
        if any(identities(nbrs) ~= identities(i))
            is_bridge(i) = true;
        end
    end
    
    subplot(1,3,s);
    scatter(find(~is_bridge), k(~is_bridge), 30, 'r', 'filled', 'MarkerFaceAlpha', 0.5); hold on;
    scatter(find(is_bridge), k(is_bridge), 30, 'b', 'filled', 'MarkerFaceAlpha', 0.7);
    yline(mean(k), 'k--', 'LineWidth', 1.5);
    xlabel('Individual'); ylabel('Kindness');
    ylim([0 1]);
    title(sprintf('%s (t=%d)\n%d bridge-holders', snap_labels{s}, taxis(f), sum(is_bridge)));
    if s == 1
        legend('Disintegrater', 'Bridge-holder', 'Pop. mean', 'Location', 'best');
    end
end

sgtitle(sprintf(['Individual Kindness Distribution Over Time ' ...
                 '(N=%d, T=%d, h=%.2f)'], ...
                 base.N, base.timesteps, base.h)', 'Interpreter', 'latex');


%% Print summary
fprintf('\n=== Selection Effect Summary ===\n');
fprintf('Start:  %d bridge-holders, mean_k_bridge=%.3f, mean_k_isolated=%.3f\n', ...
    n_bridge(1), mean_k_bridge(1), mean_k_isolated(1));
mid = round(nframes/2);
fprintf('Middle: %d bridge-holders, mean_k_bridge=%.3f, mean_k_isolated=%.3f\n', ...
    n_bridge(mid), mean_k_bridge(mid), mean_k_isolated(mid));
fprintf('End:    %d bridge-holders, mean_k_bridge=%.3f, mean_k_isolated=%.3f\n', ...
    n_bridge(end), mean_k_bridge(end), mean_k_isolated(end));
fprintf('Final cross-ratio: %.3f\n', metrics.cross_ratio);
fprintf('Final polarization: %.3f\n', metrics.pol_distance);
