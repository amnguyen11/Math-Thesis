% OPINION_EVOLUTION  Visualize how political opinions evolve per identity.
% Shows: individual trajectories, group means
clear; clc; close all;

%% Parameters — pick a point in the "black space" (low polarization)
p.N = 200;
p.timesteps = 50000;
p.record_every = 25;
p.G_pol = 5;
p.G_reg = 5;
p.phi = 0.3;         % low phi -> learning-dominated -> black space
p.kbar = 0.7;
p.theta = 0.5;
p.beta = 5;
p.gamma = 1;
p.h = 0.8;
p.max_friends = 15;
p.kindness_dynamic = true;
p.alpha_grow = 0.1;
p.alpha_erode = 0.1;
p.epsilon_k = 0.1;
p.save_history = true;

%% Run
rng(42);
[metrics, hist] = run_simulation(p);

nframes = length(hist.cross_ratio);
taxis = (1:nframes) * p.record_every;

%% Reconstruct identities
first_pol = squeeze(hist.opinions(:, 1, 1));
id_pos = find(first_pol > 0);   % identity +1
id_neg = find(first_pol <= 0);  % identity -1

%% Extract political opinion trajectories (first political dimension as example)
dim = 1;  % which political dimension to plot
op_trace = squeeze(hist.opinions(:, dim, :));  % N x nframes

%% Also compute mean across ALL political dims per group
mean_pol_pos = zeros(1, nframes);
mean_pol_neg = zeros(1, nframes);
for f = 1:nframes
    ops_f = squeeze(hist.opinions(:, :, f));
    mean_pol_pos(f) = mean(mean(ops_f(id_pos, 1:p.G_pol), 2));
    mean_pol_neg(f) = mean(mean(ops_f(id_neg, 1:p.G_pol), 2));
end

%% ---- FIGURE 1: Individual trajectories + group means ----
figure('Color','w','Position',[50 50 1200 500]);

subplot(1,2,1);
% Plot individual traces (thin, transparent)
hold on;
for i = id_pos'
    plot(taxis, op_trace(i,:), '-', 'Color', [0.2 0.4 0.8 0.15], 'LineWidth', 0.5);
end
for i = id_neg'
    plot(taxis, op_trace(i,:), '-', 'Color', [0.8 0.2 0.2 0.15], 'LineWidth', 0.5);
end
% Group means (thick)
plot(taxis, mean(op_trace(id_pos,:), 1), 'b-', 'LineWidth', 3);
plot(taxis, mean(op_trace(id_neg,:), 1), 'r-', 'LineWidth', 3);
yline(0, 'k--', 'LineWidth', 1);
xlabel('Timestep'); ylabel(sprintf('Opinion dim %d', dim));
ylim([-1 1]); grid on;
title('Individual Trajectories (dim 1)');
legend('Identity +1 (individuals)', 'Identity -1 (individuals)', ...
       'Mean +1', 'Mean -1', 'Location', 'best');

subplot(1,2,2);
% Mean across ALL political dimensions
plot(taxis, mean_pol_pos, 'b-', 'LineWidth', 3); hold on;
plot(taxis, mean_pol_neg, 'r-', 'LineWidth', 3);
plot(taxis, hist.pol_dist, 'k--', 'LineWidth', 2);
yline(0, 'k:', 'LineWidth', 1);
xlabel('Timestep'); ylabel('Mean Political Opinion');
ylim([-1 1]); grid on;
title('Group Means (all pol dims) + Polarization Distance');
legend('Identity +1 mean', 'Identity -1 mean', 'Pol. distance', 'Location', 'best');

sgtitle(sprintf('Opinion Evolution ($\\phi=%.2f, \\bar{k}=%.2f, \\theta=%.2f$, $h=%.2f$)', ...
    p.phi, p.kbar, p.theta, p.h), 'Interpreter', 'latex');

