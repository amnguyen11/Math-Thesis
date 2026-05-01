% THETA_DIAGNOSTIC  Compare two theta values side-by-side.
% Tracks: P_rewire for in/cross, candidate pool composition,
% and cross-ratio trajectory to explain the tolerance paradox.
clear; clc; close all;

%% Shared parameters
base.N = 100;
base.timesteps = 15000;
base.record_every = 25;
base.G_pol = 5;
base.G_reg = 5;
base.phi = 0.5;
base.kbar = 0.5;
base.beta = 5;
base.gamma = 1;
base.h = 0.5;
base.max_friends = 15;
base.kindness_dynamic = true;
base.alpha_grow = 0.1;
base.alpha_erode = 0.1;
base.epsilon_k = 0.1;
base.save_history = true;

theta_test = [0.2, 0.8];

figure('Color','w','Position',[50 50 1400 900]);

for ti = 1:2
    p = base;
    p.theta = theta_test(ti);
    
    rng(42);
    [metrics, hist] = run_simulation(p);
    
    nframes = length(hist.cross_ratio);
    taxis = (1:nframes) * p.record_every;
    
    % Reconstruct identities from first-frame political opinions
    first_pol = squeeze(hist.opinions(:, 1, 1));
    identities = ones(1, p.N);
    identities(first_pol <= 0) = -1;
    
    % ---- Compute per-frame diagnostics ----
    frac_cross_candidates = zeros(1, nframes);  % what % of FoF pool is cross-group
    mean_prewire_in = zeros(1, nframes);        % avg P_rewire for in-group pairs
    mean_prewire_cross = zeros(1, nframes);     % avg P_rewire for cross-group pairs
    in_group_churn = zeros(1, nframes);         % fraction of in-group edges that differ from prev frame
    
    for f = 1:nframes
        Adj = hist.Adj{f};
        k = hist.kindness(:, f);
        ops = squeeze(hist.opinions(:, :, f));
        
        cross_cand_count = 0;
        total_cand_count = 0;
        prewire_in_vals = [];
        prewire_cross_vals = [];
        
        for i_node = 1:p.N
            nbrs = find(Adj(i_node,:));
            if isempty(nbrs), continue; end
            
            % Sample P_rewire for each neighbor
            for jj = nbrs
                I_ij = (identities(i_node) == identities(jj));
                fk = (k(i_node) + k(jj)) / 2;
                diff_v = ops(jj,:) - ops(i_node,:);
                abs_d = abs(diff_v);
                if p.G_pol > 0
                    d_max_val = max(abs_d(1:p.G_pol)) / 2;
                else
                    d_max_val = max(abs_d) / 2;
                end
                d_bar_val = norm(diff_v) / (2 * sqrt(p.G_pol + p.G_reg));
                sig_val = 1 / (1 + exp(-p.beta * (d_max_val - p.theta)));
                phi_s = p.phi * sig_val;
                cp = (1 - phi_s) * sig_val * d_bar_val * (1 - I_ij) * (1 - fk);
                pr = phi_s + cp;
                
                if I_ij
                    prewire_in_vals(end+1) = pr;
                else
                    prewire_cross_vals(end+1) = pr;
                end
            end
        end
        
        if total_cand_count > 0
            frac_cross_candidates(f) = cross_cand_count / total_cand_count;
        end
        if ~isempty(prewire_in_vals)
            mean_prewire_in(f) = mean(prewire_in_vals);
        end
        if ~isempty(prewire_cross_vals)
            mean_prewire_cross(f) = mean(prewire_cross_vals);
        end
        
        % In-group churn: fraction of in-group edges changed from prev frame
        if f > 1
            Adj_prev = hist.Adj{f-1};
            in_edges_now = 0; 
            in_edges_changed = 0;
            for i_node = 1:p.N
                for j_node = i_node+1:p.N
                    if identities(i_node) == identities(j_node)
                        e_now = Adj(i_node, j_node);
                        e_prev = Adj_prev(i_node, j_node);
                        if e_now || e_prev
                            in_edges_now = in_edges_now + 1;
                            if e_now ~= e_prev
                                in_edges_changed = in_edges_changed + 1;
                            end
                        end
                    end
                end
            end
            if in_edges_now > 0
                in_group_churn(f) = in_edges_changed / in_edges_now;
            end
        end
    end
    
    % ---- Plot ----
    % Row 1: Cross-ratio trajectory
    subplot(4, 2, ti);
    plot(taxis, hist.cross_ratio, 'LineWidth', 2);
    ylabel('Cross-group ratio');
    ylim([0 0.5]); grid on;
    title(sprintf('$\\theta = %.1f$', theta_test(ti)), 'Interpreter', 'latex', 'FontSize', 14);
    
    % Row 2: P_rewire for in-group vs cross-group
    subplot(4, 2, 2 + ti);
    plot(taxis, mean_prewire_in, 'b-', 'LineWidth', 1.5); hold on;
    plot(taxis, mean_prewire_cross, 'r-', 'LineWidth', 1.5);
    legend('In-group', 'Cross-group', 'Location', 'best');
    ylabel('Mean P_{rewire}');
    ylim([0 1]); grid on;
    
    % Row 3: In-group churn
    subplot(4, 2, 4 + ti);
    plot(taxis, in_group_churn, 'Color', [0.8 0.4 0], 'LineWidth', 1.5);
    ylabel('In-group churn rate');
    xlabel('Timestep');
    ylim([0 0.5]); grid on;
end

sgtitle('Tolerance Diagnostic', 'FontSize', 12);
