% RUN_SIMULATION FUNCTION
%
% OG model using h
%
% INPUT: params struct with fields
%   N, timesteps, record_every
%   G_pol, G_reg                   (political / regular opinion dims)
%   phi, kbar, theta, beta, gamma  (model parameters)
%   h                              (initial homophily)
%   kindness_dynamic               (true/false)
%   alpha_grow                     (kindness growth rate, default 0.05)
%   alpha_erode                    (kindness erosion rate, default 0.10)
%   epsilon_k                      (perceptibility threshold, default 0.1)
%   max_friends                    (degree cap)
%   save_history                   (true/false)
%
% OUTPUT:
%   metrics.cross_ratio  - final fraction of cross-identity edges
%   metrics.pol_distance - final between-group distance on political dims
%   metrics.mean_kindness
%   metrics.consensus_time (timestep when cross_ratio stabilizes, or NaN)

function [metrics, history] = run_simulation(params)
%% Unpack
N = params.N; 
T = params.timesteps; 
rec = params.record_every;
G_pol = params.G_pol; 
G_reg = params.G_reg; 
G = G_pol + G_reg;
phi = params.phi; 
kbar = params.kbar;
theta = params.theta; 
beta = params.beta; 
gamma_k = params.gamma;
h = params.h; 
max_friends = params.max_friends;
kin_dyn = params.kindness_dynamic;

% Kindness dynamics parameters with defaults
if isfield(params, 'alpha_grow')
    alpha_grow = params.alpha_grow;  
else
    alpha_grow = 0.05; 
end

if isfield(params, 'alpha_erode')
    alpha_erode = params.alpha_erode; 
else
    alpha_erode = 0.10; 
end

if isfield(params, 'epsilon_k')
    epsilon_k = params.epsilon_k;
else
    epsilon_k = 0.10; 
end

% % Political opinion rigidity (tau_pol > 1 means political opinions resist change)
% if isfield(params, 'tau_pol')
%     tau_pol = params.tau_pol;
% else
%     tau_pol = 2; 
% end

save_hist = params.save_history;

%% 1. Identities (balanced)
identities = [ones(1, floor(N/2)), -ones(1, N - floor(N/2))];
identities = identities(randperm(N));

%% 2. Kindness: Beta distribution with mean kbar
% Beta(a, b) with a/(a+b) = kbar; pick concentration = 4
conc = 4;
a_beta = max(0.1, kbar * conc);
b_beta = max(0.1, (1 - kbar) * conc);
kindness = betarnd(a_beta, b_beta, N, 1);

%% 3. Opinions
opinions = zeros(N, G);
sigma_pol = 0.3; sigma_reg = 0.6; 
for i = 1:N
    if identities(i) == 1, cent = 0.5; else, cent = -0.5; end
    g_pol = cent + sigma_pol * randn(1, G_pol);
    g_reg = 0 + sigma_reg * randn(1, G_reg);
    opinions(i, :) = max(-1, min(1, [g_pol, g_reg]));
end

%% 4. Network with homophily
p_base = max_friends / (N - 1);
Adj = zeros(N);
for i = 1:N
    for j = i+1:N
        if identities(i) == identities(j)
            p = p_base * (1 + h);
        else
            p = p_base * (1 - h);
        end
        if rand < min(1, p)
            Adj(i,j) = 1; Adj(j,i) = 1;
        end
    end
end
% Cap degree
for i = 1:N
    nb = find(Adj(i,:));
    if length(nb) > max_friends
        drop = nb(randperm(length(nb), length(nb)-max_friends));
        Adj(i, drop) = 0; Adj(drop, i) = 0;
    end
end

%% History
if save_hist
    nframes = floor(T/rec);
    history.Adj = cell(1, nframes);
    history.kindness = zeros(N, nframes);
    history.opinions = zeros(N, G, nframes);
    history.cross_ratio = zeros(1, nframes);
    history.pol_dist = zeros(1, nframes);
    frame = 1;
else
    history = [];
end

cross_trace = zeros(1, floor(T/rec));
trace_idx = 1;


% Event Counters
count_learn = 0;   % Occurrences of social learning
count_rewire = 0;  % Occurrences of network rewiring
count_nothing = 0; % Occurrences where no action was taken


%% 5. Main loop
for t = 1:T
    i = randi(N);
    nbrs = find(Adj(i,:));
    if isempty(nbrs), continue; end
    j = nbrs(randi(length(nbrs)));

    % Pair state
    I_ij = (identities(i) == identities(j));
    fk = (kindness(i) + kindness(j)) / 2;

    diff_vec = opinions(j,:) - opinions(i,:);
    abs_diff = abs(diff_vec);

    % Max political disagreement (normalized to [0,1])
    if G_pol > 0
        d_max = max(abs_diff(1:G_pol)) / 2;
    else
        d_max = max(abs_diff) / 2;
    end

    % Probabilities learning vs rewiring
    sig = 1 / (1 + exp(-beta * (d_max - theta)));
    d_bar = norm(diff_vec) / (2 * sqrt(G));
    phi_s = phi * sig;
    cross_penalty = (1 - phi_s) * sig * d_bar * (1 - I_ij) * (1 - fk);
    kind_factor_ln = I_ij + (1 - I_ij) * fk;

    P_rewire = phi_s + cross_penalty;
    P_learn  = (1 - phi) * kind_factor_ln;

    r = rand();

    if r < P_learn
        count_learn = count_learn + 1;

        % Opinion update with dimension-specific rigidity
        lambda = kind_factor_ln;
        valid = (abs_diff < 2);
        update = lambda * exp(-abs_diff.^2) .* diff_vec .* valid;
        opinions(i,:) = max(-1, min(1, opinions(i,:) + update));

        % Kindness Growth (directional & identity-blind)
        % The less-kind individual is pulled toward the more-kind one.
        % No update if |k_i - k_j| <= epsilon (perceptibility threshold).
        if kin_dyn %&& ~I_ij
            gap = kindness(j) - kindness(i);
            if gap > epsilon_k
                % i is less kind, pull i up toward j
                kindness(i) = kindness(i) + alpha_grow * (1 - kindness(i)) * gap;
                kindness(i) = max(0, min(1, kindness(i)));
            elseif -gap > epsilon_k
                % j is less kind, pull j up toward i
                kindness(j) = kindness(j) + alpha_grow * (1 - kindness(j)) * (-gap);
                kindness(j) = max(0, min(1, kindness(j)));
            end
        end

    elseif r < P_learn + P_rewire
        count_rewire = count_rewire + 1;
        % Severing tie
        Adj(i,j) = 0; Adj(j,i) = 0;

        % Kindness Erosion (cross-group only, both parties affected)
        if kin_dyn && ~I_ij
            kindness(i) = max(0, kindness(i) - alpha_erode * kindness(i) * (1 - kindness(j)));
            kindness(j) = max(0, kindness(j) - alpha_erode * kindness(j) * (1 - kindness(i)));
        end

        % Find candidates (friends-of-friends, not already connected, not self)
        my_friends = find(Adj(i,:));
        cand_mask = false(1, N);
        for f = my_friends
            ff = find(Adj(f,:));
            cand_mask(ff) = true;
        end
        cand_mask(i) = false;
        cand_mask(my_friends) = false;
        candidates = find(cand_mask);

        if ~isempty(candidates)
            % Kindness-weighted selection with exponent gamma
            w = kindness(candidates).^gamma_k;
            if sum(w) == 0, w = ones(size(w)); end
            w = w / sum(w);
            cdf = cumsum(w);
            idx = find(cdf >= rand(), 1, 'first');
            if isempty(idx), idx = length(candidates); end
            jp = candidates(idx);
        else
            strangers = setdiff(1:N, [i, my_friends]);
            if ~isempty(strangers)
                jp = strangers(randi(length(strangers)));
            else
                jp = [];
            end
        end

        if ~isempty(jp)
            % Respect degree cap
            if sum(Adj(i,:)) < max_friends && sum(Adj(jp,:)) < max_friends
                Adj(i,jp) = 1; Adj(jp,i) = 1;
            end
        end

    else
        count_nothing = count_nothing + 1;
    end

    % Record
    if mod(t, rec) == 0
        cr = compute_cross_ratio(Adj, identities);
        cross_trace(trace_idx) = cr;
        trace_idx = trace_idx + 1;

        if save_hist
            history.Adj{frame} = Adj;
            history.kindness(:, frame) = kindness;
            history.opinions(:, :, frame) = opinions;
            history.cross_ratio(frame) = cr;
            mean_b = mean(opinions(identities==1, 1:G_pol), 1);
            mean_r = mean(opinions(identities==-1, 1:G_pol), 1);
            history.pol_dist(frame) = norm(mean_b - mean_r) / (2 * sqrt(G_pol));
            frame = frame + 1;
        end
    end
end

if save_hist
    last = frame - 1;
    history.Adj = history.Adj(1:last);
    history.kindness = history.kindness(:, 1:last);
    history.opinions = history.opinions(:, :, 1:last);
    history.cross_ratio = history.cross_ratio(1:last);
    history.pol_dist = history.pol_dist(1:last);
end


% Count of each scenario
%fprintf('\n--- Simulation Summary ---\n');
%fprintf('Total Timesteps:  %d\n', params.timesteps);
%fprintf('Learning Events:  %d (%.2f%%)\n', count_learn, (count_learn/params.timesteps)*100);
%fprintf('Rewire Events:    %d (%.2f%%)\n', count_rewire, (count_rewire/params.timesteps)*100);
%fprintf('Nothing Happened: %d (%.2f%%)\n', count_nothing, (count_nothing/params.timesteps)*100);



%% Final metrics
metrics.cross_ratio = compute_cross_ratio(Adj, identities);

mean_b = mean(opinions(identities==1, 1:G_pol), 1);
mean_r = mean(opinions(identities==-1, 1:G_pol), 1);
metrics.pol_distance = norm(mean_b - mean_r) / (2 * sqrt(G_pol));

metrics.mean_kindness = mean(kindness);

% Consensus time: when cross_ratio changes by < 0.01 over 10 samples
metrics.consensus_time = NaN;
win = 10;
for s = win+1:length(cross_trace)
    if std(cross_trace(s-win:s)) < 0.01
        metrics.consensus_time = s * rec;
        break;
    end
end

end


function cr = compute_cross_ratio(Adj, identities)
total = 0; cross = 0;
N = size(Adj, 1);
for i = 1:N
    for j = i+1:N
        if Adj(i,j) == 1
            total = total + 1;
            if identities(i) ~= identities(j)
                cross = cross + 1;
            end
        end
    end
end
if total == 0, cr = 0; else, cr = cross / total; end
end
