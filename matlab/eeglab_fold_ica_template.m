function [clean_train, clean_test, excluded_ic] = eeglab_fold_ica_template( ...
    train_eeg, train_eog, test_eeg, fs, n_pca, corr_thresh, max_exclude)
% EEGLAB_FOLD_ICA_TEMPLATE Generic fold-isolated zero-leakage Infomax ICA template.
%
% Fits Extended Infomax ICA (runica) STRICTLY on inner training trials and applies
% the frozen artifact subtraction matrix to held-out validation/test trials while
% preserving PCA residual dimensions.
%
% Inputs:
%   train_eeg   : [C x T x N_tr] bandpassed & CAR-referenced training EEG
%   train_eog   : [K x T x N_tr] synchronized training EOG channels
%   test_eeg    : [C x T x N_te] held-out EEG trials (never seen during ICA fit)
%   fs          : sampling rate in Hz (e.g., 250)
%   n_pca       : PCA subspace upper bound for runica (e.g., 20)
%   corr_thresh : |Pearson r| threshold against EOG (e.g., 0.35)
%   max_exclude : maximum number of EOG components to subtract (e.g., 3)
%
% Note: Requires EEGLAB on MATLAB path (runica). No private data is referenced.

[n_ch, n_t, n_tr] = size(train_eeg);
fit_2d = reshape(double(train_eeg), n_ch, n_t * n_tr);
eog_2d = reshape(double(train_eog), size(train_eog, 1), n_t * n_tr);

fit_mean = mean(fit_2d, 2);
fit_centered = fit_2d - fit_mean;

% Numerical rank guard before Extended Infomax ICA
ev = eig(cov(fit_centered'));
eff_rank = sum(ev > max(ev) * 1e-9);
n_comp = min([n_pca, eff_rank, n_ch]);

[weights, sphere] = runica(fit_centered, 'pca', n_comp, 'extended', 1, ...
    'lrate', 0.001, 'maxsteps', 512, 'stop', 1e-6, 'rndreset', 'off', 'interrupt', 'off');

unmixing = weights * sphere;          % [n_comp x C]
mixing   = pinv(unmixing);            % [C x n_comp]
sources  = unmixing * fit_centered;   % [n_comp x M]

% Score components against EOG channels strictly on training fold
max_r = zeros(n_comp, 1);
for i = 1:n_comp
    for j = 1:size(eog_2d, 1)
        r = abs(corr(sources(i, :)', eog_2d(j, :)'));
        if isfinite(r) && r > max_r(i)
            max_r(i) = r;
        end
    end
end

[~, order] = sort(max_r, 'descend');
candidates = order(max_r(order) >= corr_thresh);
excluded_ic = candidates(1:min(numel(candidates), max_exclude));

clean_train = subtract_ics(train_eeg, fit_mean, mixing, unmixing, excluded_ic);
clean_test  = subtract_ics(test_eeg,  fit_mean, mixing, unmixing, excluded_ic);
end

function out = subtract_ics(x3d, fit_mean, mixing, unmixing, excluded_ic)
if isempty(excluded_ic)
    out = x3d;
    return;
end
[c, t, n] = size(x3d);
x2d = reshape(double(x3d), c, t * n);
artifact = mixing(:, excluded_ic) * (unmixing(excluded_ic, :) * (x2d - fit_mean));
out = reshape(x2d - artifact, c, t, n);
end
