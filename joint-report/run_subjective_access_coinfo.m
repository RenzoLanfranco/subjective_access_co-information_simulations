%% run_subjective_access_coinfo.m
%
% SELF-CONTAINED SIMULATION
%
% Purpose
% -------
% Demonstrate that Subjective Access Co-information, CoI(K;A;C), can
% distinguish joint trial-level structures that are invisible to analyses
% of awareness (A) and confidence (C) considered separately.
%
% Design
% ------
% 1. Simulate a standard equal-variance SDT observer.
% 2. Generate 4-level awareness and confidence ratings from decision evidence.
% 3. Re-pair confidence ratings WITHIN each S x D cell, preserving exactly:
%       P(S,D,A) across all conditions
%       P(S,D,C) across all conditions
%    Thus all separate A-based and C-based analyses are identical by
%    construction across coupling conditions, including type-2 ROC and any
%    deterministic meta-d'/M-ratio analysis based on those same tables.
% 4. Manipulate only the joint A-C coupling using symmetric parameters:
%       +0.50 : positive coupling
%        0.00 : within-cell random pairing
%       -0.50 : negative coupling
% 5. Quantify I(K;A), I(K;C), I(K;A,C), and CoI(K;A;C).
% 6. Evaluate finite-sample recovery at realistic trial counts.
% 7. Repeat the large-N population simulation across 10 independent seeds.
% 8. Export a three-panel figure.
%
% No external toolbox is required.
%
% IMPORTANT
% ---------
% This is a proof-of-principle statistical simulation. It demonstrates the
% added information contained in the joint K-A-C distribution. It does not
% claim that the coupling conditions uniquely identify cognitive mechanisms.
%
% Outputs are written to:
%   simulation_symmetric/
%
% Main outputs:
%   population_summary_symmetric.csv
%   finite_sample_summary_symmetric.csv
%   order_recovery_symmetric.csv
%   population_robustness_symmetric.csv
%   population_robustness_summary_symmetric.csv
%   simulation_results_symmetric.mat
%   simulation_figure_symmetric.pdf
%   simulation_figure_symmetric.png

clear;
clc;
close all;

rng(20261115,'twister');

%% ========================================================================
% CONFIGURATION
% ========================================================================

cfg.dprime       = 1.5;

% Noise affecting subjective reports
cfg.sigmaA       = 0.50;
cfg.sigmaC       = 0.50;

% Rating scale
cfg.nRatings     = 4;

% Fixed rating criteria are calibrated on a large independent sample
cfg.nCalibration = 250000;

% Large-N approximation to population values
cfg.nPopulation  = 1000000;

% Symmetric coupling manipulation
cfg.couplingRho  = [0.50; 0.00; -0.50];

cfg.labels = [
    "Positive coupling"
    "Within-cell random pairing"
    "Negative coupling"
    ];

% Short labels used only in the figure
cfg.figureLabels = {
    'Positive'
    'Within-cell random'
    'Negative'
    };

% Finite-sample recovery
cfg.nTrials      = [200 400 800 1600];
cfg.nRep         = 1000;

% Large-N robustness check
cfg.nRobustSeeds = 10;
cfg.robustSeeds  = 91001 + (0:cfg.nRobustSeeds-1);

% Numerical tolerance for invariance checks
cfg.tol          = 1e-12;

% Output directory
cfg.outDir = fullfile(pwd,'simulation_symmetric');

if ~exist(cfg.outDir,'dir')
    mkdir(cfg.outDir);
end

%% ========================================================================
% CALIBRATE FIXED RATING CRITERIA
% ========================================================================

fprintf('\nCalibrating fixed rating criteria...\n');

[critA,critC] = calibrateCriteria(cfg);

fprintf('A criteria: %.3f  %.3f  %.3f\n',critA);
fprintf('C criteria: %.3f  %.3f  %.3f\n',critC);

%% ========================================================================
% LARGE-N POPULATION SIMULATION
% ========================================================================

fprintf('\n============================================================\n');
fprintf('LARGE-N POPULATION SIMULATION\n');
fprintf('============================================================\n');

base = simulateObserver(cfg.nPopulation,cfg,critA,critC);

nCond = numel(cfg.couplingRho);

% These tables define the separate analyses that must remain invariant.
baseSDA = countsSDR(base.S,base.D,base.A,cfg.nRatings);
baseSDC = countsSDR(base.S,base.D,base.C,cfg.nRatings);

popMetrics = [];

for c = 1:nCond

    Cnew = recoupleWithinSD( ...
        base.S,base.D,base.A,base.C,cfg.couplingRho(c));

    newSDA = countsSDR(base.S,base.D,base.A,cfg.nRatings);
    newSDC = countsSDR(base.S,base.D,Cnew,cfg.nRatings);

    assert(isequal(baseSDA,newSDA), ...
        'S-D-A contingency table changed unexpectedly.');

    assert(isequal(baseSDC,newSDC), ...
        'S-D-C contingency table changed during recoupling.');

    M = computeMetrics(base.S,base.D,base.K,base.A,Cnew);

    if c == 1
        popMetrics = repmat(M,nCond,1);
    end

    popMetrics(c,1) = M;
end

%% Verify exact invariance of all separate analyses

assert(rangeLocal([popMetrics.dprime]) < cfg.tol, ...
    'd'' differs across coupling conditions.');

assert(rangeLocal([popMetrics.IKA]) < cfg.tol, ...
    'I(K;A) differs across coupling conditions.');

assert(rangeLocal([popMetrics.IKC]) < cfg.tol, ...
    'I(K;C) differs across coupling conditions.');

assert(rangeLocal([popMetrics.aucA]) < cfg.tol, ...
    'Type-2 AUC for A differs across coupling conditions.');

assert(rangeLocal([popMetrics.aucC]) < cfg.tol, ...
    'Type-2 AUC for C differs across coupling conditions.');

%% Population summary

Population = table( ...
    cfg.labels, ...
    cfg.couplingRho, ...
    [popMetrics.accuracy]', ...
    [popMetrics.dprime]', ...
    [popMetrics.aucA]', ...
    [popMetrics.aucC]', ...
    [popMetrics.IKA]', ...
    [popMetrics.IKC]', ...
    [popMetrics.IKAC]', ...
    [popMetrics.CoI]', ...
    [popMetrics.CoI_MM]', ...
    'VariableNames',{ ...
        'Condition', ...
        'CouplingParameter', ...
        'Accuracy', ...
        'dPrime', ...
        'Type2AUC_A', ...
        'Type2AUC_C', ...
        'I_K_A', ...
        'I_K_C', ...
        'I_K_AC', ...
        'CoI_K_A_C', ...
        'CoI_K_A_C_MM'});

fprintf('\nPopulation results:\n');
disp(Population);

writetable(Population, ...
    fullfile(cfg.outDir,'population_summary_symmetric.csv'));

%% ========================================================================
% FINITE-SAMPLE SIMULATION
% ========================================================================

fprintf('\n============================================================\n');
fprintf('FINITE-SAMPLE SIMULATION\n');
fprintf('============================================================\n');

nN = numel(cfg.nTrials);

CoI_raw  = nan(cfg.nRep,nN,nCond);
CoI_MM   = nan(cfg.nRep,nN,nCond);

IKA_raw  = nan(cfg.nRep,nN,nCond);
IKC_raw  = nan(cfg.nRep,nN,nCond);
IKAC_raw = nan(cfg.nRep,nN,nCond);

AUC_A = nan(cfg.nRep,nN,nCond);
AUC_C = nan(cfg.nRep,nN,nCond);
DPRIME = nan(cfg.nRep,nN,nCond);

for ni = 1:nN

    N = cfg.nTrials(ni);

    fprintf('  N = %d trials...\n',N);

    for rep = 1:cfg.nRep

        dat = simulateObserver(N,cfg,critA,critC);

        originalSDA = countsSDR(dat.S,dat.D,dat.A,cfg.nRatings);
        originalSDC = countsSDR(dat.S,dat.D,dat.C,cfg.nRatings);

        for c = 1:nCond

            Cnew = recoupleWithinSD( ...
                dat.S,dat.D,dat.A,dat.C,cfg.couplingRho(c));

            testSDA = countsSDR(dat.S,dat.D,dat.A,cfg.nRatings);
            testSDC = countsSDR(dat.S,dat.D,Cnew,cfg.nRatings);

            assert(isequal(originalSDA,testSDA), ...
                'Finite-sample S-D-A table changed.');

            assert(isequal(originalSDC,testSDC), ...
                'Finite-sample S-D-C table changed.');

            M = computeMetrics(dat.S,dat.D,dat.K,dat.A,Cnew);

            CoI_raw(rep,ni,c)  = M.CoI;
            CoI_MM(rep,ni,c)   = M.CoI_MM;

            IKA_raw(rep,ni,c)  = M.IKA;
            IKC_raw(rep,ni,c)  = M.IKC;
            IKAC_raw(rep,ni,c) = M.IKAC;

            AUC_A(rep,ni,c)    = M.aucA;
            AUC_C(rep,ni,c)    = M.aucC;
            DPRIME(rep,ni,c)   = M.dprime;
        end

        % Exact separate-analysis invariance within each simulated dataset.
        assert(rangeLocal(squeeze(IKA_raw(rep,ni,:))) < cfg.tol);
        assert(rangeLocal(squeeze(IKC_raw(rep,ni,:))) < cfg.tol);
        assert(rangeLocal(squeeze(AUC_A(rep,ni,:))) < cfg.tol);
        assert(rangeLocal(squeeze(AUC_C(rep,ni,:))) < cfg.tol);
        assert(rangeLocal(squeeze(DPRIME(rep,ni,:))) < cfg.tol);
    end
end

%% ========================================================================
% FINITE-SAMPLE SUMMARY
% ========================================================================

nRows = nN*nCond;

Condition         = strings(nRows,1);
NTrials           = nan(nRows,1);
CouplingParameter = nan(nRows,1);
PopulationCoI     = nan(nRows,1);

MeanCoI        = nan(nRows,1);
MedianCoI      = nan(nRows,1);
CI025          = nan(nRows,1);
CI975          = nan(nRows,1);
Bias           = nan(nRows,1);

MeanCoI_MM     = nan(nRows,1);
MedianCoI_MM   = nan(nRows,1);
CI025_MM       = nan(nRows,1);
CI975_MM       = nan(nRows,1);
Bias_MM        = nan(nRows,1);

SignRecovery   = nan(nRows,1);
LeadingOrderBias = nan(nRows,1);

row = 0;

for ni = 1:nN

    N = cfg.nTrials(ni);

    % Leading-order plug-in co-information bias for fully occupied
    % K(2) x A(4) x C(4) support.
    theoreticalBias = ...
        -((2-1)*(4-1)*(4-1)) / (2*N*log(2));

    for c = 1:nCond

        row = row+1;

        xRaw = CoI_raw(:,ni,c);
        xMM  = CoI_MM(:,ni,c);

        qRaw = empiricalQuantile(xRaw,[0.025 0.50 0.975]);
        qMM  = empiricalQuantile(xMM,[0.025 0.50 0.975]);

        target = popMetrics(c).CoI;

        Condition(row)         = cfg.labels(c);
        NTrials(row)           = N;
        CouplingParameter(row) = cfg.couplingRho(c);
        PopulationCoI(row)     = target;

        MeanCoI(row)   = mean(xRaw);
        MedianCoI(row) = qRaw(2);
        CI025(row)     = qRaw(1);
        CI975(row)     = qRaw(3);
        Bias(row)      = mean(xRaw)-target;

        MeanCoI_MM(row)   = mean(xMM);
        MedianCoI_MM(row) = qMM(2);
        CI025_MM(row)     = qMM(1);
        CI975_MM(row)     = qMM(3);
        Bias_MM(row)      = mean(xMM)-target;

        if target > 0
            SignRecovery(row) = mean(xRaw > 0);
        elseif target < 0
            SignRecovery(row) = mean(xRaw < 0);
        else
            SignRecovery(row) = NaN;
        end

        LeadingOrderBias(row) = theoreticalBias;
    end
end

FiniteSample = table( ...
    Condition,NTrials,CouplingParameter,PopulationCoI, ...
    MeanCoI,MedianCoI,CI025,CI975,Bias, ...
    MeanCoI_MM,MedianCoI_MM,CI025_MM,CI975_MM,Bias_MM, ...
    SignRecovery,LeadingOrderBias);

fprintf('\nFinite-sample summary:\n');
disp(FiniteSample);

writetable(FiniteSample, ...
    fullfile(cfg.outDir,'finite_sample_summary_symmetric.csv'));

%% ========================================================================
% ORDER-RECOVERY SUMMARY
% ========================================================================

CorrectOrder_raw = nan(nN,1);
CorrectOrder_MM  = nan(nN,1);

for ni = 1:nN

    CorrectOrder_raw(ni) = mean( ...
        CoI_raw(:,ni,1) > CoI_raw(:,ni,2) & ...
        CoI_raw(:,ni,2) > CoI_raw(:,ni,3));

    CorrectOrder_MM(ni) = mean( ...
        CoI_MM(:,ni,1) > CoI_MM(:,ni,2) & ...
        CoI_MM(:,ni,2) > CoI_MM(:,ni,3));
end

Recovery = table( ...
    cfg.nTrials(:),CorrectOrder_raw,CorrectOrder_MM, ...
    'VariableNames',{ ...
        'NTrials', ...
        'P_CorrectOrdering_Raw', ...
        'P_CorrectOrdering_MM'});

fprintf('\nOrdering recovery:\n');
disp(Recovery);

writetable(Recovery, ...
    fullfile(cfg.outDir,'order_recovery_symmetric.csv'));

%% ========================================================================
% MULTI-SEED LARGE-N ROBUSTNESS CHECK
% ========================================================================

fprintf('\n============================================================\n');
fprintf('MULTI-SEED LARGE-N ROBUSTNESS CHECK\n');
fprintf('============================================================\n');

nSeeds = cfg.nRobustSeeds;
seedValues = cfg.robustSeeds;

robustCoI  = nan(nSeeds,nCond);
robustIKAC = nan(nSeeds,nCond);
robustIKA  = nan(nSeeds,nCond);
robustIKC  = nan(nSeeds,nCond);

for s = 1:nSeeds

    rng(seedValues(s),'twister');

    dat = simulateObserver(cfg.nPopulation,cfg,critA,critC);

    baseSDA_seed = countsSDR(dat.S,dat.D,dat.A,cfg.nRatings);
    baseSDC_seed = countsSDR(dat.S,dat.D,dat.C,cfg.nRatings);

    for c = 1:nCond

        Cnew = recoupleWithinSD( ...
            dat.S,dat.D,dat.A,dat.C,cfg.couplingRho(c));

        testSDA = countsSDR(dat.S,dat.D,dat.A,cfg.nRatings);
        testSDC = countsSDR(dat.S,dat.D,Cnew,cfg.nRatings);

        assert(isequal(baseSDA_seed,testSDA));
        assert(isequal(baseSDC_seed,testSDC));

        M = computeMetrics(dat.S,dat.D,dat.K,dat.A,Cnew);

        robustIKA(s,c)  = M.IKA;
        robustIKC(s,c)  = M.IKC;
        robustIKAC(s,c) = M.IKAC;
        robustCoI(s,c)  = M.CoI;
    end

    assert(rangeLocal(robustIKA(s,:)) < cfg.tol);
    assert(rangeLocal(robustIKC(s,:)) < cfg.tol);

    fprintf('Seed %d: CoI = [%+.5f  %+.5f  %+.5f] bits\n', ...
        seedValues(s), ...
        robustCoI(s,1),robustCoI(s,2),robustCoI(s,3));
end

%% Long-format robustness output

nRobustRows = nSeeds*nCond;

Seed = nan(nRobustRows,1);
RobustCondition = strings(nRobustRows,1);
RobustCouplingParameter = nan(nRobustRows,1);
Robust_I_K_A = nan(nRobustRows,1);
Robust_I_K_C = nan(nRobustRows,1);
Robust_I_K_AC = nan(nRobustRows,1);
Robust_CoI = nan(nRobustRows,1);

row = 0;

for s = 1:nSeeds
    for c = 1:nCond

        row = row+1;

        Seed(row) = seedValues(s);
        RobustCondition(row) = cfg.labels(c);
        RobustCouplingParameter(row) = cfg.couplingRho(c);
        Robust_I_K_A(row) = robustIKA(s,c);
        Robust_I_K_C(row) = robustIKC(s,c);
        Robust_I_K_AC(row) = robustIKAC(s,c);
        Robust_CoI(row) = robustCoI(s,c);
    end
end

Robustness = table( ...
    Seed,RobustCondition,RobustCouplingParameter, ...
    Robust_I_K_A,Robust_I_K_C,Robust_I_K_AC,Robust_CoI, ...
    'VariableNames',{ ...
        'Seed','Condition','CouplingParameter', ...
        'I_K_A','I_K_C','I_K_AC','CoI_K_A_C'});

writetable(Robustness, ...
    fullfile(cfg.outDir,'population_robustness_symmetric.csv'));

%% Robustness summary

MeanCoI = mean(robustCoI,1)';
SDCoI   = std(robustCoI,0,1)';
MinCoI  = min(robustCoI,[],1)';
MaxCoI  = max(robustCoI,[],1)';

MeanIKAC = mean(robustIKAC,1)';
SDIKAC   = std(robustIKAC,0,1)';

overallOrdering = mean( ...
    robustCoI(:,1) > robustCoI(:,2) & ...
    robustCoI(:,2) > robustCoI(:,3));

ProportionSeedsCorrectOrdering = ...
    repmat(overallOrdering,nCond,1);

RobustnessSummary = table( ...
    cfg.labels(:),cfg.couplingRho(:), ...
    MeanCoI,SDCoI,MinCoI,MaxCoI,MeanIKAC,SDIKAC, ...
    ProportionSeedsCorrectOrdering, ...
    'VariableNames',{ ...
        'Condition','CouplingParameter', ...
        'MeanCoI','SDCoI','MinCoI','MaxCoI', ...
        'MeanIKAC','SDIKAC', ...
        'ProportionSeedsCorrectOrdering'});

fprintf('\nRobustness summary:\n');
disp(RobustnessSummary);

writetable(RobustnessSummary, ...
    fullfile(cfg.outDir, ...
    'population_robustness_summary_symmetric.csv'));

%% ========================================================================
% FINAL FIGURE
% ========================================================================

fprintf('\nGenerating final figure...\n');

% Explicitly use a white journal-style appearance regardless of MATLAB theme.
fig = figure( ...
    'Color','w', ...
    'Position',[100 100 1550 560]);

t = tiledlayout(fig,1,3, ...
    'TileSpacing','compact', ...
    'Padding','compact');

shortLabels = cfg.figureLabels;
x = 1:nCond;

%% Panel A: separate vs joint information

ax1 = nexttile(t);
styleAxes(ax1);

Y = [ ...
    Population.I_K_A, ...
    Population.I_K_C, ...
    Population.I_K_AC];

b1 = bar(ax1,x,Y,'grouped');
hold(ax1,'on');

set(ax1, ...
    'XTick',x, ...
    'XTickLabel',shortLabels);

ylabel(ax1,'Mutual information (bits)','Color','k');

title(ax1, ...
    'A  Separate vs joint information', ...
    'FontWeight','bold','Color','k');

subtitle(ax1, ...
    'P(S,D,A) and P(S,D,C) preserved exactly', ...
    'Color','k');

leg1 = legend(ax1, ...
    {'I(K;A)','I(K;C)','I(K;A,C)'}, ...
    'Location','northwest', ...
    'Box','off');

set(leg1,'TextColor','k','Color','none');

text(ax1,0.98,0.98, ...
    sprintf(['d'' = %.3f\n' ...
             'AUC_A = %.3f\n' ...
             'AUC_C = %.3f'], ...
    Population.dPrime(1), ...
    Population.Type2AUC_A(1), ...
    Population.Type2AUC_C(1)), ...
    'Units','normalized', ...
    'HorizontalAlignment','right', ...
    'VerticalAlignment','top', ...
    'Color','k', ...
    'FontSize',9);

%% Panel B: Subjective Access Co-information

ax2 = nexttile(t);
styleAxes(ax2);

bar(ax2,x,Population.CoI_K_A_C,0.62);
hold(ax2,'on');

yline(ax2,0,'-', ...
    'Color',[0.35 0.35 0.35], ...
    'LineWidth',0.8);

set(ax2, ...
    'XTick',x, ...
    'XTickLabel',shortLabels);

ylabel(ax2,'CoI(K;A;C) (bits)','Color','k');

title(ax2, ...
    'B  Subjective Access Co-information', ...
    'FontWeight','bold','Color','k');

for i = 1:height(Population)

    y = Population.CoI_K_A_C(i);

    if y >= 0
        va = 'bottom';
        dy = 0.0015;
    else
        va = 'top';
        dy = -0.0015;
    end

    text(ax2,i,y+dy,sprintf('%+.3f',y), ...
        'HorizontalAlignment','center', ...
        'VerticalAlignment',va, ...
        'Color','k', ...
        'FontSize',9);
end

%% Panel C: finite-sample recovery of actual CoI values

ax3 = nexttile(t);
styleAxes(ax3);
hold(ax3,'on');

cols = lines(nCond);
Nvals = cfg.nTrials(:)';

for c = 1:nCond

    mu = nan(nN,1);
    lo = nan(nN,1);
    hi = nan(nN,1);

    for ni = 1:nN

        vals = CoI_MM(:,ni,c);

        mu(ni) = mean(vals);

        q = empiricalQuantile(vals,[0.025 0.975]);

        lo(ni) = q(1);
        hi(ni) = q(2);
    end

    errorbar(ax3, ...
        Nvals,mu, ...
        mu-lo,hi-mu, ...
        '-o', ...
        'LineWidth',1.5, ...
        'MarkerSize',5, ...
        'CapSize',6, ...
        'Color',cols(c,:), ...
        'MarkerFaceColor','w', ...
        'DisplayName',shortLabels{c});

    % Population target from large-N simulation
    yline(ax3,Population.CoI_K_A_C(c),'--', ...
        'LineWidth',1.0, ...
        'Color',cols(c,:), ...
        'HandleVisibility','off');
end

yline(ax3,0,'-', ...
    'LineWidth',0.7, ...
    'Color',[0.45 0.45 0.45], ...
    'HandleVisibility','off');

set(ax3, ...
    'XScale','log', ...
    'XTick',Nvals, ...
    'XTickLabel',string(Nvals));

xlabel(ax3,'Trials per observer','Color','k');
ylabel(ax3,'Estimated CoI(K;A;C) (bits)','Color','k');

title(ax3, ...
    'C  Finite-sample recovery', ...
    'FontWeight','bold','Color','k');

subtitle(ax3, ...
    'Miller-Madow estimate; dashed lines show population targets', ...
    'Color','k');

leg3 = legend(ax3, ...
    'Location','best', ...
    'Box','off');

set(leg3,'TextColor','k','Color','none');

%% Global title and footer

title(t, ...
    'Joint information distinguishes conditions that separate analyses do not', ...
    'FontWeight','bold', ...
    'FontSize',14, ...
    'Color','k');

annotation(fig,'textbox',[0.07 0.005 0.86 0.06], ...
    'String',[ ...
    'Panels A-B: population estimates from 10^6 simulated trials per condition.  ' ...
    'Panel C: means and central 95% Monte Carlo intervals across 1,000 repetitions.  ' ...
    'Because P(S,D,A) and P(S,D,C) are identical across conditions, separate type-2 ROC, meta-d'', and M-ratio analyses are also identical by construction.'], ...
    'EdgeColor','none', ...
    'HorizontalAlignment','center', ...
    'VerticalAlignment','middle', ...
    'Color','k', ...
    'FontSize',8.5);

drawnow;

exportgraphics(fig, ...
    fullfile(cfg.outDir,'simulation_figure_symmetric.pdf'), ...
    'ContentType','vector', ...
    'BackgroundColor','white');

exportgraphics(fig, ...
    fullfile(cfg.outDir,'simulation_figure_symmetric.png'), ...
    'Resolution',400, ...
    'BackgroundColor','white');

%% ========================================================================
% SAVE COMPLETE RESULTS
% ========================================================================

save( ...
    fullfile(cfg.outDir,'simulation_results_symmetric.mat'), ...
    'cfg', ...
    'critA', ...
    'critC', ...
    'Population', ...
    'FiniteSample', ...
    'Recovery', ...
    'Robustness', ...
    'RobustnessSummary', ...
    'CoI_raw', ...
    'CoI_MM', ...
    'IKA_raw', ...
    'IKC_raw', ...
    'IKAC_raw', ...
    'AUC_A', ...
    'AUC_C', ...
    'DPRIME', ...
    'popMetrics', ...
    'robustCoI', ...
    'robustIKAC');

fprintf('\n============================================================\n');
fprintf('SIMULATION COMPLETE\n');
fprintf('============================================================\n');
fprintf('Outputs saved to:\n%s\n\n',cfg.outDir);

%% ========================================================================
% LOCAL FUNCTIONS
% ========================================================================

function [critA,critC] = calibrateCriteria(cfg)

    N = cfg.nCalibration;

    S = 2*(rand(N,1)>0.5)-1;

    X = (cfg.dprime/2).*S + randn(N,1);

    ZA = abs(X) + cfg.sigmaA.*randn(N,1);
    ZC = abs(X) + cfg.sigmaC.*randn(N,1);

    probs = [0.25 0.50 0.75];

    critA = empiricalQuantile(ZA,probs);
    critC = empiricalQuantile(ZC,probs);
end

function dat = simulateObserver(N,cfg,critA,critC)

    S = 2*(rand(N,1)>0.5)-1;

    X = (cfg.dprime/2).*S + randn(N,1);

    D = ones(N,1);
    D(X<0) = -1;

    K = double(D==S);

    ZA = abs(X) + cfg.sigmaA.*randn(N,1);
    ZC = abs(X) + cfg.sigmaC.*randn(N,1);

    A = ordinalRating(ZA,critA);
    C = ordinalRating(ZC,critC);

    dat.S = S;
    dat.X = X;
    dat.D = D;
    dat.K = K;
    dat.A = A;
    dat.C = C;
end

function R = ordinalRating(Z,criteria)

    R = ones(size(Z));

    for k = 1:numel(criteria)
        R = R + (Z>criteria(k));
    end
end

function Cnew = recoupleWithinSD(S,D,A,C,rho)

    % Reassigns the EXISTING confidence ratings within each S x D cell.
    % Therefore P(S,D,C) is preserved exactly.
    % A is never altered, so P(S,D,A) is also preserved exactly.

    Cnew = C;

    stimulusValues = [-1 1];
    decisionValues = [-1 1];

    for si = 1:numel(stimulusValues)

        for di = 1:numel(decisionValues)

            idx = find( ...
                S==stimulusValues(si) & ...
                D==decisionValues(di));

            n = numel(idx);

            if n < 2
                continue;
            end

            a = double(A(idx));

            % Break ties only within A categories.
            aJitter = a + 1e-3.*randn(n,1);

            [~,orderA] = sort(aJitter,'ascend');

            ranksA = zeros(n,1);
            ranksA(orderA) = (1:n)';

            u = (ranksA-0.5)./n;

            zA = sqrt(2).*erfinv(2.*u-1);

            % Symmetric Gaussian-copula-like coupling variable.
            zCouple = ...
                rho.*zA + ...
                sqrt(max(0,1-rho^2)).*randn(n,1);

            [~,orderCouple] = sort(zCouple,'ascend');

            % Preserve the exact multiset of C ratings in this S x D cell.
            sortedC = sort(C(idx),'ascend');

            assignedC = zeros(n,1);
            assignedC(orderCouple) = sortedC;

            Cnew(idx) = assignedC;
        end
    end
end

function M = computeMetrics(S,D,K,A,C)

    M.accuracy = mean(K);

    M.dprime = estimateDprime(S,D);

    M.aucA = type2AUC(K,A);
    M.aucC = type2AUC(K,C);

    % Plug-in information estimates
    M.IKA  = mutualInformation(K,A,false);
    M.IKC  = mutualInformation(K,C,false);
    M.IKAC = mutualInformation(K,[A C],false);

    M.CoI = M.IKA + M.IKC - M.IKAC;

    % Miller-Madow first-order corrected estimates
    M.IKA_MM  = mutualInformation(K,A,true);
    M.IKC_MM  = mutualInformation(K,C,true);
    M.IKAC_MM = mutualInformation(K,[A C],true);

    M.CoI_MM = M.IKA_MM + M.IKC_MM - M.IKAC_MM;
end

function I = mutualInformation(X,Y,useMM)

    HX  = entropyDiscrete(X,useMM);
    HY  = entropyDiscrete(Y,useMM);
    HXY = entropyDiscrete([X Y],useMM);

    I = HX + HY - HXY;
end

function H = entropyDiscrete(X,useMM)

    if isvector(X)
        X = X(:);
    end

    [~,~,group] = unique(X,'rows');

    counts = accumarray(group,1);

    N = sum(counts);

    p = counts./N;

    H = -sum(p.*log2(p));

    if useMM

        nOccupied = numel(counts);

        H = H + ...
            (nOccupied-1) / ...
            (2*N*log(2));
    end
end

function auc = type2AUC(K,R)

    % Probability that a randomly selected correct trial receives a higher
    % rating than a randomly selected incorrect trial, with half credit
    % for ties.

    K = K(:);
    R = R(:);

    levels = unique(R);

    correctRatings   = R(K==1);
    incorrectRatings = R(K==0);

    if isempty(correctRatings) || isempty(incorrectRatings)
        auc = NaN;
        return;
    end

    pCorrect   = zeros(numel(levels),1);
    pIncorrect = zeros(numel(levels),1);

    for i = 1:numel(levels)

        pCorrect(i) = mean(correctRatings==levels(i));
        pIncorrect(i) = mean(incorrectRatings==levels(i));
    end

    auc = 0;

    for i = 1:numel(levels)

        for j = 1:numel(levels)

            if levels(i) > levels(j)

                auc = auc + ...
                    pCorrect(i)*pIncorrect(j);

            elseif levels(i) == levels(j)

                auc = auc + ...
                    0.5*pCorrect(i)*pIncorrect(j);
            end
        end
    end
end

function dp = estimateDprime(S,D)

    signalTrials = (S==1);
    noiseTrials  = (S==-1);

    nSignal = sum(signalTrials);
    nNoise  = sum(noiseTrials);

    hits = sum(D(signalTrials)==1);
    fas  = sum(D(noiseTrials)==1);

    % Log-linear correction
    hitRate = (hits+0.5)/(nSignal+1);
    faRate  = (fas+0.5)/(nNoise+1);

    zH = sqrt(2)*erfinv(2*hitRate-1);
    zF = sqrt(2)*erfinv(2*faRate-1);

    dp = zH-zF;
end

function counts = countsSDR(S,D,R,nRatings)

    counts = zeros(2,2,nRatings);

    sValues = [-1 1];
    dValues = [-1 1];

    for si = 1:2

        for di = 1:2

            for ri = 1:nRatings

                counts(si,di,ri) = sum( ...
                    S==sValues(si) & ...
                    D==dValues(di) & ...
                    R==ri);
            end
        end
    end
end

function q = empiricalQuantile(x,p)

    x = sort(x(:));

    n = numel(x);

    p = p(:)';

    pos = 1 + (n-1).*p;

    lower = floor(pos);
    upper = ceil(pos);

    weight = pos-lower;

    q = ...
        x(lower)'.*(1-weight) + ...
        x(upper)'.*weight;
end

function r = rangeLocal(x)

    x = x(:);

    r = max(x)-min(x);
end

function styleAxes(ax)

    set(ax, ...
        'Color','w', ...
        'XColor','k', ...
        'YColor','k', ...
        'Box','off', ...
        'TickDir','out', ...
        'FontSize',10, ...
        'LineWidth',0.8);

    grid(ax,'off');
end
