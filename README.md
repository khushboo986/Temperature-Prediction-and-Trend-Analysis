
%% TEMPERATURE PREDICTION AND TREND ANALYSIS
% Using Linear Regression and Newton's Interpolation
% Subject: Computational Techniques (MATLAB)
%
% Files needed in the same folder:
% linreg.m, newton_divdiff.m, newton_eval.m
clc; clear; close all;
%% 1. LOAD DATA ---------------------------------------------------------
% NASA POWER (MERRA-2) annual mean T2M, Gurugram (28.43 N, 77.05 E).
% To use your own data, just replace the numbers below
% (both arrays must have the same length).
x = [2010 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023]'; % years
y = [25.98 25.1 25.31 24.66 25.55 25.42 26.32 25.82 25.51 25.31 24.94 24.69 25.47 24.85]'; (deg C)
% avg temperature
n = numel(x);
fprintf('=== DATASET SUMMARY ===\n');
fprintf('Number of data points : %d\n', n);
fprintf('Mean temperature : %.3f C\n', mean(y));
fprintf('Maximum temperature : %.2f C (year %d)\n', max(y), x(y == max(y)));
fprintf('Minimum temperature : %.2f C (year %d)\n', min(y), x(y == min(y)));
fprintf('Standard deviation : %.3f C\n\n', std(y));
figure(1);
plot(x, y, 'bo-', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
grid on; xlabel('Year'); ylabel('Temperature (^\circ C)');
title('Raw Temperature Data');
%% 2. LINEAR REGRESSION -------------------------------------------------
[m, c, yfit, R2, RMSE] = linreg(x, y);
% Cross-check with MATLAB's built-in polyfit
p_builtin = polyfit(x, y, 1);
fprintf('=== LINEAR REGRESSION ===\n');
fprintf('Equation (manual) : T = %.5f * Year + (%.4f)\n', m, c);
fprintf('Slope/Intercept (polyfit): %.5f / %.4f\n', p_builtin(1), p_builtin(2));
fprintf('R-squared : %.4f\n', R2);
fprintf('RMSE : %.4f C\n', RMSE);
fprintf('Warming trend : %.4f C per year (%.3f C per decade)\n\n', m, 10 * m);
% Predict future years
x_future = (x(end) + 1 : x(end) + 5)';
y_future = m * x_future + c;
fprintf('Regression forecast:\n');
for k = 1:numel(x_future)
fprintf(' %d -> %.2f C\n', x_future(k), y_future(k));
end
fprintf('\n');
%% 3. NEWTON'S INTERPOLATION --------------------------------------------
% Shift x so that it starts at 0. This keeps the products (x - xi) small
% and avoids round-off problems with large values like 2010, 2011, ...
t = x - x(1);
[coef, table] = newton_divdiff(t, y);
fprintf('=== NEWTON DIVIDED-DIFFERENCE TABLE (first 5 columns) ===\n');
disp(table(:, 1:min(5, n)));
% 3a. Estimate a "missing" year using the remaining points
k_miss = 7; % index of the year to hide
idx = setdiff(1:n, k_miss);
[coef_m, ~] = newton_divdiff(t(idx), y(idx));
y_est_newton = newton_eval(t(idx), coef_m, t(k_miss));
fprintf('=== ESTIMATING A MISSING VALUE (year %d) ===\n', x(k_miss));
fprintf('Actual value : %.3f C\n', y(k_miss));
fprintf('Newton estimate : %.3f C (error %.3f)\n', y_est_newton, abs(y_est_newton - y(k_miss)));
[m2, c2] = linreg(x(idx), y(idx));
y_est_reg = m2 * x(k_miss) + c2;
fprintf('Regression estimate : %.3f C (error %.3f)\n\n', y_est_reg, abs(y_est_reg - y(k_miss)));
%% 4. LEAVE-ONE-OUT VALIDATION (interior points) -------------------------
% Three methods are compared:
% (a) Global Newton : one polynomial through ALL remaining points
% (b) Local Newton : cubic through the 4 NEAREST remaining points
% (c) Linear regression
npts = 4; % points used by local Newton
err_newton = zeros(n - 2, 1);
err_local = zeros(n - 2, 1);
err_reg = zeros(n - 2, 1);
years_loo = x(2:n-1);
for k = 2:(n - 1)
keep = setdiff(1:n, k);
% (a) global Newton
[cf, ~] = newton_divdiff(t(keep), y(keep));
pn = newton_eval(t(keep), cf, t(k));
% (b) local Newton: pick the npts nearest remaining points
[~, order] = sort(abs(t(keep) - t(k)));
near = sort(keep(order(1:npts)));
[cl, ~] = newton_divdiff(t(near), y(near));
pl = newton_eval(t(near), cl, t(k));
% (c) regression
[mk, ck] = linreg(x(keep), y(keep));
pr = mk * x(k) + ck;
err_newton(k - 1) = abs(pn - y(k));
err_local(k - 1) = abs(pl - y(k));
err_reg(k - 1) = abs(pr - y(k));
end
fprintf('=== LEAVE-ONE-OUT ERROR COMPARISON ===\n');
fprintf('%8s %14s %14s %14s\n', 'Year', 'Global Newton', 'Local Newton', 'Regression');
for k = 1:numel(years_loo)
fprintf('%8d %14.4f %14.4f %14.4f\n', years_loo(k), err_newton(k), err_local(k), err_reg(k));
end
fprintf('%8s %14.4f %14.4f %14.4f\n', 'MAE', mean(err_newton), mean(err_local), mean(err_reg));
fprintf('%8s %14.4f %14.4f %14.4f\n\n', 'Max', max(err_newton), max(err_local), max(err_reg));
%% 5. EXTRAPOLATION: WHY NEWTON IS RISKY OUTSIDE THE DATA (Runge effect) --
x_fine = linspace(x(1), x(end) + 3, 400)';
t_fine = x_fine - x(1);
y_newton_fine = newton_eval(t, coef, t_fine);
y_reg_fine = m * x_fine + c;
fprintf('=== EXTRAPOLATION TO %d ===\n', x(end) + 1);
fprintf('Regression : %.2f C\n', m * (x(end) + 1) + c);
fprintf('Newton : %.2f C <-- unreliable (high-degree polynomial)\n\n', ...
newton_eval(t, coef, x(end) + 1 - x(1)));
%% 6. PLOTS -------------------------------------------------------------
figure(2);
plot(x, y, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 6); hold on;
plot(x_fine, y_reg_fine, 'r-', 'LineWidth', 1.8);
plot(x_fine, y_newton_fine, 'b--', 'LineWidth', 1.5);
ylim([min(y) - 1, max(y) + 1]); % keep the plot readable if Newton blows up
grid on; xlabel('Year'); ylabel('Temperature (^\circ C)');
legend('Data', 'Linear regression', 'Newton interpolation', 'Location', 'northwest');
title('Regression vs Newton Interpolation (with extrapolation)');
figure(3);
plot(x, y, 'ko', 'MarkerFaceColor', 'k'); hold on;
plot(x, yfit, 'r-', 'LineWidth', 1.8);
plot([x x]', [y yfit]', 'Color', [0.6 0.6 0.6]); % residual lines
grid on; xlabel('Year'); ylabel('Temperature (^\circ C)');
legend('Data', 'Regression line', 'Residuals', 'Location', 'northwest');
title(sprintf('Linear Trend: %.4f C/year, R^2 = %.3f', m, R2));
figure(4);
bar(years_loo, [err_newton err_local err_reg]);
grid on; xlabel('Year left out'); ylabel('Absolute error (^\circ C)');
legend('Global Newton', 'Local Newton (4 pts)', 'Regression', 'Location', 'northwest');
title('Leave-One-Out Validation Error');
% Save figures for the report
for f = 1:4
saveas(figure(f), sprintf('fig%d.png', f));
end
%% 7. CONCLUSION (printed) ----------------------------------------------
fprintf('=== CONCLUSION ===\n');
fprintf('Trend: temperature changes by %.4f C/year (R^2 = %.3f).\n', m, R2);
fprintf('Leave-one-out MAE: Global Newton = %.4f, Local Newton = %.4f, Regression = %.4f\n', ...
mean(err_newton), mean(err_local), mean(err_reg));
fprintf('Global Newton passes through every point but oscillates wildly (Runge effect)\n');
fprintf('on noisy data, so it is poor for estimating or extrapolating.\n');
fprintf('Local Newton is good for filling gaps; regression is best for the long-term trend.\n');
function [m, c, yfit, R2, RMSE] = linreg(x, y)
% LINREG Simple linear regression y = m*x + c using least squares
% (normal equations, written out by hand - no polyfit).
%
6
% Inputs : x, y -> column vectors of equal length
% Outputs: m -> slope (change in temperature per unit x)
% c -> intercept
% yfit -> fitted values at x
% R2 -> coefficient of determination
% RMSE -> root mean square error
x = x(:); y = y(:);
n = numel(x);
Sx = sum(x);
Sy = sum(y);
Sxy = sum(x .* y);
Sxx = sum(x .^ 2);
% Normal equations:
% m*Sxx + c*Sx = Sxy
% m*Sx + c*n = Sy
m = (n * Sxy - Sx * Sy) / (n * Sxx - Sx ^ 2);
c = (Sy - m * Sx) / n;
yfit = m * x + c;
SSres = sum((y - yfit) .^ 2);
SStot = sum((y - mean(y)) .^ 2);
R2 = 1 - SSres / SStot;
RMSE = sqrt(SSres / n);
end
function [coef, table] = newton_divdiff(x, y)
% NEWTON_DIVDIFF Newton's divided-difference table.
%
% Inputs : x, y -> data points (x values must be distinct)
% Outputs: coef -> Newton coefficients (first row of the table)
% table -> full divided-difference table (n x n, upper-left filled)
%
% Column 1 of the table is y, column j+1 holds the j-th divided differences.
x = x(:); y = y(:);
n = numel(x);
table = zeros(n, n);
table(:, 1) = y;
for j = 2:n
for i = 1:(n - j + 1)
table(i, j) = (table(i + 1, j - 1) - table(i, j - 1)) / (x(i + j - 1) - x(i));
end
end
coef = table(1, :);
end
function p = newton_eval(x, coef, xq)
% NEWTON_EVAL Evaluate Newton's interpolating polynomial at the points xq.
%
% p(xq) = a0 + a1(xq-x0) + a2(xq-x0)(xq-x1) + ...
% Uses nested (Horner-like) form for efficiency and accuracy.
%
% Inputs : x -> nodes used to build the table
% coef -> coefficients from newton_divdiff
% xq -> query points (scalar or vector)
x = x(:);
n = numel(coef);
p = coef(n) * ones(size(xq));
for k = (n - 1):-1:1
p = coef(k) + (xq - x(k)) .* p;
end
end
