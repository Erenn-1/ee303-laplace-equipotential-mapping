%% EE303 Project 6 - Concentric SQUARE electrodes, Laplace equation on a Cartesian grid
% MATLAB version of simulation/src/laplace_square.py + run_simulation_square.py
% Inner square: side 4 cm at 5 V. Outer frame: inner side 18 cm at 0 V (reference).
% Five-point finite differences, red-black SOR. All values are SIMULATION values, no experimental data.
%
% If your electrodes are not exactly centred, change INNER / OUTER: distances from the printed centre
% to the electrode edges, in the order [right top left bottom], in metres (multiples of H).
% Press Run. Outputs: results_matlab_square/*.csv, figures_matlab_square/*.png
% If ../results/square/comparison_points.csv (Python run) exists, the two are compared at the end.
clear; clc; close all;

%% Parameters
INNER = [0.02 0.02 0.02 0.02];
OUTER = [0.09 0.09 0.09 0.09];
V_INNER = 5.0;  V_OUTER = 0.0;
H = 0.0005;                        % grid step [m]
TOL = 1e-11;
R_EXACT = 0.2251246648;            % R/Rs for 4 cm / 18 cm (conformal map, laplace_square.py)

here = fileparts(mfilename('fullpath'));
outDir = fullfile(here, 'results_matlab_square');
figDir = fullfile(here, 'figures_matlab_square');
if ~exist(outDir, 'dir'), mkdir(outDir); end
if ~exist(figDir, 'dir'), mkdir(figDir); end

%% Solve
[x, y, V, it, res] = solve_square(INNER, OUTER, H, V_INNER, V_OUTER, TOL);
RRs = resistance_ratio(x, y, V, INNER, V_INNER, V_OUTER);
fprintf('iterations = %d, residual = %.2e\n', it, res);
fprintf('R/Rs = %.5f (exact for the nominal squares: %.5f)\n', RRs, R_EXACT);

%% 36 probe points: P01-P24 beside the axes, P25-P36 on the diagonals
px = zeros(36,1); py = zeros(36,1); n = 0;
for k = 0:3
    for d = [0.025 0.035 0.045 0.055 0.065 0.075]
        n = n + 1; [px(n), py(n)] = rot90pt(d, 0.005, k);
    end
end
for k = 0:3
    for d = [0.035 0.055 0.075]
        n = n + 1; [px(n), py(n)] = rot90pt(d, d, k);
    end
end
phi = interp2(x, y, V.', px, py, 'linear') / V_INNER;    % V(ix,iy) -> rows are y for interp2
f = fopen(fullfile(outDir, 'comparison_points.csv'), 'w');
fprintf(f, 'point_id,x_m,y_m,phi_matlab\n');
for n = 1:36, fprintf(f, 'P%02d,%.6f,%.6f,%.8f\n', n, px(n), py(n), phi(n)); end
fclose(f);

%% Grid refinement
hs = [0.002 0.001 0.0005];      % every step must fall on the electrode edges Rk = zeros(size(hs));
for k = 1:numel(hs)
    [xk, yk, Vk] = solve_square(INNER, OUTER, hs(k), V_INNER, V_OUTER, TOL);
    Rk(k) = resistance_ratio(xk, yk, Vk, INNER, V_INNER, V_OUTER);
end
order = log2(abs(Rk(1:end-1) - R_EXACT) ./ abs(Rk(2:end) - R_EXACT));
fprintf('observed order of R: %s (4/3 expected from the corners)\n', sprintf('%.2f ', order));

%% Figures
fig1 = figure('Color', 'w'); hold on;
imagesc(x*100, y*100, V.'); axis xy equal tight; colorbar;
contour(x*100, y*100, V.'/V_INNER, 0.1:0.1:0.9, 'w');
plot(px*100, py*100, 'k.', 'MarkerSize', 9);
xlabel('x (cm)'); ylabel('y (cm)'); title('V (volt), equipotentials 0.1 ... 0.9, 36 probe points');
print(fig1, fullfile(figDir, 'fig_equipotentials.png'), '-dpng', '-r200');

fig2 = figure('Color', 'w'); hold on; grid on;
s = linspace(0.02, 0.09, 141);
plot(s*100, interp2(x, y, V.', s, 0*s) / V_INNER, 'LineWidth', 1.5);
plot(s*100, interp2(x, y, V.', s, s) / V_INNER, '--', 'LineWidth', 1.5);
xlabel('x (cm)'); ylabel('\phi = V / V_{inner}'); legend('towards a side (y = 0)', 'towards a corner (y = x)');
print(fig2, fullfile(figDir, 'fig_profiles.png'), '-dpng', '-r200');

%% Comparison with the Python run
pyFile = fullfile(here, '..', 'results', 'square', 'comparison_points.csv');
if exist(pyFile, 'file')
    f = fopen(pyFile); head = strsplit(strtrim(fgetl(f)), ',');
    c = find(strcmp(head, 'phi_simulation')); e = find(strcmp(head, 'phi_exact')); d1 = 0; d2 = 0;
    for n = 1:36
        q = strsplit(strtrim(fgetl(f)), ',');
        d1 = max(d1, abs(phi(n) - str2double(q{c}))); d2 = max(d2, abs(phi(n) - str2double(q{e})));
    end
    fclose(f);
    fprintf('36 points: max |MATLAB - Python| = %.1e, max |MATLAB - exact| = %.1e\n', d1, d2);
end

%% ---- functions ----
function [a, b] = rot90pt(a, b, k)
    for i = 1:k, t = a; a = -b; b = t; end
end

function [x, y, V, it, res] = solve_square(in, out, h, vi, vo, tol)
    x = linspace(-out(3), out(1), round((out(1) + out(3)) / h) + 1);
    y = linspace(-out(4), out(2), round((out(2) + out(4)) / h) + 1);
    nx = numel(x); ny = numel(y); e = 1e-9;
    [Y, X] = meshgrid(y, x);
    metal = X >= -in(3)-e & X <= in(1)+e & Y >= -in(4)-e & Y <= in(2)+e;
    V = vo * ones(nx, ny); V(metal) = vi;
    fr = ~metal; fr([1 nx], :) = false; fr(:, [1 ny]) = false; fr = fr(2:nx-1, 2:ny-1);
    [J, I] = meshgrid(1:ny-2, 1:nx-2); red = fr & mod(I + J, 2) == 0; black = fr & ~red;
    w = 2 / (1 + sin(pi / (max(nx, ny) - 1))); vref = max(abs([vi vo])); res = inf; it = 0;
    i = 2:nx-1; j = 2:ny-1;
    while res > tol && it < 200000
        for c = 1:2
            if c == 1, m = red; else, m = black; end
            G = (V(i+1, j) + V(i-1, j) + V(i, j+1) + V(i, j-1)) / 4;
            C = V(i, j); C(m) = C(m) + w * (G(m) - C(m)); V(i, j) = C;
        end
        it = it + 1;
        if mod(it, 10) == 0
            G = (V(i+1, j) + V(i-1, j) + V(i, j+1) + V(i, j-1)) / 4; C = V(i, j);
            res = max(abs(G(fr) - C(fr))) / vref;
        end
    end
end

function r = resistance_ratio(x, y, V, in, vi, vo)
    % flux through all links that leave the inner electrode (square cells: weight 1)
    [Y, X] = meshgrid(y, x); e = 1e-9;
    m = X >= -in(3)-e & X <= in(1)+e & Y >= -in(4)-e & Y <= in(2)+e;
    q = 0;
    a = m(1:end-1, :) ~= m(2:end, :); D = abs(V(1:end-1, :) - V(2:end, :)); q = q + sum(D(a));
    a = m(:, 1:end-1) ~= m(:, 2:end); D = abs(V(:, 1:end-1) - V(:, 2:end)); q = q + sum(D(a));
    r = (vi - vo) / q;
end
