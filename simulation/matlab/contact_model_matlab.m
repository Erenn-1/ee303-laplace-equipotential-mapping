%% EE303 Project 6 - contact-resistance model fitted to the measured map (MATLAB version of src/contact_model.py)
% Paper: Laplace's equation. Edge of a real electrode: phi = phi_metal + Lc * dphi/dn (n: metal -> paper), Lc = rc/Rs [cm].
% Unknowns: Lc on the 4 sides of the inner square and at the 4 corners of the frame.
% Algorithm (Levenberg-Marquardt): guess Lc -> solve the paper -> compare at 36 points -> correct Lc -> repeat.
% Input: experiment/raw_data/2026-12-29_trial2.csv (raw volts, never edited). No toolbox needed. Press Run.
clear; clc; close all;
TRIAL = 2;                                     % 1 or 2
H = 0.25;                                      % cell size [cm]; 2 and 9 cm must be multiples of H
here = fileparts(mfilename('fullpath'));
file = fullfile(here, '..', '..', 'experiment', 'raw_data', sprintf('2026-12-29_trial%d.csv', TRIAL));
[xy, V, Va] = read_raw(file);
phi = V / Va;

S = make_sheet(H, xy);
ideal = solve_sheet(S, zeros(4,1), zeros(4,1));
fprintf('Ideal contact : RMSE = %.3f V\n', Va * sqrt(mean((phi - ideal).^2)));

p = 2.5 * ones(8,1); lam = 1e-2;               % p = ln(Lc)
r = residual(S, p, phi); c = r' * r;
for it = 1:60
    J = zeros(numel(r), 8);
    for k = 1:8
        q = p; q(k) = q(k) + 1e-3; J(:,k) = (residual(S, q, phi) - r) / 1e-3;
    end
    JJ = J' * J; g = J' * r; ok = false;
    for t = 1:12
        d = -(JJ + lam * diag(diag(JJ))) \ g;
        q = min(max(p + d, -4), 8); rq = residual(S, q, phi);
        if rq' * rq < c, ok = true; break, end
        lam = lam * 5;
    end
    if ~ok, break, end
    drop = c - rq' * rq; p = q; r = rq; c = r' * r; lam = lam / 5;
    if drop < 1e-12, break, end
end
model = solve_sheet(S, exp(p(1:4)), exp(p(5:8)));
fprintf('Contact model : RMSE = %.3f V after %d iterations\n', Va * sqrt(mean((phi - model).^2)), it);
names = {'inner right','inner top','inner left','inner bottom','frame top-right','frame top-left','frame bottom-left','frame bottom-right'};
for k = 1:8, fprintf('  Lc %-18s %7.1f cm\n', names{k}, exp(p(k))); end

figure('Color','w'); plot([0 5],[0 5],'k-'); hold on;
plot(Va*ideal, V, 'bx', Va*model, V, 'ro'); axis equal; axis([0 5 0 5]); grid on;
xlabel('Calculated (V)'); ylabel('Measured (V)'); legend('equal','ideal contact','with contact resistance','Location','northwest');
title(sprintf('Trial %d', TRIAL));

%% Local functions
function r = residual(S, p, phi)
    r = [solve_sheet(S, exp(p(1:4)), exp(p(5:8))) - phi; 2e-4 * (p - 2.5)];
end

function [xy, V, Va] = read_raw(file)
    f = fopen(file); fgetl(f); xy = zeros(0,2); V = zeros(0,1);
    while true
        s = fgetl(f); if ~ischar(s), break, end
        t = regexp(s, ',', 'split');
        xy(end+1,:) = [str2double(t{3}) str2double(t{4})]; V(end+1,1) = str2double(t{5}); Va = str2double(t{6}); %#ok<AGROW>
    end
    fclose(f);
end

function S = make_sheet(h, xy)
    n = round(18 / h); c = -9 + h * ((1:n) - 0.5); [X, Y] = ndgrid(c, c);
    metal = abs(X) < 2 & abs(Y) < 2; idx = zeros(n); idx(~metal) = 1:nnz(~metal); N = nnz(~metal);
    D = zeros(N,1); R = []; C = []; S.fr = cell(1,4); S.in = cell(1,4); dirs = [1 0; 0 1; -1 0; 0 -1];
    [I, Jn] = find(~metal); K = idx(sub2ind([n n], I, Jn));
    for f = 1:4
        ii = I + dirs(f,1); jj = Jn + dirs(f,2); out = ii < 1 | ii > n | jj < 1 | jj > n;
        x = c(I(out)).'; y = c(Jn(out)).'; t = y; if mod(f,2) == 0, t = x; end
        S.fr{f} = struct('k', K(out), 't', t);
        k = K(~out); nb = idx(sub2ind([n n], ii(~out), jj(~out))); m = nb == 0;
        S.in{mod(f+1,4)+1} = k(m); D = D + accumarray(k(~m), 1, [N 1]); R = [R; k(~m)]; C = [C; nb(~m)]; %#ok<AGROW>
    end
    S.A0 = sparse(R, C, -1, N, N) + sparse(1:N, 1:N, D, N, N); S.N = N; S.h = h;
    P = sparse(size(xy,1), N);
    for a = 1:size(xy,1)
        fx = (xy(a,1) + 9) / h + 0.5; fy = (xy(a,2) + 9) / h + 0.5; i0 = floor(fx + 1e-9); j0 = floor(fy + 1e-9);
        for di = 0:1
            for dj = 0:1
                w = abs(1 - di - (fx - i0)) * abs(1 - dj - (fy - j0));
                if w > 1e-9, P(a, idx(i0+di, j0+dj)) = w; end %#ok<SPRIX>
            end
        end
    end
    S.P = P;
end

function phi = solve_sheet(S, Lin, Lco)
    h = S.h; d = zeros(S.N,1); b = zeros(S.N,1); ends = [4 1; 2 1; 3 2; 3 4];   % corners at the two ends of each side
    for f = 1:4
        w = (S.fr{f}.t + 9) / 18; L = zeros(size(w));
        if max(Lco) > 0, L = exp((1-w) * log(Lco(ends(f,1))) + w * log(Lco(ends(f,2)))); end
        d = d + accumarray(S.fr{f}.k, h ./ (h/2 + L), [S.N 1]);
        g = h / (h/2 + Lin(f)) * accumarray(S.in{f}, 1, [S.N 1]); d = d + g; b = b + g;
    end
    phi = S.P * ((S.A0 + spdiags(d, 0, S.N, S.N)) \ b);
end
