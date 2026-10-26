function make_colon_reference(out)
% Reference values of MATLAB start:step:stop for deephys.features.common.colon.
% Run from this folder: matlab -batch "make_colon_reference('colon_reference.mat')"
rng(7);
N = 300;
a = round(randn(1, N) * 50 .* 10.^randi(3, 1, N)) ./ 10.^randi(4, 1, N);
steps = [0.002 0.001 0.0005 0.01 0.1 0.02 0.25 1/3 0.07 0.005 0.003 0.3 1 2];
s = steps(randi(numel(steps), 1, N));
len = min(rand(1, N) * 40 + rand(1, N) * 3, 2000 * s);   % at most ~2000 elements
b = a + len;
snap = rand(1, N) < 0.4;                          % stops on (or within rounding of) the grid
b(snap) = a(snap) + round(len(snap) ./ s(snap)) .* s(snap);
a = [a, 0, 0, 0.1, 0, 2, -3];
s = [s, 0.002, 0.1, 1/3, 0.5, 1, 0.25];
b = [b, 30.002, 120.1, 7, -1, 9.5, 12];
E = cell(1, numel(a));
for i = 1:numel(a), E{i} = a(i):s(i):b(i); end
save(out, 'a', 's', 'b', 'E');
end
