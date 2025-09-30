clear;clc;

F1 = [9075, 24104, 43822, 69543; 
    9005, 23954, 43506, 69091;
    9091, 24116, 43812, 69364];
K1 = [2640, 2875, 3131, 3382;
    2391, 2612, 2846, 3072;
    2449, 2684, 2913, 3131];

F2 = [9459, 24770, 44878, 71136;
    8932, 23612, 43560, 69583;
    9479, 24856, 45073, 70350];
K2 = [4617, 5060, 5527, 5923;
    4227, 4635, 5063, 5466;
    4225, 4612, 5073, 5528];

F3 = [9351, 24188, 44848, 72514;
    9312, 24103, 44427, 70549;
    9493, 24326, 44725, 70957];
K3 = [8389, 9120, 9949, 10728;
    7748, 8511, 9259, 10000;
    7917, 8526, 9016, 9423];

X=[200, 400, 600, 800];

figure(1)
subplot(1,3,1)
plot(X, F1(1,:), '--r*', X, K1(1,:), '-ro','LineWidth',2);
hold on
plot(X, F2(1,:), '--b*', X, K2(1,:), '-bo','LineWidth',2);
%text(X, F2(1,:),num2str(F2(1,:)','%d'))
%text(X, K2(1,:),num2str(K2(1,:)','%d'))
hold on
plot(X, F3(1,:), '--g*', X, K3(1,:), '-go','LineWidth',2);
%text(X, F3(1,:),num2str(F3(1,:)','%d'))
%text(X, K3(1,:),num2str(K3(1,:)','%d'))
yscale log

xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs(1d)', 'kPINNs(1d)', 'fPINNs(2d)', 'kPINNs(2d)', 'fPINNs(3d)', 'kPINNs(3d)','Fontsize',10, 'Location','northwest')
title('\alpha=1.2','Fontsize',12)
set(gca, 'FontSize', 12)

subplot(1,3,2)
plot(X, F1(2,:), '--r*', X, K1(2,:), '-ro','LineWidth',2);
hold on
plot(X, F2(2,:), '--b*', X, K2(2,:), '-bo','LineWidth',2);
%text(X, F2(1,:),num2str(F2(1,:)','%d'))
%text(X, K2(1,:),num2str(K2(1,:)','%d'))
hold on
plot(X, F3(2,:), '--g*', X, K3(2,:), '-go','LineWidth',2);
%text(X, F3(1,:),num2str(F3(1,:)','%d'))
%text(X, K3(1,:),num2str(K3(1,:)','%d'))
yscale log

xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs(1d)', 'kPINNs(1d)', 'fPINNs(2d)', 'kPINNs(2d)', 'fPINNs(3d)', 'kPINNs(3d)','Fontsize',10, 'Location','northwest')
title('\alpha=1.5','Fontsize',12)
set(gca, 'FontSize', 12)


subplot(1,3,3)
plot(X, F1(3,:), '--r*', X, K1(3,:), '-ro','LineWidth',2);
hold on
plot(X, F2(3,:), '--b*', X, K2(3,:), '-bo','LineWidth',2);
%text(X, F2(1,:),num2str(F2(1,:)','%d'))
%text(X, K2(1,:),num2str(K2(1,:)','%d'))
hold on
plot(X, F3(3,:), '--g*', X, K3(3,:), '-go','LineWidth',2);
%text(X, F3(1,:),num2str(F3(1,:)','%d'))
%text(X, K3(1,:),num2str(K3(1,:)','%d'))
yscale log

xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs(1d)', 'kPINNs(1d)', 'fPINNs(2d)', 'kPINNs(2d)', 'fPINNs(3d)', 'kPINNs(3d)','Fontsize',10, 'Location','northwest')
title('\alpha=1.7','Fontsize',12)
set(gca, 'FontSize', 12)



