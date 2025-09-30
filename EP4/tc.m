clear;clc;

F1 = [11694, 30910, 57368, 91631];
K1 = [1359, 1585, 1785, 1975];

F2 = [11497, 30979, 57465, 91507];
K2 = [1340, 1524, 1687, 1840];

F3 = [11476, 30980, 57506, 91524];
K3 = [1384, 1609, 1811, 1996];

X=[200, 400, 600, 800];

figure(1)
subplot(1,3,1)
plot(X, F1, '--r*', X, K1, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.3')
set(gca, 'FontSize', 12)
yscale log

subplot(1,3,2)
plot(X, F2, '--r*', X, K2, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.5')
set(gca, 'FontSize', 12)
yscale log

subplot(1,3,3)
plot(X, F3, '--r*', X, K3, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.8')
set(gca, 'FontSize', 12)
yscale log

