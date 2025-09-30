clear;clc;

F1 = [71056, 141007, 200485];
K1 = [1816, 2259, 2549];

F2 = [69296, 138087, 199509];
K2 = [2174, 2821, 3395];

F3 = [57061, 112849, 165703];
K3 = [2155, 2824, 3393];

X=[200, 400, 600];

figure(1)
subplot(1,3,1)
plot(X, F1, '--r*', X, K1, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.3')
set(gca, 'FontSize', 10)
yscale log

subplot(1,3,2)
plot(X, F2, '--r*', X, K2, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.5')
set(gca, 'FontSize', 10)
yscale log

subplot(1,3,3)
plot(X, F3, '--r*', X, K3, '-bo','LineWidth',2);
xlabel('Points number in domain','Fontsize',12)
ylabel('Time (s)','Fontsize',12)
legend('fPINNs', 'kPINNs','Fontsize',10,'Location','northwest')
title('\alpha=0.8')
set(gca, 'FontSize', 10)
yscale log

