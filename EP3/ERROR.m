clear;clc;
A1=xlsread('VIE1_4D_0.3.csv');
A2=xlsread('VIE1_4D_0.5.csv');
A3=xlsread('VIE1_4D_0.7.csv');

F1=A1(:, 1); L1=A1(:, 2);
F2=A2(:, 1); L2=A2(:, 2);
F3=A3(:, 1); L3=A3(:, 2);

x=1:1:length(A1); x=x';
X=0:1000:(length(A1)-1)*1000; X=X';

figure(1)
subplot(1,2,1)
plot(X,F1,X,F2,X,F3,'linewidth',2);
xlabel('Step')
ylabel('Loss')
title('The predicted error for 4D problems')
legend('\alpha=0.3', '\alpha=0.5', '\alpha=0.7')
yscale log

subplot(1,2,2)
plot(X,L1,X,L2,X,L3,'linewidth',2);
xlabel('Step')
ylabel('Relative Loss')
title('The L_2 relative error for 4D problems')
legend('\alpha=0.3', '\alpha=0.5', '\alpha=0.7')
yscale log