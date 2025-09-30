clear;clc;
A1=xlsread('VIE3D3.xls');
A2=xlsread('VIE3D5.xls');
A3=xlsread('VIE3D7.xls');

A1(:,4)=[]; A2(:,4)=[]; A3(:,4)=[];
FPINN1=A1(:, 1:3); SOE1=A1(:, 4:end);
FPINN2=A2(:, 1:3); SOE2=A2(:, 4:end);
FPINN3=A3(:, 1:3); SOE3=A3(:, 4:end);

x=1:1:length(A1); x=x';
X=0:1000:3E4; X=X';

figure(1)
title('Solution Accuracy of One dimensional problem')
subplot(1,3,1)
plot(X,A1(:,1),'-.',X,A1(:,2),'-.',X,A1(:,3),'-.','linewidth',2);
hold on
plot(X,A1(:,4),X,A1(:,5),X,A1(:,6),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.3')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points','Fontsize',5);
yscale log

subplot(1,3,2)
plot(X,A2(:,1),'-.',X,A2(:,2),'-.',X,A2(:,3),'-.','linewidth',2);
hold on
plot(X,A2(:,4),X,A2(:,5),X,A2(:,6),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.5')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points','Fontsize',5);
yscale log

subplot(1,3,3)
plot(X,A3(:,1),'-.',X,A3(:,2),'-.',X,A3(:,3),'-.','linewidth',2);
hold on
plot(X,A3(:,4),X,A3(:,5),X,A3(:,6),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.7')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points','Fontsize',5);
yscale log