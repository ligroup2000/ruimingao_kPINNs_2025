clear;clc;
A1=xlsread('AC_2d_3.xlsx');
A2=xlsread('AC_2d_5.xlsx');
A3=xlsread('AC_2d_8.xlsx');

T1=A1(end,:); T1(:,5)=[]; 
T2=A2(end,:); T2(:,5)=[]; 
T3=A3(end,:); T3(:,5)=[]; 

FPINN1=A1(:, 1:4); SOE1=A1(:, 6:end);
FPINN2=A2(:, 1:4); SOE2=A2(:, 6:end);
FPINN3=A3(:, 1:4); SOE3=A3(:, 6:end);

x=1:1:length(A1); x=x';
X=0:1000:5E4; X=X';

figure(1)
title('Solution Accuracy of One dimensional problem')
subplot(1,3,1)
plot(X,A1(:,1),'-.',X,A1(:,2),'-.',X,A1(:,3),'-.',X,A1(:,4),'-.','linewidth',2);
hold on
plot(X,A1(:,6),X,A1(:,7),X,A1(:,8),X,A1(:,9),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.3')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points','fPINNs: 800 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points', 'kPINNs: 800 points','Fontsize',5);
yscale log

subplot(1,3,2)
plot(X,A2(:,1),'-.',X,A2(:,2),'-.',X,A2(:,3),'-.',X,A2(:,4),'-.','linewidth',2);
hold on
plot(X,A2(:,6),X,A2(:,7),X,A2(:,8),X,A2(:,9),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.5')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points','fPINNs: 800 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points', 'kPINNs: 800 points','Fontsize',5);
yscale log

subplot(1,3,3)
plot(X,A3(:,1),'-.',X,A3(:,2),'-.',X,A3(:,3),'-.',X,A3(:,4),'-.','linewidth',2);
hold on
plot(X,A3(:,6),X,A3(:,7),X,A3(:,8),X,A3(:,9),'linewidth',2);
xlabel('Step')
ylabel('L_2 relative error')
title('\alpha=0.8')
legend('fPINNs: 200 points','fPINNs: 400 points','fPINNs: 600 points','fPINNs: 800 points',...
    'kPINNs: 200 points', 'kPINNs: 400 points', 'kPINNs: 600 points', 'kPINNs: 800 points','Fontsize',5);
yscale log