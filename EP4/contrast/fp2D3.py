# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 15:29:08 2025

@author: m1854
"""

#import os
import torch 
from torch import nn 
import numpy as np 
import math 
from collections import OrderedDict
import random
import pandas as pd
from datetime import datetime

print("cuda: 0" if torch.cuda.is_available() else "cpu")

random.seed(1234)
n = 2
pi = np.pi 
x_min = torch.tensor([-pi, -pi])
x_max = torch.tensor([pi, pi])
T, alpha = 1, 0.3


def exact_solution(x): 
    return (x[:, 0:1].pow(alpha) * torch.sin(x[:, 1:2]) * torch.sin(x[:, 2:3]))

def function_phi(x):
    
    return ((math.gamma(1+alpha) + 2 * x[:, 0:1].pow(alpha)) * torch.sin(x[:, 1:2]) * torch.sin(x[:, 2:3])
            - (x[:, 0:1].pow(alpha) * torch.sin(x[:, 1:2]) * torch.sin(x[:, 2:3])).pow(3)
            + (x[:, 0:1].pow(alpha) * torch.sin(x[:, 1:2]) * torch.sin(x[:, 2:3])))

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, nn.Linear(layers[i], layers[i+1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1]))
        )
        layerDict = OrderedDict(layer_list)

        self.layers = nn.Sequential(layerDict)
    def forward(self, x):
        u = self.layers(x)
        return u
    
def loss(model, a, x1, x2, Tmesh, b_p, x_min, x_max, step): 
    temp = torch.zeros_like(x1)
    for n in range(1, N): 
        geom_1 = torch.cat([Tmesh[n] * torch.ones_like(x1), x1, x2], dim=1)
        geom_2 = torch.cat([Tmesh[n-1] * torch.ones_like(x1), x1, x2], dim=1)
        geom_1.requires_grad = True
        geom_2.requires_grad = True 
        temp += a[n-1]/math.gamma(2-alpha) * (model(geom_1) - model(geom_2)) 

    geom = geom_1
    u = model(geom) 
    u_x = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 1:2]
    u_y = torch.autograd.grad(u, geom, create_graph=True, grad_outputs=torch.ones_like(u))[0][:, 2:3]
    u_xx = torch.autograd.grad(u_x, geom, create_graph=True, grad_outputs=torch.ones_like(u_x))[0][:, 1:2]
    u_yy = torch.autograd.grad(u_y, geom, create_graph=True, grad_outputs=torch.ones_like(u_y))[0][:, 2:3]

    f_loss = (temp - (u_xx + u_yy) - u.pow(3) + u - function_phi(geom))
    f_loss = f_loss.pow(2).mean()

    p_bound = torch.cat([torch.rand(b_p, 1) * T, 
                         torch.rand(b_p, 1) * (x_max[0] - x_min[0]) + x_min[0], 
                         torch.rand(b_p, 1) * (x_max[1] - x_min[1]) + x_min[1]], dim=1)
    bc_loss = torch.zeros(b_p).pow(2).mean()
    for dim in range(2):
        p_l = p_bound.clone()
        p_l[:, dim+1:dim+2] = x_min[dim] * torch.ones(b_p, 1) 
        p_r = p_bound.clone()
        p_r[:, dim+1:dim+2] = x_max[dim] * torch.ones(b_p, 1)

        bc_loss += model(p_l).pow(2).mean() + model(p_r).pow(2).mean()

    ic_p = torch.cat([Tmesh[0] * torch.ones_like(x1), x1, x2], dim=1) 
    ic_loss = (model(ic_p) - 0).pow(2).mean()

    loss = f_loss + bc_loss + ic_loss

    return loss

layers = [3] + [32] * 4 + [1]
model = PINN(layers)
lr = [1e-3, 1e-3, 1e-3] 
b_p = 500
N0 = [200, 400, 600, 800]
N_k = 0
while N_k <= len(N0)-1:
    N = N0[N_k]
    model = PINN(layers)
    N_k += 1
    Tmesh = torch.linspace(0, T, N).reshape(-1, 1) 
    tau = Tmesh[1:, :] - Tmesh[0:len(Tmesh)-1, :]
    a = ((T - Tmesh[0:N-1,:]).pow(1-alpha) - (T - Tmesh[1:N, :]).pow(1-alpha))/tau[0:N-1,:]
    X = torch.rand(10*N)
    
    losses = []
    pred_loss = []
    min_loss = 0.5 
    df = pd.DataFrame(columns=['time', 'step','train loss', 'pred loss','L_2 relative error'])
    new_file = "fpinn"
    file_name = f"{new_file}_AC{alpha}_{N}.csv"
    df.to_csv(file_name, index=False)
    pth_dict = f"{new_file}_AC{alpha}_{N}.pth"
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for i in range(50000):
    
        number = torch.multinomial(X, num_samples=N, replacement=False) 
        value, indice = torch.sort(X[number]* (x_max[0] - x_min[0]) + x_min[0])
        x1 = value.reshape(-1, 1)
        number = torch.multinomial(X, num_samples=N, replacement=False)
        value, indice = torch.sort(X[number]* (x_max[1] - x_min[1]) + x_min[1])
        x2 = value.reshape(-1, 1)
        model.train()
        optimizer.zero_grad()
        error = loss(model, a, x1, x2, Tmesh, b_p, x_min, x_max, i)
        error.backward()
        optimizer.step()
        with torch.no_grad():
            model.eval()
            x = torch.linspace(x_min[0], x_max[0], 100).reshape(-1, 1) 
            pred_y = model(torch.cat([T * torch.ones_like(x), x, x], dim=1))
            exact_y = exact_solution(torch.cat([T * torch.ones_like(x), x, x], dim=1))
            err_test = torch.linalg.norm(pred_y - exact_y) / torch.linalg.norm(exact_y)
            err_f = (pred_y - exact_y).pow(2).mean()
    
            
        if err_test < min_loss:
            min_loss = err_test
            print('Step: %d, Loss: %.5e, L_2 relative error: %.5e' % (i, err_f.item(), err_test.detach().cpu().numpy().item()), flush=True)
            torch.save(model.state_dict(), pth_dict)
                
        if i % 1000 == 0 or i == 50000 - 1:
            print(i, err_f.item(), err_test.detach().cpu().numpy(), flush=True)
            losses.append(error.item())
            time = "%s"%datetime.now()
            step = "Step[%d]"%i
            train_loss = "%f"%error
            pred_loss = "%f"%err_f
            L_2_relative_error = "%f"%err_test          
            list1 = [time, step, train_loss, pred_loss, L_2_relative_error]
            data = pd.DataFrame([list1])
            data.to_csv(file_name, mode='a', header=False, index=False)

